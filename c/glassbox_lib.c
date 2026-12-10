/*
 * MattGPT Glass-Box Native Instrumentation Library (libglassbox.{dylib,so})
 *
 * Wraps c/mattgpt.c (#define MATTGPT_NO_MAIN) to expose real-time mechanistic
 * interpretability telemetry and activation steering over a clean C ABI:
 *   - Full KV-cached single-token forward (GPT-2 arch=0, Llama arch=1, QK-Norm arch=2)
 *   - Per-layer, per-head attention weight capture [L, H, pos+1]
 *   - Batched Logit Lens across all layers via single cblas_sgemm [L, C] x [C, V]
 *   - Exact next-token top-K probabilities & Shannon entropy (bits)
 *   - Contrastive residual-stream steering vector extraction (scratch KV cache)
 *     + live mid-generation injection into residual stream tmp_x
 *   - Zero-recompute KV-cache rewind for instant branch/token forking
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#define MATTGPT_NO_MAIN
#include "mattgpt.c"

#if defined(_WIN32)
#define GB_EXPORT __declspec(dllexport)
#else
#define GB_EXPORT __attribute__((visibility("default")))
#endif

#define GB_MAX_STEERS 8
#define GB_LENS_TOPK 3
#define GB_FINAL_TOPK 12
#define GB_WEB_NODES 12

typedef struct {
  int active;
  float alpha;
  int layer_start;
  int layer_end;
  float *vec;   /* [L, C] */
  float *sep;   /* [L] relative separation norm per layer */
} SteeringSlot;

typedef struct {
  int owns_model;
  MattGPT model_storage;
  MattGPT *model;
  BPETokenizer tok_storage;
  BPETokenizer *tok;
  KVCache kv;
  Rng rng;

  /* History of token IDs currently in kv (length == kv.len) */
  uint32_t *history;
  int history_cap;

  /* Telemetry buffers for the most recent forward step */
  float *attn_probs;    /* [L, H, max_T] */
  float *layer_resid;   /* [L, C] */
  float *layer_rms;     /* [L] */
  float *lens_ln;       /* [L, C] */
  float *lens_logits;   /* [L, V] */

  int32_t *lens_top_ids;   /* [L * GB_LENS_TOPK] */
  float *lens_top_probs;   /* [L * GB_LENS_TOPK] */
  float *lens_entropy;     /* [L] */

  int32_t final_top_ids[GB_FINAL_TOPK];
  float final_top_probs[GB_FINAL_TOPK];
  float final_top_logits[GB_FINAL_TOPK];
  float final_entropy;
  float final_top1_prob;

  int last_pos; /* position index of most recent forward step */
  int has_telemetry;

  /* Coarse neural-web visualization buffers (real pooled weights & activations) */
  float *web_weights; /* [L, GB_WEB_NODES, GB_WEB_NODES] */
  float *web_acts;    /* [L, GB_WEB_NODES] */
  float web_in[GB_WEB_NODES];

  SteeringSlot steers[GB_MAX_STEERS];
} GlassBox;

/* Compute softmax + Shannon entropy (bits) + exact top-K (id, prob, logit) */
static void analyze_logits_row(
  const float *logits,
  int V,
  int k_out,
  int32_t *out_ids,
  float *out_probs,
  float *out_logits,
  float *out_entropy_bits
) {
  float max_v = logits[0];
  for (int i = 1; i < V; i++) {
    if (logits[i] > max_v) max_v = logits[i];
  }

  /* Maintain a small sorted top-K list in O(V * k_out) (tiny for k<=12) */
  int best_ids[GB_FINAL_TOPK];
  float best_vals[GB_FINAL_TOPK];
  int K = k_out > GB_FINAL_TOPK ? GB_FINAL_TOPK : k_out;
  for (int k = 0; k < K; k++) {
    best_ids[k] = 0;
    best_vals[k] = -INFINITY;
  }

  double sum_exp = 0.0;
  double sum_ex_x = 0.0; /* sum(exp(x-m) * (x-m)) for single-pass entropy! */
  for (int i = 0; i < V; i++) {
    float v = logits[i];
    float d = v - max_v;
    double e = exp((double)d);
    sum_exp += e;
    sum_ex_x += e * (double)d;
    if (v > best_vals[K - 1]) {
      int pos = K - 1;
      while (pos > 0 && v > best_vals[pos - 1]) {
        best_vals[pos] = best_vals[pos - 1];
        best_ids[pos] = best_ids[pos - 1];
        pos--;
      }
      best_vals[pos] = v;
      best_ids[pos] = i;
    }
  }

  /* Exact Shannon entropy in bits: (log(sum_exp) - sum(p*(x-m))) / ln(2) */
  double inv_sum = 1.0 / (sum_exp > 0.0 ? sum_exp : 1.0);
  double h_nats = log(sum_exp) - sum_ex_x * inv_sum;
  if (h_nats < 0.0) h_nats = 0.0;
  if (out_entropy_bits) *out_entropy_bits = (float)(h_nats / log(2.0));

  for (int k = 0; k < K; k++) {
    out_ids[k] = (int32_t)best_ids[k];
    out_probs[k] = (float)(exp((double)(best_vals[k] - max_v)) * inv_sum);
    if (out_logits) out_logits[k] = best_vals[k];
  }
}

/* Instrumented incremental forward pass on any KVCache */
static float *gb_forward_impl(
  GlassBox *gb,
  KVCache *kv,
  uint32_t token,
  int apply_steering,
  int capture_attn,
  int capture_resid,
  int compute_lens_and_topk
) {
  MattGPT *m = gb->model;
  int C = m->config.embed_dim;
  int L = m->config.num_layers;
  int NH = m->config.num_heads;
  int hs = C / NH;
  int V = m->config.vocab_size;
  int is_llama = (m->config.arch >= 1);
  int use_qk_norm = (m->config.arch == 2);
  int ff = gpt_ff_dim(&m->config);
  int ff_pre = is_llama ? (2 * ff) : ff;
  int pos = kv->len;
  float scale = 1.0f / sqrtf((float)hs);
  ParameterTensors *p = &m->params;

  if (token >= (uint32_t)V) token = 0;

  const float *te = p->wte + (size_t)token * C;
  if (p->wpe) {
    const float *pe = p->wpe + (size_t)pos * C;
    for (int c = 0; c < C; c++) kv->tmp_x[c] = te[c] + pe[c];
  } else {
    memcpy(kv->tmp_x, te, (size_t)C * sizeof(float));
  }

  if (capture_resid && compute_lens_and_topk) {
    double in_ss = 0.0;
    for (int c = 0; c < C; c++) in_ss += (double)kv->tmp_x[c] * (double)kv->tmp_x[c];
    double in_rms = sqrt(in_ss / (double)C);
    if (in_rms < 1e-8) in_rms = 1.0;
    for (int u = 0; u < GB_WEB_NODES; u++) {
      int c0 = (u * C) / GB_WEB_NODES;
      int c1 = ((u + 1) * C) / GB_WEB_NODES;
      int cnt = c1 > c0 ? (c1 - c0) : 1;
      double s = 0.0;
      for (int c = c0; c < c1; c++) s += (double)kv->tmp_x[c];
      double z = (s / (double)cnt) / (in_rms / sqrt((double)cnt));
      gb->web_in[u] = (float)tanh(z * 0.65);
    }
  }

  for (int l = 0; l < L; l++) {
    if (is_llama) {
      rmsnorm_forward(kv->tmp_ln, NULL, kv->tmp_x, p->ln1_w + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_qkv, kv->tmp_ln, p->qkvw + (size_t)l * C * 3 * C, NULL, 1, C, 3 * C);
      if (use_qk_norm) {
        qknorm_forward(kv->tmp_qkv, NULL, 1, 1, C, NH);
      }
      rope_apply(kv->tmp_qkv, 1, 1, C, NH, pos, 0);
    } else {
      layernorm_forward(kv->tmp_ln, NULL, NULL, kv->tmp_x, p->ln1_w + (size_t)l * C, p->ln1_b + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_qkv, kv->tmp_ln, p->qkvw + (size_t)l * C * 3 * C, p->qkvb + (size_t)l * 3 * C, 1, C, 3 * C);
    }

    float *kc = kv->k_cache + (size_t)l * kv->max_T * C;
    float *vc = kv->v_cache + (size_t)l * kv->max_T * C;
    memcpy(kc + (size_t)pos * C, kv->tmp_qkv + C, (size_t)C * sizeof(float));
    memcpy(vc + (size_t)pos * C, kv->tmp_qkv + 2 * C, (size_t)C * sizeof(float));

    for (int h = 0; h < NH; h++) {
      const float *q = kv->tmp_qkv + h * hs;
      float max_v = -INFINITY;
      for (int t = 0; t <= pos; t++) {
        const float *kt = kc + (size_t)t * C + h * hs;
        float dot = 0.0f;
        for (int d = 0; d < hs; d++) dot += q[d] * kt[d];
        dot *= scale;
        kv->scores[t] = dot;
        if (dot > max_v) max_v = dot;
      }
      float sum = 0.0f;
      for (int t = 0; t <= pos; t++) {
        kv->scores[t] = expf(kv->scores[t] - max_v);
        sum += kv->scores[t];
      }
      float inv_s = 1.0f / sum;
      float *oh = kv->tmp_att + h * hs;
      memset(oh, 0, (size_t)hs * sizeof(float));
      float *attn_dst = capture_attn
        ? (gb->attn_probs + ((size_t)l * NH + h) * kv->max_T)
        : NULL;
      for (int t = 0; t <= pos; t++) {
        float w = kv->scores[t] * inv_s;
        if (attn_dst) attn_dst[t] = w;
        const float *vt = vc + (size_t)t * C + h * hs;
        for (int d = 0; d < hs; d++) oh[d] += w * vt[d];
      }
    }

    linear_forward(kv->tmp_out, kv->tmp_att, p->attproj_w + (size_t)l * C * C,
                   p->attproj_b ? (p->attproj_b + (size_t)l * C) : NULL, 1, C, C);
    for (int c = 0; c < C; c++) kv->tmp_x[c] += kv->tmp_out[c];

    if (is_llama) {
      rmsnorm_forward(kv->tmp_ln, NULL, kv->tmp_x, p->ln2_w + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_ff, kv->tmp_ln, p->fc1_w + (size_t)l * C * (size_t)ff_pre, NULL, 1, C, ff_pre);
      for (int j = 0; j < ff; j++) {
        float g = kv->tmp_ff[j];
        float u = kv->tmp_ff[ff + j];
        kv->tmp_ff2[j] = (g / (1.0f + expf(-g))) * u;
      }
      linear_forward(kv->tmp_out, kv->tmp_ff2, p->fc2_w + (size_t)l * (size_t)ff * C, NULL, 1, ff, C);
    } else {
      layernorm_forward(kv->tmp_ln, NULL, NULL, kv->tmp_x, p->ln2_w + (size_t)l * C, p->ln2_b + (size_t)l * C, 1, C);
      linear_forward(kv->tmp_ff, kv->tmp_ln, p->fc1_w + (size_t)l * C * (size_t)ff_pre, p->fc1_b + (size_t)l * (size_t)ff_pre, 1, C, ff_pre);
      for (int j = 0; j < ff; j++) {
        float x = kv->tmp_ff[j];
        kv->tmp_ff[j] = 0.5f * x * (1.0f + tanhf(GELU_SCALING * (x + 0.044715f * x * x * x)));
      }
      linear_forward(kv->tmp_out, kv->tmp_ff, p->fc2_w + (size_t)l * (size_t)ff * C, p->fc2_b + (size_t)l * C, 1, ff, C);
    }
    for (int c = 0; c < C; c++) kv->tmp_x[c] += kv->tmp_out[c];

    /* Apply active steering vectors into residual stream post-block */
    if (apply_steering) {
      for (int s = 0; s < GB_MAX_STEERS; s++) {
        const SteeringSlot *st = &gb->steers[s];
        if (st->active && st->alpha != 0.0f && l >= st->layer_start && l <= st->layer_end) {
          const float *sv = st->vec + (size_t)l * C;
          float a = st->alpha;
          for (int c = 0; c < C; c++) kv->tmp_x[c] += a * sv[c];
        }
      }
    }

    if (capture_resid) {
      float *rdst = gb->layer_resid + (size_t)l * C;
      double ss = 0.0;
      for (int c = 0; c < C; c++) {
        float v = kv->tmp_x[c];
        rdst[c] = v;
        ss += (double)v * (double)v;
      }
      double rms = sqrt(ss / (double)C);
      gb->layer_rms[l] = (float)rms;
      if (compute_lens_and_topk) {
        double safe_rms = rms > 1e-8 ? rms : 1.0;
        float *wdst = gb->web_acts + (size_t)l * GB_WEB_NODES;
        for (int u = 0; u < GB_WEB_NODES; u++) {
          int c0 = (u * C) / GB_WEB_NODES;
          int c1 = ((u + 1) * C) / GB_WEB_NODES;
          int cnt = c1 > c0 ? (c1 - c0) : 1;
          double s = 0.0;
          for (int c = c0; c < c1; c++) s += (double)rdst[c];
          double z = (s / (double)cnt) / (safe_rms / sqrt((double)cnt));
          wdst[u] = (float)tanh(z * 0.65);
        }
      }
    }
  }

  if (compute_lens_and_topk && capture_resid) {
    /* Batched Logit Lens for all L layers in a single GEMM! */
    if (is_llama) {
      rmsnorm_forward(gb->lens_ln, NULL, gb->layer_resid, p->lnf_w, L, C);
    } else {
      layernorm_forward(gb->lens_ln, NULL, NULL, gb->layer_resid, p->lnf_w, p->lnf_b, L, C);
    }
    if (m->config.tie_weights) {
      sgemm_rm(0, 1, L, V, C, 1.0f, gb->lens_ln, C, p->wte, C, 0.0f, gb->lens_logits, V);
    } else {
      sgemm_rm(0, 0, L, V, C, 1.0f, gb->lens_ln, C, p->lm_head, V, 0.0f, gb->lens_logits, V);
    }
    /* Copy final layer's logits into kv->logits (exact match with normal path) */
    memcpy(kv->logits, gb->lens_logits + (size_t)(L - 1) * V, (size_t)V * sizeof(float));

    for (int l = 0; l < L; l++) {
      analyze_logits_row(
        gb->lens_logits + (size_t)l * V,
        V,
        GB_LENS_TOPK,
        gb->lens_top_ids + l * GB_LENS_TOPK,
        gb->lens_top_probs + l * GB_LENS_TOPK,
        NULL,
        &gb->lens_entropy[l]
      );
    }
    analyze_logits_row(
      kv->logits,
      V,
      GB_FINAL_TOPK,
      gb->final_top_ids,
      gb->final_top_probs,
      gb->final_top_logits,
      &gb->final_entropy
    );
    gb->final_top1_prob = gb->final_top_probs[0];
    gb->last_pos = pos;
    gb->has_telemetry = 1;
  } else {
    if (is_llama) {
      rmsnorm_forward(kv->tmp_ln, NULL, kv->tmp_x, p->lnf_w, 1, C);
    } else {
      layernorm_forward(kv->tmp_ln, NULL, NULL, kv->tmp_x, p->lnf_w, p->lnf_b, 1, C);
    }
    if (m->config.tie_weights) {
      sgemm_rm(0, 1, 1, V, C, 1.0f, kv->tmp_ln, C, p->wte, C, 0.0f, kv->logits, V);
    } else {
      sgemm_rm(0, 0, 1, V, C, 1.0f, kv->tmp_ln, C, p->lm_head, V, 0.0f, kv->logits, V);
    }
  }

  kv->len += 1;
  return kv->logits;
}

/* -------------------------------------------------------------------------- */
/* Public C ABI                                                               */
/* -------------------------------------------------------------------------- */

static void gb_init_session_buffers(GlassBox *gb) {
  const GPTConfig *cfg = &gb->model->config;
  kv_init(&gb->kv, cfg);
  gb->rng.state = 42ULL;

  int L = cfg->num_layers;
  int NH = cfg->num_heads;
  int C = cfg->embed_dim;
  int T = cfg->context_length;
  int V = cfg->vocab_size;

  gb->history_cap = T + 16;
  gb->history = (uint32_t *)calloc((size_t)gb->history_cap, sizeof(uint32_t));
  gb->attn_probs = (float *)calloc((size_t)L * NH * T, sizeof(float));
  gb->layer_resid = (float *)calloc((size_t)L * C, sizeof(float));
  gb->layer_rms = (float *)calloc((size_t)L, sizeof(float));
  gb->lens_ln = (float *)calloc((size_t)L * C, sizeof(float));
  gb->lens_logits = (float *)calloc((size_t)L * V, sizeof(float));
  gb->lens_top_ids = (int32_t *)calloc((size_t)L * GB_LENS_TOPK, sizeof(int32_t));
  gb->lens_top_probs = (float *)calloc((size_t)L * GB_LENS_TOPK, sizeof(float));
  gb->lens_entropy = (float *)calloc((size_t)L, sizeof(float));
  gb->web_acts = (float *)calloc((size_t)L * GB_WEB_NODES, sizeof(float));
}

GB_EXPORT void *gb_create(const char *ckpt_path, const char *bpe_path) {
  GlassBox *gb = (GlassBox *)calloc(1, sizeof(GlassBox));
  if (!gb) return NULL;
  gb->owns_model = 1;
  gb->model = &gb->model_storage;

  int step = 0;
  uint64_t toks = 0;
  float best_val = INFINITY;
  if (gpt_load_checkpoint(ckpt_path, gb->model, &step, &toks, &best_val) != 0) {
    free(gb);
    return NULL;
  }

  if (bpe_path && bpe_path[0]) {
    if (bpe_load(&gb->tok_storage, bpe_path) != 0) {
      gpt_free(gb->model);
      free(gb);
      return NULL;
    }
    gb->tok = &gb->tok_storage;
    if ((int)gb->tok->vocab_size != gb->model->config.vocab_size) {
      fprintf(stderr, "[glassbox] vocab mismatch: tok=%u ckpt=%d\n",
              gb->tok->vocab_size, gb->model->config.vocab_size);
      bpe_free(gb->tok);
      gpt_free(gb->model);
      free(gb);
      return NULL;
    }
  }

  gb_init_session_buffers(gb);
  int L = gb->model->config.num_layers;
  int C = gb->model->config.embed_dim;
  gb->web_weights = (float *)calloc((size_t)L * GB_WEB_NODES * GB_WEB_NODES, sizeof(float));

  /* Precompute real coarse synaptic weights [L, 12, 12] from attproj_w (normalized per layer) */
  for (int l = 0; l < L; l++) {
    const float *W = gb->model->params.attproj_w + (size_t)l * C * C;
    float *dst = gb->web_weights + (size_t)l * GB_WEB_NODES * GB_WEB_NODES;
    double max_abs = 1e-8;
    for (int u = 0; u < GB_WEB_NODES; u++) {
      int r0 = (u * C) / GB_WEB_NODES, r1 = ((u + 1) * C) / GB_WEB_NODES;
      for (int v = 0; v < GB_WEB_NODES; v++) {
        int c0 = (v * C) / GB_WEB_NODES, c1 = ((v + 1) * C) / GB_WEB_NODES;
        double sum = 0.0;
        for (int r = r0; r < r1; r++) {
          const float *row = W + (size_t)r * C;
          for (int c = c0; c < c1; c++) sum += (double)row[c];
        }
        double val = sum;
        dst[u * GB_WEB_NODES + v] = (float)val;
        if (fabs(val) > max_abs) max_abs = fabs(val);
      }
    }
    float inv = (float)(1.0 / max_abs);
    for (int i = 0; i < GB_WEB_NODES * GB_WEB_NODES; i++) dst[i] *= inv;
  }

  return gb;
}

/* Create a lightweight per-user session sharing parent's read-only weights & tokenizer */
GB_EXPORT void *gb_clone_session(void *parent_handle) {
  if (!parent_handle) return NULL;
  GlassBox *parent = (GlassBox *)parent_handle;
  GlassBox *gb = (GlassBox *)calloc(1, sizeof(GlassBox));
  if (!gb) return NULL;

  gb->owns_model = 0;
  gb->model = parent->model;
  gb->tok = parent->tok;
  gb->web_weights = parent->web_weights;
  gb_init_session_buffers(gb);

  int L = gb->model->config.num_layers;
  int C = gb->model->config.embed_dim;
  for (int s = 0; s < GB_MAX_STEERS; s++) {
    if (parent->steers[s].active && parent->steers[s].vec) {
      gb->steers[s].active = 1;
      gb->steers[s].alpha = 0.0f;
      gb->steers[s].layer_start = parent->steers[s].layer_start;
      gb->steers[s].layer_end = parent->steers[s].layer_end;
      gb->steers[s].vec = (float *)malloc((size_t)L * C * sizeof(float));
      gb->steers[s].sep = (float *)malloc((size_t)L * sizeof(float));
      memcpy(gb->steers[s].vec, parent->steers[s].vec, (size_t)L * C * sizeof(float));
      memcpy(gb->steers[s].sep, parent->steers[s].sep, (size_t)L * sizeof(float));
    }
  }
  return gb;
}

GB_EXPORT void gb_free(void *handle) {
  if (!handle) return;
  GlassBox *gb = (GlassBox *)handle;
  for (int s = 0; s < GB_MAX_STEERS; s++) {
    free(gb->steers[s].vec);
    free(gb->steers[s].sep);
  }
  free(gb->history);
  free(gb->attn_probs);
  free(gb->layer_resid);
  free(gb->layer_rms);
  free(gb->lens_ln);
  free(gb->lens_logits);
  free(gb->lens_top_ids);
  free(gb->lens_top_probs);
  free(gb->lens_entropy);
  free(gb->web_acts);
  kv_free(&gb->kv);
  if (gb->owns_model) {
    free(gb->web_weights);
    if (gb->tok) bpe_free(gb->tok);
    gpt_free(gb->model);
  }
  free(gb);
}

GB_EXPORT void gb_get_info(void *handle, int32_t *out_12) {
  GlassBox *gb = (GlassBox *)handle;
  const GPTConfig *c = &gb->model->config;
  out_12[0] = c->vocab_size;
  out_12[1] = c->context_length;
  out_12[2] = c->embed_dim;
  out_12[3] = c->num_heads;
  out_12[4] = c->num_layers;
  out_12[5] = c->arch;
  out_12[6] = c->tie_weights;
  out_12[7] = (int32_t)gb->model->num_params;
  out_12[8] = gb->tok ? gb->tok->eot_id : -1;
  out_12[9] = gb->tok ? gb->tok->sys_id : -1;
  out_12[10] = gb->tok ? gb->tok->user_id : -1;
  out_12[11] = gb->tok ? gb->tok->asst_id : -1;
}

GB_EXPORT void gb_seed(void *handle, uint64_t seed) {
  GlassBox *gb = (GlassBox *)handle;
  gb->rng.state = seed ? seed : 42ULL;
}

GB_EXPORT void gb_reset(void *handle) {
  GlassBox *gb = (GlassBox *)handle;
  gb->kv.len = 0;
  gb->has_telemetry = 0;
  gb->last_pos = -1;
}

GB_EXPORT int32_t gb_kv_len(void *handle) {
  GlassBox *gb = (GlassBox *)handle;
  return (int32_t)gb->kv.len;
}

/* Zero-recompute KV-cache rewind! Valid for any 0 <= new_len <= kv.len */
GB_EXPORT int32_t gb_rewind(void *handle, int32_t new_len) {
  GlassBox *gb = (GlassBox *)handle;
  if (new_len < 0) new_len = 0;
  if (new_len > gb->kv.len) new_len = gb->kv.len;
  gb->kv.len = new_len;
  gb->has_telemetry = 0;
  gb->last_pos = new_len - 1;
  return (int32_t)gb->kv.len;
}

GB_EXPORT uint32_t *gb_encode(void *handle, const char *text, size_t len, size_t *out_len) {
  GlassBox *gb = (GlassBox *)handle;
  if (gb->tok) {
    return bpe_encode(gb->tok, (const uint8_t *)text, len, NULL, out_len);
  }
  uint32_t *out = (uint32_t *)malloc((len + 1) * sizeof(uint32_t));
  for (size_t i = 0; i < len; i++) out[i] = (uint8_t)text[i];
  *out_len = len;
  return out;
}

GB_EXPORT uint32_t *gb_encode_chat_turn(
  void *handle,
  const char *sys_prompt,
  const char *user_msg,
  int32_t is_first_turn,
  size_t *out_len
) {
  GlassBox *gb = (GlassBox *)handle;
  return build_chat_turn_ids(gb->tok, sys_prompt, user_msg, is_first_turn, out_len);
}

GB_EXPORT const uint8_t *gb_token_bytes(void *handle, uint32_t id, size_t *out_len) {
  GlassBox *gb = (GlassBox *)handle;
  if (gb->tok) {
    return bpe_token_bytes(gb->tok, id, out_len);
  }
  static uint8_t byte_table[256];
  static int init = 0;
  if (!init) {
    for (int i = 0; i < 256; i++) byte_table[i] = (uint8_t)i;
    init = 1;
  }
  *out_len = 1;
  return &byte_table[id & 0xFF];
}

GB_EXPORT void gb_free_buf(void *ptr) {
  free(ptr);
}

/* Feed one token into the live KV cache. Returns 0 on ok, -1 if context full. */
GB_EXPORT int32_t gb_feed_token(void *handle, uint32_t token_id, int32_t capture_telemetry) {
  GlassBox *gb = (GlassBox *)handle;
  if (gb->kv.len >= gb->kv.max_T) {
    /* Sliding window trim: keep most recent 75% of context */
    int keep = gb->kv.max_T - (gb->kv.max_T / 4);
    if (keep < 1) keep = 1;
    int start = gb->kv.len - keep;
    memmove(gb->history, gb->history + start, (size_t)keep * sizeof(uint32_t));
    gb->kv.len = 0;
    for (int i = 0; i < keep; i++) {
      gb_forward_impl(gb, &gb->kv, gb->history[i], 1, 0, 0, 0);
    }
  }
  gb->history[gb->kv.len] = token_id;
  gb_forward_impl(gb, &gb->kv, token_id, 1, capture_telemetry ? 1 : 0, capture_telemetry ? 1 : 0, capture_telemetry ? 1 : 0);
  return 0;
}

/* Sample next token ID from current kv.logits using MattGPT's exact sampler */
GB_EXPORT uint32_t gb_sample_next(
  void *handle,
  float temperature,
  int32_t top_k,
  float top_p,
  float rep_penalty
) {
  GlassBox *gb = (GlassBox *)handle;
  return sample_logits(
    gb->kv.logits,
    gb->model->config.vocab_size,
    temperature,
    top_k,
    top_p,
    rep_penalty,
    gb->history,
    gb->kv.len,
    &gb->rng
  );
}

GB_EXPORT void gb_get_final_topk(
  void *handle,
  int32_t *out_ids,
  float *out_probs,
  float *out_logits,
  float *out_entropy
) {
  GlassBox *gb = (GlassBox *)handle;
  memcpy(out_ids, gb->final_top_ids, GB_FINAL_TOPK * sizeof(int32_t));
  memcpy(out_probs, gb->final_top_probs, GB_FINAL_TOPK * sizeof(float));
  memcpy(out_logits, gb->final_top_logits, GB_FINAL_TOPK * sizeof(float));
  if (out_entropy) *out_entropy = gb->final_entropy;
}

GB_EXPORT void gb_get_logit_lens(
  void *handle,
  int32_t *out_ids,    /* [L * 3] */
  float *out_probs,    /* [L * 3] */
  float *out_entropy,  /* [L] */
  float *out_rms       /* [L] */
) {
  GlassBox *gb = (GlassBox *)handle;
  int L = gb->model->config.num_layers;
  memcpy(out_ids, gb->lens_top_ids, (size_t)L * GB_LENS_TOPK * sizeof(int32_t));
  memcpy(out_probs, gb->lens_top_probs, (size_t)L * GB_LENS_TOPK * sizeof(float));
  memcpy(out_entropy, gb->lens_entropy, (size_t)L * sizeof(float));
  memcpy(out_rms, gb->layer_rms, (size_t)L * sizeof(float));
}

/*
 * Copy attention weights for the most recent captured step:
 *   - out_layer_avg [L * seq_len]: head-averaged attention per layer
 *   - out_all_heads [L * H * seq_len]: full per-head attention (optional, may be NULL)
 * Returns seq_len (= last_pos + 1).
 */
GB_EXPORT int32_t gb_get_attention(
  void *handle,
  float *out_layer_avg,
  float *out_all_heads
) {
  GlassBox *gb = (GlassBox *)handle;
  if (!gb->has_telemetry || gb->last_pos < 0) return 0;
  int L = gb->model->config.num_layers;
  int NH = gb->model->config.num_heads;
  int T = gb->kv.max_T;
  int seq_len = gb->last_pos + 1;
  float inv_h = 1.0f / (float)NH;

  for (int l = 0; l < L; l++) {
    if (out_layer_avg) {
      float *dst = out_layer_avg + (size_t)l * seq_len;
      memset(dst, 0, (size_t)seq_len * sizeof(float));
      for (int h = 0; h < NH; h++) {
        const float *src = gb->attn_probs + ((size_t)l * NH + h) * T;
        for (int t = 0; t < seq_len; t++) dst[t] += src[t] * inv_h;
      }
    }
    if (out_all_heads) {
      for (int h = 0; h < NH; h++) {
        const float *src = gb->attn_probs + ((size_t)l * NH + h) * T;
        float *dst = out_all_heads + ((size_t)l * NH + h) * seq_len;
        memcpy(dst, src, (size_t)seq_len * sizeof(float));
      }
    }
  }
  return (int32_t)seq_len;
}

/* Copy raw final logits [V] (mainly for parity tests) */
GB_EXPORT void gb_get_logits(void *handle, float *out_logits) {
  GlassBox *gb = (GlassBox *)handle;
  memcpy(out_logits, gb->kv.logits, (size_t)gb->model->config.vocab_size * sizeof(float));
}

/*
 * Compute a contrastive steering vector from positive vs negative token sequences
 * using gb->scratch_kv so live chat state is untouched.
 *   pos_ids: concatenated uint32 token IDs of n_pos prompts
 *   pos_lens: length of each positive prompt [n_pos]
 *   neg_ids / neg_lens / n_neg: same for negative prompts
 *   out_sep_per_layer [L]: optional relative separation score per layer
 */
GB_EXPORT int32_t gb_extract_steering(
  void *handle,
  int32_t slot,
  const uint32_t *pos_ids,
  const int32_t *pos_lens,
  int32_t n_pos,
  const uint32_t *neg_ids,
  const int32_t *neg_lens,
  int32_t n_neg,
  int32_t layer_start,
  int32_t layer_end,
  float *out_sep_per_layer
) {
  GlassBox *gb = (GlassBox *)handle;
  if (slot < 0 || slot >= GB_MAX_STEERS || n_pos <= 0 || n_neg <= 0) return -1;

  int L = gb->model->config.num_layers;
  int C = gb->model->config.embed_dim;
  int T = gb->model->config.context_length;
  if (layer_start < 0) layer_start = 0;
  if (layer_end < 0 || layer_end >= L) layer_end = L - 1;
  if (layer_start > layer_end) layer_start = layer_end;

  /* Preserve current layer_resid/rms since scratch forward reuses layer_resid */
  float *saved_resid = (float *)malloc((size_t)L * C * sizeof(float));
  float *saved_rms = (float *)malloc((size_t)L * sizeof(float));
  memcpy(saved_resid, gb->layer_resid, (size_t)L * C * sizeof(float));
  memcpy(saved_rms, gb->layer_rms, (size_t)L * sizeof(float));

  double *mean_pos = (double *)calloc((size_t)L * C, sizeof(double));
  double *mean_neg = (double *)calloc((size_t)L * C, sizeof(double));
  double *mean_rms = (double *)calloc((size_t)L, sizeof(double));

  KVCache scratch;
  kv_init(&scratch, &gb->model->config);

  /* Run positive prompts */
  size_t off = 0;
  for (int i = 0; i < n_pos; i++) {
    int len = pos_lens[i];
    if (len > T) len = T;
    scratch.len = 0;
    for (int t = 0; t < len; t++) {
      int is_last = (t == len - 1);
      gb_forward_impl(gb, &scratch, pos_ids[off + t], 0, 0, is_last, 0);
    }
    for (int l = 0; l < L; l++) {
      mean_rms[l] += (double)gb->layer_rms[l];
      for (int c = 0; c < C; c++) {
        mean_pos[(size_t)l * C + c] += (double)gb->layer_resid[(size_t)l * C + c];
      }
    }
    off += (size_t)pos_lens[i];
  }

  /* Run negative prompts */
  off = 0;
  for (int i = 0; i < n_neg; i++) {
    int len = neg_lens[i];
    if (len > T) len = T;
    scratch.len = 0;
    for (int t = 0; t < len; t++) {
      int is_last = (t == len - 1);
      gb_forward_impl(gb, &scratch, neg_ids[off + t], 0, 0, is_last, 0);
    }
    for (int l = 0; l < L; l++) {
      mean_rms[l] += (double)gb->layer_rms[l];
      for (int c = 0; c < C; c++) {
        mean_neg[(size_t)l * C + c] += (double)gb->layer_resid[(size_t)l * C + c];
      }
    }
    off += (size_t)neg_lens[i];
  }
  kv_free(&scratch);

  SteeringSlot *st = &gb->steers[slot];
  if (!st->vec) st->vec = (float *)calloc((size_t)L * C, sizeof(float));
  if (!st->sep) st->sep = (float *)calloc((size_t)L, sizeof(float));

  for (int l = 0; l < L; l++) {
    double ref_rms = mean_rms[l] / (double)(n_pos + n_neg);
    double diff_ss = 0.0;
    for (int c = 0; c < C; c++) {
      double d = mean_pos[(size_t)l * C + c] / (double)n_pos
               - mean_neg[(size_t)l * C + c] / (double)n_neg;
      st->vec[(size_t)l * C + c] = (float)d;
      diff_ss += d * d;
    }
    double diff_rms = sqrt(diff_ss / (double)C);
    float sep = (ref_rms > 1e-8) ? (float)(diff_rms / ref_rms) : 0.0f;
    st->sep[l] = sep;
    if (out_sep_per_layer) out_sep_per_layer[l] = sep;

    /* Normalize steering strength by active layer span so alpha in [-2, +2] stays fluent at any depth (L=4..32) */
    int n_span = (layer_end >= layer_start) ? (layer_end - layer_start + 1) : 1;
    float gain = (diff_rms > 1e-8) ? (float)((0.14 * ref_rms) / (diff_rms * (double)n_span)) : 0.0f;
    for (int c = 0; c < C; c++) {
      st->vec[(size_t)l * C + c] *= gain;
    }
  }

  st->active = 1;
  st->alpha = 0.0f;
  st->layer_start = layer_start;
  st->layer_end = layer_end;

  /* Restore live telemetry buffers */
  memcpy(gb->layer_resid, saved_resid, (size_t)L * C * sizeof(float));
  memcpy(gb->layer_rms, saved_rms, (size_t)L * sizeof(float));
  free(saved_resid);
  free(saved_rms);
  free(mean_pos);
  free(mean_neg);
  free(mean_rms);
  return 0;
}

GB_EXPORT void gb_set_steering(
  void *handle,
  int32_t slot,
  float alpha,
  int32_t layer_start,
  int32_t layer_end
) {
  GlassBox *gb = (GlassBox *)handle;
  if (slot < 0 || slot >= GB_MAX_STEERS) return;
  SteeringSlot *st = &gb->steers[slot];
  if (!st->vec) return;
  st->alpha = alpha;
  if (layer_start >= 0) st->layer_start = layer_start;
  if (layer_end >= 0 && layer_end < gb->model->config.num_layers) st->layer_end = layer_end;
}

GB_EXPORT void gb_clear_steering(void *handle, int32_t slot) {
  GlassBox *gb = (GlassBox *)handle;
  if (slot < 0 || slot >= GB_MAX_STEERS) return;
  gb->steers[slot].active = 0;
  gb->steers[slot].alpha = 0.0f;
}

GB_EXPORT int32_t gb_get_web_weights(void *handle, float *out_weights) {
  GlassBox *gb = (GlassBox *)handle;
  int n = gb->model->config.num_layers * GB_WEB_NODES * GB_WEB_NODES;
  memcpy(out_weights, gb->web_weights, (size_t)n * sizeof(float));
  return GB_WEB_NODES;
}

GB_EXPORT int32_t gb_get_web_acts(void *handle, float *out_in, float *out_layers) {
  GlassBox *gb = (GlassBox *)handle;
  memcpy(out_in, gb->web_in, GB_WEB_NODES * sizeof(float));
  memcpy(out_layers, gb->web_acts, (size_t)gb->model->config.num_layers * GB_WEB_NODES * sizeof(float));
  return GB_WEB_NODES;
}
