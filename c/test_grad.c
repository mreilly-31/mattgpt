#define MATTGPT_NO_MAIN
#include "mattgpt.c"
#include <assert.h>

static void check_model_grads(int arch, int tie_weights, float dropout_p) {
  GPTConfig cfg = {
    .vocab_size = 16,
    .context_length = 8,
    .embed_dim = 12,
    .num_heads = 3,
    .num_layers = 2,
    .dropout = dropout_p,
    .tie_weights = tie_weights,
    .arch = arch
  };
  MattGPT m;
  gpt_init(&m, cfg, 1337ULL);

  int B = 2, T = 6;
  uint32_t inp[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
  uint32_t tgt[12] = { 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };

  // Save RNG state so dropout masks replay identically during finite diff
  Rng saved_rng = m.rng;
  gpt_zero_grad(&m);
  float loss = gpt_forward(&m, inp, tgt, B, T, dropout_p > 0.0f ? 1 : 0, 1.0f);
  gpt_backward(&m, inp, B, T, dropout_p > 0.0f ? 1 : 0);

  float *analytic = (float *)malloc(m.num_params * sizeof(float));
  memcpy(analytic, m.grads_memory, m.num_params * sizeof(float));

  // Centered finite differences across sampled indices from EVERY parameter group
  float eps = 1e-3f;
  float max_err = 0.0f;
  size_t off = 0;
  for (int grp = 0; grp < NUM_PARAM_GROUPS; grp++) {
    size_t sz = m.param_sizes[grp];
    if (sz == 0) continue;
    size_t step = sz > 8 ? sz / 8 : 1;
    for (size_t j = 0; j < sz; j += step) {
      size_t idx = off + j;
      float orig = m.params_memory[idx];

      m.params_memory[idx] = orig + eps;
      m.rng = saved_rng;
      float lp = gpt_forward(&m, inp, tgt, B, T, dropout_p > 0.0f ? 1 : 0, 0.0f);

      m.params_memory[idx] = orig - eps;
      m.rng = saved_rng;
      float lm = gpt_forward(&m, inp, tgt, B, T, dropout_p > 0.0f ? 1 : 0, 0.0f);

      m.params_memory[idx] = orig;
      float num = (lp - lm) / (2.0f * eps);
      float err = fabsf(num - analytic[idx]);
      if (err > max_err) max_err = err;
    }
    off += sz;
  }

  printf("[PASS] finite-diff (arch=%s, tie=%d, drop=%.2f, loss=%.4f): max_err=%.2e\n",
         arch == 2 ? "llama+qk" : (arch == 1 ? "llama" : "gpt2"), tie_weights, dropout_p, loss, max_err);
  assert(max_err < 5e-4f);
  free(analytic);
  gpt_free(&m);
}

static void check_kv_cache_parity(int arch) {
  GPTConfig cfg = {
    .vocab_size = 24,
    .context_length = 6,
    .embed_dim = 16,
    .num_heads = 4,
    .num_layers = 2,
    .dropout = 0.0f,
    .tie_weights = 1,
    .arch = arch
  };
  MattGPT m;
  gpt_init(&m, cfg, 777ULL);

  uint32_t seq[6] = { 3, 7, 1, 14, 9, 2 };
  gpt_forward(&m, seq, NULL, 1, 6, 0, 0.0f);

  KVCache kv;
  kv_init(&kv, &cfg);
  float max_diff = 0.0f;
  for (int t = 0; t < 6; t++) {
    float *kv_logits = gpt_forward_token(&m, &kv, seq[t]);
    const float *full_logits = m.acts.logits + (size_t)t * cfg.vocab_size;
    for (int v = 0; v < cfg.vocab_size; v++) {
      float d = fabsf(kv_logits[v] - full_logits[v]);
      if (d > max_diff) max_diff = d;
    }
  }
  printf("[PASS] KV-cache vs full forward parity (arch=%s): max_diff=%.2e\n",
         arch == 2 ? "llama+qk" : (arch == 1 ? "llama" : "gpt2"), max_diff);
  assert(max_diff < 1e-5f);
  kv_free(&kv);
  gpt_free(&m);
}

static void check_bpe_roundtrip(void) {
  const char *corpus =
    "Once upon a time, there was a little dog named Max! Max loved to play.\n"
    "\"Hi, Max!\" said Lily. It's a sunny day, isn't it? 12345!\n\n---\n\n"
    "One day, Max and Lily went to the park. They played with a red ball.\n"
    "Max wasn't sad; he'd run and jump all day long!\n\n---\n\n"
    "Once upon a time, there was a little cat named Mia. Mia's ball was blue.\n";

  BPETokenizer tok;
  assert(bpe_train(&tok, (const uint8_t *)corpus, strlen(corpus), 320, 1, "\n\n---\n\n", 2, 0) == 0);
  assert(tok.eot_id == 256);
  assert(tok.vocab_size > 260 && tok.vocab_size <= 320);

  const char *tmp_path = "/tmp/mattgpt_test_bpe.bpe";
  assert(bpe_save(&tok, tmp_path) == 0);

  BPETokenizer loaded;
  assert(bpe_load(&loaded, tmp_path) == 0);
  assert(loaded.vocab_size == tok.vocab_size);
  assert(loaded.num_merges == tok.num_merges);
  assert(loaded.eot_id == tok.eot_id);

  /* Round-trip WITH EOT delimiter */
  size_t n_ids = 0;
  uint32_t *ids = bpe_encode(&loaded, (const uint8_t *)corpus, strlen(corpus), "\n\n---\n\n", &n_ids);
  assert(n_ids < strlen(corpus));
  int eot_count = 0;
  for (size_t i = 0; i < n_ids; i++) if (ids[i] == (uint32_t)loaded.eot_id) eot_count++;
  assert(eot_count == 2);

  size_t dec_len = 0;
  uint8_t *dec = bpe_decode(&loaded, ids, n_ids, "\n\n---\n\n", &dec_len);
  assert(dec_len == strlen(corpus));
  assert(memcmp(dec, corpus, dec_len) == 0);
  free(ids);
  free(dec);

  /* Round-trip on unseen UTF-8 + arbitrary punctuation/symbols (no EOT) */
  const char *unseen = "Zebras?! \xC3\xA9\xC3\xA0\xF0\x9F\x90\xB6   multiple   spaces\t\nand 'll 've 're!";
  ids = bpe_encode(&loaded, (const uint8_t *)unseen, strlen(unseen), NULL, &n_ids);
  dec = bpe_decode(&loaded, ids, n_ids, NULL, &dec_len);
  assert(dec_len == strlen(unseen));
  assert(memcmp(dec, unseen, dec_len) == 0);
  free(ids);
  free(dec);

  printf("[PASS] BPE train/save/load/encode/decode round-trip (vocab=%u, eot_count=%d)\n",
         loaded.vocab_size, eot_count);
  remove(tmp_path);
  bpe_free(&loaded);
  bpe_free(&tok);
}

#ifdef USE_METAL
static void check_metal_cpu_parity(int arch, int tie_weights, float dropout_p) {
  GPTConfig cfg = {
    .vocab_size = 32,
    .context_length = 12,
    .embed_dim = 32,
    .num_heads = 4,
    .num_layers = 2,
    .dropout = dropout_p,
    .tie_weights = tie_weights,
    .arch = arch
  };
  MattGPT cpu_m, gpu_m;
  gpt_init(&cpu_m, cfg, 9876ULL);
  gpt_init(&gpu_m, cfg, 9876ULL);

  if (gpt_attach_metal(&gpu_m) != 0) {
    printf("[SKIP] Metal parity test (tie=%d, drop=%.2f): no Metal GPU accessible\n", tie_weights, dropout_p);
    gpt_free(&cpu_m);
    gpt_free(&gpu_m);
    return;
  }

  int B = 2, T = 10, accum = 2;
  uint32_t inp[40], tgt[40];
  for (int i = 0; i < 40; i++) {
    inp[i] = (uint32_t)((i * 7 + 3) % cfg.vocab_size);
    tgt[i] = (uint32_t)((i * 11 + 5) % cfg.vocab_size);
  }

  /* 1. Compare single forward + backward loss and EVERY gradient */
  uint32_t aseeds[2] = { 111u, 222u };
  uint32_t mseeds[2] = { 333u, 444u };
  Rng saved_rng = cpu_m.rng;
  gpt_zero_grad(&cpu_m);
  /* Match exact seeds used by CPU forward */
  for (int l = 0; l < cfg.num_layers; l++) {
    aseeds[l] = dropout_p > 0.0f ? ((uint32_t)rng_u64(&saved_rng) | 1u) : 0u;
    mseeds[l] = dropout_p > 0.0f ? ((uint32_t)rng_u64(&saved_rng) | 1u) : 0u;
  }
  float cpu_loss = gpt_forward(&cpu_m, inp, tgt, B, T, dropout_p > 0.0f ? 1 : 0, 1.0f);
  gpt_backward(&cpu_m, inp, B, T, dropout_p > 0.0f ? 1 : 0);

  metal_zero_grad(gpu_m.metal);
  float gpu_loss = metal_forward_backward(
    gpu_m.metal, inp, tgt, B, T, dropout_p > 0.0f ? 1 : 0, 1, 1.0f, aseeds, mseeds
  );

  float max_grad_diff = 0.0f;
  for (size_t i = 0; i < cpu_m.num_params; i++) {
    float d = fabsf(cpu_m.grads_memory[i] - gpu_m.grads_memory[i]);
    if (d > max_grad_diff) max_grad_diff = d;
  }
  float loss_diff = fabsf(cpu_loss - gpu_loss);

  /* 2. Compare full metal_train_step (accum=2 + clip + AdamW) against CPU */
  uint32_t step_aseeds[4], step_mseeds[4];
  Rng r2 = cpu_m.rng;
  for (int a = 0; a < accum; a++) {
    for (int l = 0; l < cfg.num_layers; l++) {
      step_aseeds[a * cfg.num_layers + l] = dropout_p > 0.0f ? ((uint32_t)rng_u64(&r2) | 1u) : 0u;
      step_mseeds[a * cfg.num_layers + l] = dropout_p > 0.0f ? ((uint32_t)rng_u64(&r2) | 1u) : 0u;
    }
  }

  gpt_zero_grad(&cpu_m);
  float c_l = 0.0f;
  for (int a = 0; a < accum; a++) {
    c_l += gpt_forward(&cpu_m, inp + a * B * T, tgt + a * B * T, B, T, 1, 1.0f / accum);
    gpt_backward(&cpu_m, inp + a * B * T, B, T, 1);
  }
  c_l /= accum;
  float c_gn = gpt_clip_grad_norm(&cpu_m, 1.0f);
  gpt_adamw_step(&cpu_m, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.05f);

  float g_gn = 0.0f;
  gpu_m.opt_step += 1;
  float g_l = metal_train_step(
    gpu_m.metal, inp, tgt, accum, B, T, step_aseeds, step_mseeds,
    gpu_m.opt_step, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.05f, 1.0f, &g_gn
  );

  float max_param_diff = 0.0f;
  for (size_t i = 0; i < cpu_m.num_params; i++) {
    float d = fabsf(cpu_m.params_memory[i] - gpu_m.params_memory[i]);
    if (d > max_param_diff) max_param_diff = d;
  }

  printf("[PASS] Metal vs CPU parity (arch=%s, tie=%d, drop=%.2f): loss_diff=%.2e grad_diff=%.2e gnorm_diff=%.2e param_diff=%.2e\n",
         arch == 2 ? "llama+qk" : (arch == 1 ? "llama" : "gpt2"), tie_weights, dropout_p, loss_diff, max_grad_diff, fabsf(c_gn - g_gn), max_param_diff);
  assert(loss_diff < 1e-5f);
  assert(max_grad_diff < 1e-5f);
  assert(fabsf(c_l - g_l) < 1e-5f);
  assert(fabsf(c_gn - g_gn) < 1e-4f);
  assert(max_param_diff < 5e-4f);

  gpt_free(&cpu_m);
  gpt_free(&gpu_m);
}
#endif

static void check_sft_masked_grads(void) {
  GPTConfig cfg = {
    .vocab_size = 24,
    .context_length = 8,
    .embed_dim = 16,
    .num_heads = 4,
    .num_layers = 2,
    .dropout = 0.0f,
    .tie_weights = 1,
    .arch = 1
  };
  MattGPT m, gpu_m;
  gpt_init(&m, cfg, 54321ULL);
  gpt_init(&gpu_m, cfg, 54321ULL);

  int B = 2, T = 6;
  uint32_t inp[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
  /* Mask first 3 positions (prompt) and last position (padding) with SFT_IGNORE_INDEX */
  uint32_t tgt[12] = {
    SFT_IGNORE_INDEX, SFT_IGNORE_INDEX, SFT_IGNORE_INDEX, 5, 6, SFT_IGNORE_INDEX,
    SFT_IGNORE_INDEX, SFT_IGNORE_INDEX, 10, 11, 12, SFT_IGNORE_INDEX
  };

  gpt_zero_grad(&m);
  float loss = gpt_forward(&m, inp, tgt, B, T, 0, 1.0f);
  gpt_backward(&m, inp, B, T, 0);

  float *analytic = (float *)malloc(m.num_params * sizeof(float));
  memcpy(analytic, m.grads_memory, m.num_params * sizeof(float));

  float eps = 1e-3f;
  float max_err = 0.0f;
  size_t off = 0;
  for (int grp = 0; grp < NUM_PARAM_GROUPS; grp++) {
    size_t sz = m.param_sizes[grp];
    if (sz == 0) continue;
    size_t step = sz > 8 ? sz / 8 : 1;
    for (size_t j = 0; j < sz; j += step) {
      size_t idx = off + j;
      float orig = m.params_memory[idx];
      m.params_memory[idx] = orig + eps;
      float lp = gpt_forward(&m, inp, tgt, B, T, 0, 0.0f);
      m.params_memory[idx] = orig - eps;
      float lm = gpt_forward(&m, inp, tgt, B, T, 0, 0.0f);
      m.params_memory[idx] = orig;
      float err = fabsf((lp - lm) / (2.0f * eps) - analytic[idx]);
      if (err > max_err) max_err = err;
    }
    off += sz;
  }
  printf("[PASS] SFT masked finite-diff (llama, loss=%.4f): max_err=%.2e\n", loss, max_err);
  assert(max_err < 5e-4f);

#ifdef USE_METAL
  if (gpt_attach_metal(&gpu_m) == 0) {
    metal_zero_grad(gpu_m.metal);
    float gl = metal_forward_backward(gpu_m.metal, inp, tgt, B, T, 0, 1, 1.0f, NULL, NULL);
    float mgd = 0.0f;
    for (size_t i = 0; i < m.num_params; i++) {
      float d = fabsf(analytic[i] - gpu_m.grads_memory[i]);
      if (d > mgd) mgd = d;
    }
    printf("[PASS] SFT masked Metal vs CPU parity: loss_diff=%.2e grad_diff=%.2e\n", fabsf(loss - gl), mgd);
    assert(fabsf(loss - gl) < 1e-5f);
    assert(mgd < 1e-5f);
  }
#endif

  free(analytic);
  gpt_free(&m);
  gpt_free(&gpu_m);
}

int main(void) {
  check_model_grads(0, 0, 0.0f);
  check_model_grads(0, 1, 0.0f);
  check_model_grads(0, 0, 0.2f);
  check_model_grads(1, 0, 0.0f);
  check_model_grads(1, 1, 0.0f);
  check_model_grads(1, 1, 0.2f);
  check_model_grads(2, 1, 0.0f);
  check_model_grads(2, 1, 0.2f);
  check_kv_cache_parity(0);
  check_kv_cache_parity(1);
  check_kv_cache_parity(2);
  check_bpe_roundtrip();
  check_sft_masked_grads();
#ifdef USE_METAL
  check_metal_cpu_parity(0, 0, 0.0f);
  check_metal_cpu_parity(0, 1, 0.0f);
  check_metal_cpu_parity(0, 1, 0.2f);
  check_metal_cpu_parity(1, 0, 0.0f);
  check_metal_cpu_parity(1, 1, 0.0f);
  check_metal_cpu_parity(1, 1, 0.2f);
  check_metal_cpu_parity(2, 1, 0.0f);
  check_metal_cpu_parity(2, 1, 0.2f);
#endif
  printf("ALL C GRADIENT, KV-CACHE, BPE, LLAMA & METAL TESTS PASSED!\n");
  return 0;
}
