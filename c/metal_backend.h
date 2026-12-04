/*
 * MattGPT Native Metal + MPS GPU Backend (C interface)
 *
 * Uses Apple Silicon Unified Memory (MTLResourceStorageModeShared) so CPU
 * pointers (params_memory, grads_memory, m_memory, v_memory) and GPU MTLBuffers
 * share the exact same physical RAM with zero copies.
 */

#ifndef MATTGPT_METAL_BACKEND_H
#define MATTGPT_METAL_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalState MetalState;

typedef struct {
  int vocab_size;
  int context_length;
  int embed_dim;
  int num_heads;
  int num_layers;
  float dropout;
  int tie_weights;
  int arch;       /* 0 = GPT-2, 1 = Llama (RMSNorm + RoPE + SwiGLU, bias-free) */
  int ff_dim;     /* 4*C for GPT-2, ~8/3*C for Llama */
  size_t num_params;
  size_t param_offsets[17];
  size_t param_sizes[17];
  int param_decay[17];
} MetalModelDesc;

/*
 * Creates a Metal + MPS backend and allocates shared zero-copy buffers for
 * params, grads, m, and v (copying initial data from the existing host pointers).
 * Returns NULL if no Metal GPU is available.
 */
MetalState *metal_create(
  const MetalModelDesc *desc,
  const float *init_params,
  const float *init_m,
  const float *init_v,
  float **out_params_ptr,
  float **out_grads_ptr,
  float **out_m_ptr,
  float **out_v_ptr
);

void metal_destroy(MetalState *ms);

const char *metal_device_name(const MetalState *ms);

/* Zero gradient arena on GPU (synchronous if called standalone; used by tests) */
void metal_zero_grad(MetalState *ms);

/*
 * Run forward (and optionally backward) for a single microbatch on GPU.
 * Synchronizes at completion and returns mean cross-entropy loss.
 * Used for eval and gradient verification tests.
 */
float metal_forward_backward(
  MetalState *ms,
  const uint32_t *inputs,
  const uint32_t *targets,
  int B,
  int T,
  int training,
  int do_backward,
  float loss_grad_scale,
  const uint32_t *attn_drop_seeds,
  const uint32_t *mlp_drop_seeds
);

/*
 * Run a FULL training step (zero_grad + grad_accum forward/backward passes +
 * grad-norm + clipping + AdamW update) in ONE single Metal command buffer
 * with a single GPU synchronization at the end!
 */
float metal_train_step(
  MetalState *ms,
  const uint32_t *all_inputs,   /* [grad_accum, B * T] */
  const uint32_t *all_targets,  /* [grad_accum, B * T] */
  int grad_accum,
  int B,
  int T,
  const uint32_t *all_attn_seeds, /* [grad_accum, L] */
  const uint32_t *all_mlp_seeds,  /* [grad_accum, L] */
  int opt_step,
  float lr,
  float beta1,
  float beta2,
  float eps,
  float weight_decay,
  float grad_clip,
  float *out_grad_norm
);

#ifdef __cplusplus
}
#endif

#endif /* MATTGPT_METAL_BACKEND_H */
