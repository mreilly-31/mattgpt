#include <math.h>
#include <stdint.h>

extern unsigned char __heap_base;
static uint32_t heap_ptr = 0;

uint32_t alloc(uint32_t size) {
  if (heap_ptr == 0) {
    heap_ptr = (uint32_t)&__heap_base;
  }
  uint32_t ptr = heap_ptr;
  uint32_t aligned = (size + 7u) & ~7u;
  heap_ptr += aligned;
  return ptr;
}

void reset_heap(void) {
  heap_ptr = (uint32_t)&__heap_base;
}

void matmul_f32(
  const float *a,
  const float *b,
  float *out,
  int32_t m,
  int32_t k,
  int32_t n
) {
  for (int32_t i = 0; i < m; i++) {
    int32_t row_a = i * k;
    int32_t row_out = i * n;
    for (int32_t p = 0; p < k; p++) {
      float a_val = a[row_a + p];
      int32_t row_b = p * n;
      for (int32_t j = 0; j < n; j++) {
        out[row_out + j] += a_val * b[row_b + j];
      }
    }
  }
}

void matmul_backward_f32(
  const float *a,
  const float *b,
  const float *out_grad,
  float *a_grad,
  float *b_grad,
  int32_t m,
  int32_t k,
  int32_t n
) {
  for (int32_t i = 0; i < m; i++) {
    int32_t row_a = i * k;
    int32_t row_out = i * n;
    for (int32_t p = 0; p < k; p++) {
      float acc = 0.0f;
      int32_t row_b = p * n;
      for (int32_t j = 0; j < n; j++) {
        acc += out_grad[row_out + j] * b[row_b + j];
      }
      a_grad[row_a + p] += acc;
    }
  }

  for (int32_t p = 0; p < k; p++) {
    int32_t row_b = p * n;
    for (int32_t i = 0; i < m; i++) {
      float a_val = a[i * k + p];
      int32_t row_out = i * n;
      for (int32_t j = 0; j < n; j++) {
        b_grad[row_b + j] += a_val * out_grad[row_out + j];
      }
    }
  }
}

void layernorm_f32(
  const float *a,
  const float *gamma,
  const float *beta,
  float *out,
  int32_t rows,
  int32_t axis_size,
  float eps,
  int32_t use_gamma,
  int32_t use_beta
) {
  for (int32_t row = 0; row < rows; row++) {
    int32_t offset = row * axis_size;
    float mean = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      mean += a[offset + j];
    }
    mean /= axis_size;
    float var = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      float diff = a[offset + j] - mean;
      var += diff * diff;
    }
    var /= axis_size;
    float inv_std = 1.0f / sqrtf(var + eps);
    for (int32_t j = 0; j < axis_size; j++) {
      float y = (a[offset + j] - mean) * inv_std;
      float val = y;
      if (use_gamma) val *= gamma[j];
      if (use_beta) val += beta[j];
      out[offset + j] = val;
    }
  }
}

void layernorm_backward_f32(
  const float *a,
  const float *gamma,
  const float *out_grad,
  float *in_grad,
  float *gamma_grad,
  float *beta_grad,
  int32_t rows,
  int32_t axis_size,
  float eps,
  int32_t use_gamma,
  int32_t use_beta,
  int32_t need_in_grad,
  int32_t need_gamma_grad,
  int32_t need_beta_grad
) {
  for (int32_t row = 0; row < rows; row++) {
    int32_t offset = row * axis_size;
    float mean = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      mean += a[offset + j];
    }
    mean /= axis_size;
    float var = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      float diff = a[offset + j] - mean;
      var += diff * diff;
    }
    var /= axis_size;
    float inv_std = 1.0f / sqrtf(var + eps);

    float sum_dy = 0.0f;
    float sum_dy_y = 0.0f;
    for (int32_t j = 0; j < axis_size; j++) {
      float dy = out_grad[offset + j];
      float y = (a[offset + j] - mean) * inv_std;
      float dy_gamma = use_gamma ? dy * gamma[j] : dy;
      sum_dy += dy_gamma;
      sum_dy_y += dy_gamma * y;
      if (need_gamma_grad) {
        gamma_grad[j] += dy * y;
      }
      if (need_beta_grad) {
        beta_grad[j] += dy;
      }
    }

    if (need_in_grad) {
      float scale = inv_std / (float)axis_size;
      for (int32_t j = 0; j < axis_size; j++) {
        float dy = out_grad[offset + j];
        float y = (a[offset + j] - mean) * inv_std;
        float dy_gamma = use_gamma ? dy * gamma[j] : dy;
        in_grad[offset + j] +=
          scale * ((float)axis_size * dy_gamma - sum_dy - y * sum_dy_y);
      }
    }
  }
}

void cross_entropy_f32(
  const float *logits,
  const float *targets,
  int32_t rows,
  int32_t cols,
  float *out_loss
) {
  float loss = 0.0f;
  for (int32_t row = 0; row < rows; row++) {
    int32_t offset = row * cols;
    float max_val = -INFINITY;
    for (int32_t j = 0; j < cols; j++) {
      float val = logits[offset + j];
      if (val > max_val) max_val = val;
    }
    float sum = 0.0f;
    for (int32_t j = 0; j < cols; j++) {
      sum += expf(logits[offset + j] - max_val);
    }
    float log_sum = logf(sum) + max_val;
    int32_t target = (int32_t)targets[row];
    loss += log_sum - logits[offset + target];
  }
  *out_loss = loss / (float)rows;
}

void cross_entropy_backward_f32(
  const float *logits,
  const float *targets,
  float *logits_grad,
  int32_t rows,
  int32_t cols
) {
  float inv_rows = 1.0f / (float)rows;
  for (int32_t row = 0; row < rows; row++) {
    int32_t offset = row * cols;
    float max_val = -INFINITY;
    for (int32_t j = 0; j < cols; j++) {
      float val = logits[offset + j];
      if (val > max_val) max_val = val;
    }
    float sum = 0.0f;
    for (int32_t j = 0; j < cols; j++) {
      sum += expf(logits[offset + j] - max_val);
    }
    int32_t target = (int32_t)targets[row];
    for (int32_t j = 0; j < cols; j++) {
      float softmax = expf(logits[offset + j] - max_val) / sum;
      float grad = softmax * inv_rows;
      if (j == target) {
        grad -= inv_rows;
      }
      logits_grad[offset + j] += grad;
    }
  }
}

static float gelu_f32(float x) {
  const float c = sqrtf(2.0f / (float)M_PI);
  float x2 = x * x;
  float x3 = x2 * x;
  float inner = c * (x + 0.044715f * x3);
  return 0.5f * x * (1.0f + tanhf(inner));
}

static float gelu_grad_f32(float x) {
  const float c = sqrtf(2.0f / (float)M_PI);
  float x2 = x * x;
  float x3 = x2 * x;
  float inner = c * (x + 0.044715f * x3);
  float t = tanhf(inner);
  float sech2 = 1.0f - t * t;
  float inner_grad = c * (1.0f + 3.0f * 0.044715f * x2);
  return 0.5f * (1.0f + t) + 0.5f * x * sech2 * inner_grad;
}

void matmul_bias_act_f32(
  const float *a,
  const float *b,
  const float *bias,
  float *out,
  int32_t m,
  int32_t k,
  int32_t n,
  int32_t activation
) {
  for (int32_t i = 0; i < m; i++) {
    int32_t row_out = i * n;
    int32_t row_a = i * k;
    for (int32_t j = 0; j < n; j++) {
      float sum = bias[j];
      for (int32_t p = 0; p < k; p++) {
        sum += a[row_a + p] * b[p * n + j];
      }
      float val = sum;
      if (activation == 1) {
        val = val > 0.0f ? val : 0.0f;
      } else if (activation == 2) {
        val = gelu_f32(val);
      }
      out[row_out + j] = val;
    }
  }
}

void matmul_bias_act_backward_f32(
  const float *a,
  const float *b,
  const float *bias,
  const float *out_grad,
  float *a_grad,
  float *b_grad,
  float *bias_grad,
  int32_t m,
  int32_t k,
  int32_t n,
  int32_t activation,
  int32_t need_a_grad,
  int32_t need_b_grad,
  int32_t need_bias_grad
) {
  for (int32_t i = 0; i < m; i++) {
    int32_t row_out = i * n;
    int32_t row_a = i * k;
    for (int32_t j = 0; j < n; j++) {
      float sum = bias[j];
      for (int32_t p = 0; p < k; p++) {
        sum += a[row_a + p] * b[p * n + j];
      }
      float grad = out_grad[row_out + j];
      if (activation == 1) {
        grad = sum > 0.0f ? grad : 0.0f;
      } else if (activation == 2) {
        grad *= gelu_grad_f32(sum);
      }
      if (need_bias_grad) {
        bias_grad[j] += grad;
      }
      for (int32_t p = 0; p < k; p++) {
        float a_val = a[row_a + p];
        float b_val = b[p * n + j];
        if (need_a_grad) {
          a_grad[row_a + p] += grad * b_val;
        }
        if (need_b_grad) {
          b_grad[p * n + j] += a_val * grad;
        }
      }
    }
  }
}

void attention_fwd_f32(
  const float *q,
  const float *k,
  const float *v,
  const float *mask,
  float *out,
  int32_t batch,
  int32_t tokens,
  int32_t heads,
  int32_t head_dim,
  int32_t use_mask
) {
  float inv_sqrt = 1.0f / sqrtf((float)head_dim);
  for (int32_t b = 0; b < batch; b++) {
    for (int32_t h = 0; h < heads; h++) {
      for (int32_t i = 0; i < tokens; i++) {
        int32_t qi_base = ((b * tokens + i) * heads + h) * head_dim;
        int32_t mask_base = ((b * heads + h) * tokens + i) * tokens;
        float max_val = -INFINITY;
        for (int32_t j = 0; j <= i; j++) {
          int32_t kj_base = ((b * tokens + j) * heads + h) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dot += q[qi_base + d] * k[kj_base + d];
          }
          dot *= inv_sqrt;
          if (dot > max_val) max_val = dot;
        }
        float sum = 0.0f;
        for (int32_t j = 0; j <= i; j++) {
          int32_t kj_base = ((b * tokens + j) * heads + h) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dot += q[qi_base + d] * k[kj_base + d];
          }
          dot = (dot * inv_sqrt) - max_val;
          sum += expf(dot);
        }
        int32_t out_base = qi_base;
        for (int32_t d = 0; d < head_dim; d++) {
          out[out_base + d] = 0.0f;
        }
        for (int32_t j = 0; j <= i; j++) {
          int32_t kj_base = ((b * tokens + j) * heads + h) * head_dim;
          int32_t vj_base = ((b * tokens + j) * heads + h) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dot += q[qi_base + d] * k[kj_base + d];
          }
          float weight = expf((dot * inv_sqrt) - max_val) / sum;
          if (use_mask) {
            weight *= mask[mask_base + j];
          }
          for (int32_t d = 0; d < head_dim; d++) {
            out[out_base + d] += weight * v[vj_base + d];
          }
        }
      }
    }
  }
}

void attention_bwd_f32(
  const float *q,
  const float *k,
  const float *v,
  const float *mask,
  const float *out_grad,
  float *q_grad,
  float *k_grad,
  float *v_grad,
  int32_t batch,
  int32_t tokens,
  int32_t heads,
  int32_t head_dim,
  int32_t need_q_grad,
  int32_t need_k_grad,
  int32_t need_v_grad,
  int32_t use_mask
) {
  float inv_sqrt = 1.0f / sqrtf((float)head_dim);
  for (int32_t b = 0; b < batch; b++) {
    for (int32_t h = 0; h < heads; h++) {
      for (int32_t i = 0; i < tokens; i++) {
        int32_t qi_base = ((b * tokens + i) * heads + h) * head_dim;
        int32_t mask_base = ((b * heads + h) * tokens + i) * tokens;
        float max_val = -INFINITY;
        for (int32_t j = 0; j <= i; j++) {
          int32_t kj_base = ((b * tokens + j) * heads + h) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dot += q[qi_base + d] * k[kj_base + d];
          }
          dot *= inv_sqrt;
          if (dot > max_val) max_val = dot;
        }
        float sum = 0.0f;
        for (int32_t j = 0; j <= i; j++) {
          int32_t kj_base = ((b * tokens + j) * heads + h) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dot += q[qi_base + d] * k[kj_base + d];
          }
          sum += expf((dot * inv_sqrt) - max_val);
        }
        float sum_p_dp = 0.0f;
        for (int32_t j = 0; j <= i; j++) {
          int32_t kj_base = ((b * tokens + j) * heads + h) * head_dim;
          int32_t vj_base = ((b * tokens + j) * heads + h) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dot += q[qi_base + d] * k[kj_base + d];
          }
          float p = expf((dot * inv_sqrt) - max_val) / sum;
          float dp = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dp += out_grad[qi_base + d] * v[vj_base + d];
          }
          if (use_mask) {
            dp *= mask[mask_base + j];
          }
          sum_p_dp += p * dp;
        }
        for (int32_t j = 0; j <= i; j++) {
          int32_t kj_base = ((b * tokens + j) * heads + h) * head_dim;
          int32_t vj_base = ((b * tokens + j) * heads + h) * head_dim;
          float dot = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dot += q[qi_base + d] * k[kj_base + d];
          }
          float p = expf((dot * inv_sqrt) - max_val) / sum;
          float dp = 0.0f;
          for (int32_t d = 0; d < head_dim; d++) {
            dp += out_grad[qi_base + d] * v[vj_base + d];
          }
          if (use_mask) {
            dp *= mask[mask_base + j];
          }
          float dS = p * (dp - sum_p_dp);
          for (int32_t d = 0; d < head_dim; d++) {
            if (need_v_grad) {
              float w = use_mask ? p * mask[mask_base + j] : p;
              v_grad[vj_base + d] += w * out_grad[qi_base + d];
            }
            if (need_q_grad) {
              q_grad[qi_base + d] += dS * k[kj_base + d] * inv_sqrt;
            }
            if (need_k_grad) {
              k_grad[kj_base + d] += dS * q[qi_base + d] * inv_sqrt;
            }
          }
        }
      }
    }
  }
}

void adamw_f32(
  float *param,
  const float *grad,
  float *m,
  float *v,
  int32_t size,
  float lr,
  float beta1,
  float beta2,
  float eps,
  float weight_decay,
  float bias_correction1,
  float bias_correction2
) {
  for (int32_t i = 0; i < size; i++) {
    float g = grad[i];
    float m_val = m[i] = beta1 * m[i] + (1.0f - beta1) * g;
    float v_val = v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
    float m_hat = m_val / bias_correction1;
    float v_hat = v_val / bias_correction2;
    float update = m_hat / (sqrtf(v_hat) + eps);
    param[i] -= lr * (update + weight_decay * param[i]);
  }
}
