/*
 * Shared library wrapper around MattGPT BPE tokenizer (bpe.h) for Python ctypes.
 * Enables 60M+ tok/s exact C BPE encoding inside Colab PyTorch data loaders.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "bpe.h"

BPETokenizer *bpe_lib_load(const char *path) {
  BPETokenizer *tok = (BPETokenizer *)calloc(1, sizeof(BPETokenizer));
  if (!tok) return NULL;
  if (bpe_load(tok, path) != 0) {
    free(tok);
    return NULL;
  }
  return tok;
}

void bpe_lib_free(BPETokenizer *tok) {
  if (!tok) return;
  bpe_free(tok);
  free(tok);
}

uint32_t bpe_lib_vocab_size(const BPETokenizer *tok) {
  return tok ? tok->vocab_size : 0;
}

int32_t bpe_lib_eot_id(const BPETokenizer *tok) {
  return tok ? tok->eot_id : -1;
}

int32_t bpe_lib_sys_id(const BPETokenizer *tok) {
  return tok ? tok->sys_id : -1;
}

int32_t bpe_lib_user_id(const BPETokenizer *tok) {
  return tok ? tok->user_id : -1;
}

int32_t bpe_lib_asst_id(const BPETokenizer *tok) {
  return tok ? tok->asst_id : -1;
}

uint32_t *bpe_lib_encode(
  const BPETokenizer *tok,
  const uint8_t *data,
  size_t len,
  size_t *out_len
) {
  if (!tok || !data) {
    if (out_len) *out_len = 0;
    return NULL;
  }
  return bpe_encode(tok, data, len, NULL, out_len);
}

uint8_t *bpe_lib_decode(
  const BPETokenizer *tok,
  const uint32_t *ids,
  size_t n_ids,
  size_t *out_len
) {
  if (!tok || !ids) {
    if (out_len) *out_len = 0;
    return NULL;
  }
  return bpe_decode(tok, ids, n_ids, NULL, out_len);
}

void bpe_lib_free_buf(void *p) {
  free(p);
}
