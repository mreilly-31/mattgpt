/*
 * MattGPT Byte-Level BPE Tokenizer (header-only C11)
 *
 * Features:
 *   - 256 raw byte base tokens (0..255): 100% lossless on any UTF-8 / binary input
 *   - Optional <|endoftext|> special token (ID 256) for clean document/story boundaries
 *   - GPT-2-style pre-tokenization (contractions, leading-space words, digits, punctuation)
 *   - Exact frequency-weighted BPE training with incremental pair-count updates
 *   - Exact lowest-rank BPE encoding with per-chunk memoization cache
 *   - Compact binary .bpe format (~21 KB for V=2048)
 */

#ifndef MATTGPT_BPE_H
#define MATTGPT_BPE_H

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BPE_MAGIC 0x31455042u /* "BPE1" */
#define BPE_VERSION 1u
#define BPE_MAX_CHUNK 64

#if defined(__GNUC__) || defined(__clang__)
#define BPE_API static __attribute__((unused))
#else
#define BPE_API static
#endif

typedef struct {
  uint32_t left;
  uint32_t right;
  uint32_t id;
} BPEMerge;

typedef struct {
  uint64_t key;   /* ((uint64_t)left << 32) | right */
  uint32_t rank;  /* 0 .. num_merges-1, UINT32_MAX = empty */
  uint32_t id;
} BPEMergeEntry;

typedef struct {
  uint32_t vocab_size;
  int32_t eot_id;         /* 256 if enabled, -1 if disabled */
  int32_t sys_id;         /* 257 if chat tokens enabled, else -1 */
  int32_t user_id;        /* 258 if chat tokens enabled, else -1 */
  int32_t asst_id;        /* 259 if chat tokens enabled, else -1 */
  uint32_t num_merges;
  BPEMerge *merges;

  /* Fast encode lookup: (left, right) -> (rank, new_id) */
  BPEMergeEntry *merge_table;
  size_t merge_table_cap; /* power of 2 */

  /* Fast decode table: token_id -> byte slice */
  uint8_t *str_arena;
  size_t str_arena_len;
  uint32_t *tok_offsets;
  uint16_t *tok_lens;
} BPETokenizer;

static inline uint64_t bpe_pair_key(uint32_t a, uint32_t b) {
  return ((uint64_t)a << 32) | (uint64_t)b;
}

static inline uint64_t bpe_hash_u64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

static inline uint64_t bpe_hash_bytes(const uint8_t *p, size_t len) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < len; i++) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static inline int bpe_is_letter(uint8_t c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0x80);
}

static inline int bpe_is_digit(uint8_t c) {
  return c >= '0' && c <= '9';
}

static inline int bpe_is_space(uint8_t c) {
  return c == ' ' || c == '\t' || c == '\v' || c == '\f';
}

static inline int bpe_is_newline(uint8_t c) {
  return c == '\n' || c == '\r';
}

static inline int bpe_is_punct(uint8_t c) {
  return !bpe_is_letter(c) && !bpe_is_digit(c) && !bpe_is_space(c) && !bpe_is_newline(c);
}

static inline uint8_t bpe_tolower_ascii(uint8_t c) {
  return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + ('a' - 'A')) : c;
}

/*
 * GPT-2-inspired pre-tokenizer.
 * Always advances pos by at least 1 byte and at most BPE_MAX_CHUNK bytes,
 * guaranteeing lossless concatenation across the entire input.
 */
static size_t bpe_next_chunk(const uint8_t *data, size_t len, size_t pos) {
  if (pos >= len) return pos;
  size_t max_end = pos + BPE_MAX_CHUNK;
  if (max_end > len) max_end = len;
  uint8_t c = data[pos];

  /* 1. English contractions: 's, 't, 'm, 'd, 're, 've, 'll */
  if (c == '\'' && pos + 1 < max_end) {
    uint8_t c1 = bpe_tolower_ascii(data[pos + 1]);
    if (pos + 2 < max_end) {
      uint8_t c2 = bpe_tolower_ascii(data[pos + 2]);
      if (((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) &&
          (pos + 3 >= len || !bpe_is_letter(data[pos + 3]))) {
        return pos + 3;
      }
    }
    if ((c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') &&
        (pos + 2 >= len || !bpe_is_letter(data[pos + 2]))) {
      return pos + 2;
    }
  }

  /* 2. Optional single leading space + letters/digits/punctuation */
  if (c == ' ' && pos + 1 < max_end) {
    uint8_t next = data[pos + 1];
    if (bpe_is_letter(next)) {
      size_t p = pos + 2;
      while (p < max_end && bpe_is_letter(data[p])) p++;
      return p;
    }
    if (bpe_is_digit(next)) {
      size_t p = pos + 2;
      size_t lim = pos + 4 < max_end ? pos + 4 : max_end;
      while (p < lim && bpe_is_digit(data[p])) p++;
      return p;
    }
    if (bpe_is_punct(next)) {
      size_t p = pos + 2;
      size_t lim = pos + 5 < max_end ? pos + 5 : max_end;
      while (p < lim && data[p] == next) p++;
      return p;
    }
  }

  /* 3. Letters */
  if (bpe_is_letter(c)) {
    size_t p = pos + 1;
    while (p < max_end && bpe_is_letter(data[p])) p++;
    return p;
  }

  /* 4. Digits (grouped up to 3, like GPT-4 cl100k) */
  if (bpe_is_digit(c)) {
    size_t p = pos + 1;
    size_t lim = pos + 3 < max_end ? pos + 3 : max_end;
    while (p < lim && bpe_is_digit(data[p])) p++;
    return p;
  }

  /* 5. Newlines */
  if (bpe_is_newline(c)) {
    size_t p = pos + 1;
    if (c == '\r' && p < max_end && data[p] == '\n') p++;
    size_t lim = pos + 4 < max_end ? pos + 4 : max_end;
    while (p < lim && bpe_is_newline(data[p])) p++;
    return p;
  }

  /* 6. Runs of spaces/tabs (leave last single space if followed by non-space) */
  if (bpe_is_space(c)) {
    size_t p = pos + 1;
    while (p < max_end && bpe_is_space(data[p])) p++;
    if (p - pos > 1 && p < len && data[p - 1] == ' ' && !bpe_is_space(data[p]) && !bpe_is_newline(data[p])) {
      p--;
    }
    return p;
  }

  /* 7. Punctuation (group runs of identical symbol up to 4, keep distinct symbols separate) */
  {
    size_t p = pos + 1;
    size_t lim = pos + 4 < max_end ? pos + 4 : max_end;
    while (p < lim && data[p] == c) p++;
    return p;
  }
}

static void bpe_free(BPETokenizer *tok) {
  free(tok->merges);
  free(tok->merge_table);
  free(tok->str_arena);
  free(tok->tok_offsets);
  free(tok->tok_lens);
  memset(tok, 0, sizeof(*tok));
  tok->eot_id = -1;
  tok->sys_id = -1;
  tok->user_id = -1;
  tok->asst_id = -1;
}

static int bpe_build_tables(BPETokenizer *tok) {
  /* Build open-addressing merge lookup table */
  size_t cap = 64;
  while (cap < (size_t)tok->num_merges * 4) cap <<= 1;
  tok->merge_table_cap = cap;
  tok->merge_table = (BPEMergeEntry *)malloc(cap * sizeof(BPEMergeEntry));
  if (!tok->merge_table) return -1;
  for (size_t i = 0; i < cap; i++) tok->merge_table[i].rank = UINT32_MAX;

  size_t mask = cap - 1;
  for (uint32_t r = 0; r < tok->num_merges; r++) {
    uint64_t k = bpe_pair_key(tok->merges[r].left, tok->merges[r].right);
    size_t slot = (size_t)bpe_hash_u64(k) & mask;
    while (tok->merge_table[slot].rank != UINT32_MAX) {
      slot = (slot + 1) & mask;
    }
    tok->merge_table[slot].key = k;
    tok->merge_table[slot].rank = r;
    tok->merge_table[slot].id = tok->merges[r].id;
  }

  /* Build decode byte arena */
  tok->tok_offsets = (uint32_t *)calloc(tok->vocab_size, sizeof(uint32_t));
  tok->tok_lens = (uint16_t *)calloc(tok->vocab_size, sizeof(uint16_t));
  if (!tok->tok_offsets || !tok->tok_lens) return -1;

  size_t total_bytes = 256;
  const char *special_strs[4] = { "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>" };
  int32_t special_ids[4] = { tok->eot_id, tok->sys_id, tok->user_id, tok->asst_id };
  for (int s = 0; s < 4; s++) {
    if (special_ids[s] >= 0 && (uint32_t)special_ids[s] < tok->vocab_size) {
      size_t slen = strlen(special_strs[s]);
      tok->tok_lens[special_ids[s]] = (uint16_t)slen;
      total_bytes += slen;
    }
  }
  for (uint32_t i = 0; i < 256 && i < tok->vocab_size; i++) {
    tok->tok_lens[i] = 1;
  }
  for (uint32_t r = 0; r < tok->num_merges; r++) {
    uint32_t l = tok->merges[r].left;
    uint32_t rr = tok->merges[r].right;
    uint32_t id = tok->merges[r].id;
    if (id >= tok->vocab_size || l >= tok->vocab_size || rr >= tok->vocab_size) return -1;
    uint16_t blen = (uint16_t)(tok->tok_lens[l] + tok->tok_lens[rr]);
    tok->tok_lens[id] = blen;
    total_bytes += blen;
  }

  tok->str_arena = (uint8_t *)malloc(total_bytes + 1);
  if (!tok->str_arena) return -1;
  size_t off = 0;
  for (uint32_t i = 0; i < 256 && i < tok->vocab_size; i++) {
    tok->tok_offsets[i] = (uint32_t)off;
    tok->str_arena[off++] = (uint8_t)i;
  }
  for (int s = 0; s < 4; s++) {
    if (special_ids[s] >= 0 && (uint32_t)special_ids[s] < tok->vocab_size) {
      size_t slen = strlen(special_strs[s]);
      tok->tok_offsets[special_ids[s]] = (uint32_t)off;
      memcpy(tok->str_arena + off, special_strs[s], slen);
      off += slen;
    }
  }
  for (uint32_t r = 0; r < tok->num_merges; r++) {
    uint32_t l = tok->merges[r].left;
    uint32_t rr = tok->merges[r].right;
    uint32_t id = tok->merges[r].id;
    tok->tok_offsets[id] = (uint32_t)off;
    memcpy(tok->str_arena + off, tok->str_arena + tok->tok_offsets[l], tok->tok_lens[l]);
    off += tok->tok_lens[l];
    memcpy(tok->str_arena + off, tok->str_arena + tok->tok_offsets[rr], tok->tok_lens[rr]);
    off += tok->tok_lens[rr];
  }
  tok->str_arena_len = off;
  return 0;
}

static inline int bpe_lookup_merge(
  const BPETokenizer *tok,
  uint32_t left,
  uint32_t right,
  uint32_t *out_rank,
  uint32_t *out_id
) {
  if (!tok->merge_table || tok->merge_table_cap == 0) return 0;
  uint64_t k = bpe_pair_key(left, right);
  size_t mask = tok->merge_table_cap - 1;
  size_t slot = (size_t)bpe_hash_u64(k) & mask;
  while (tok->merge_table[slot].rank != UINT32_MAX) {
    if (tok->merge_table[slot].key == k) {
      *out_rank = tok->merge_table[slot].rank;
      *out_id = tok->merge_table[slot].id;
      return 1;
    }
    slot = (slot + 1) & mask;
  }
  return 0;
}

static inline const uint8_t *bpe_token_bytes(const BPETokenizer *tok, uint32_t id, size_t *out_len) {
  if (id >= tok->vocab_size) {
    if (out_len) *out_len = 0;
    return NULL;
  }
  if (out_len) *out_len = tok->tok_lens[id];
  return tok->str_arena + tok->tok_offsets[id];
}

/* ----------------------------------------------------------------------------
 * Save / Load .bpe file
 * ---------------------------------------------------------------------------- */

BPE_API int bpe_save(const BPETokenizer *tok, const char *path) {
  FILE *f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "[bpe] failed to open %s for writing\n", path);
    return -1;
  }
  int has_chat = (tok->sys_id >= 0 && tok->user_id >= 0 && tok->asst_id >= 0);
  uint32_t ver = has_chat ? 2u : 1u;
  uint32_t hdr[5] = {
    BPE_MAGIC,
    ver,
    tok->vocab_size,
    (uint32_t)tok->eot_id,
    tok->num_merges
  };
  if (fwrite(hdr, sizeof(uint32_t), 5, f) != 5) {
    fclose(f);
    return -1;
  }
  if (has_chat) {
    uint32_t nspec = 4u;
    if (fwrite(&nspec, sizeof(uint32_t), 1, f) != 1) {
      fclose(f);
      return -1;
    }
  }
  if (tok->num_merges > 0 && fwrite(tok->merges, sizeof(BPEMerge), tok->num_merges, f) != tok->num_merges) {
    fclose(f);
    fprintf(stderr, "[bpe] failed writing %s\n", path);
    return -1;
  }
  fclose(f);
  return 0;
}

static int bpe_load(BPETokenizer *tok, const char *path) {
  memset(tok, 0, sizeof(*tok));
  tok->eot_id = -1;
  tok->sys_id = -1;
  tok->user_id = -1;
  tok->asst_id = -1;
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "[bpe] failed to open %s\n", path);
    return -1;
  }
  uint32_t hdr[5];
  if (fread(hdr, sizeof(uint32_t), 5, f) != 5 || hdr[0] != BPE_MAGIC || (hdr[1] != 1u && hdr[1] != 2u)) {
    fclose(f);
    fprintf(stderr, "[bpe] invalid header in %s\n", path);
    return -1;
  }
  tok->vocab_size = hdr[2];
  tok->eot_id = (int32_t)hdr[3];
  tok->num_merges = hdr[4];
  if (hdr[1] == 2u) {
    uint32_t nspec = 0;
    if (fread(&nspec, sizeof(uint32_t), 1, f) != 1) {
      fclose(f);
      return -1;
    }
    if (nspec >= 4u) {
      tok->eot_id = 256;
      tok->sys_id = 257;
      tok->user_id = 258;
      tok->asst_id = 259;
    }
  }
  if (tok->vocab_size < 256 || tok->num_merges > tok->vocab_size) {
    fclose(f);
    fprintf(stderr, "[bpe] corrupt header in %s\n", path);
    return -1;
  }
  if (tok->num_merges > 0) {
    tok->merges = (BPEMerge *)malloc(tok->num_merges * sizeof(BPEMerge));
    if (!tok->merges || fread(tok->merges, sizeof(BPEMerge), tok->num_merges, f) != tok->num_merges) {
      fclose(f);
      bpe_free(tok);
      fprintf(stderr, "[bpe] truncated merges in %s\n", path);
      return -1;
    }
  }
  fclose(f);
  if (bpe_build_tables(tok) != 0) {
    bpe_free(tok);
    return -1;
  }
  return 0;
}

/* ----------------------------------------------------------------------------
 * Fast Exact BPE Training
 * ---------------------------------------------------------------------------- */

typedef struct {
  uint8_t bytes[BPE_MAX_CHUNK];
  uint8_t blen;
  uint64_t count;
  uint32_t *ids;
  int len;
} BPETrainWord;

typedef struct {
  uint64_t key;
  int64_t count;
} BPEPairEntry;

typedef struct {
  BPEPairEntry *entries;
  size_t num_entries;
  size_t entry_cap;
  int32_t *ht;    /* hash -> index into entries, -1 = empty */
  size_t ht_cap;  /* power of 2 */
} BPEPairTable;

static void bpe_pt_init(BPEPairTable *pt, size_t init_cap) {
  pt->entry_cap = init_cap;
  pt->num_entries = 0;
  pt->entries = (BPEPairEntry *)malloc(pt->entry_cap * sizeof(BPEPairEntry));
  pt->ht_cap = init_cap * 2;
  pt->ht = (int32_t *)malloc(pt->ht_cap * sizeof(int32_t));
  for (size_t i = 0; i < pt->ht_cap; i++) pt->ht[i] = -1;
}

static void bpe_pt_free(BPEPairTable *pt) {
  free(pt->entries);
  free(pt->ht);
}

static void bpe_pt_grow(BPEPairTable *pt) {
  size_t new_ecap = pt->entry_cap * 2;
  pt->entries = (BPEPairEntry *)realloc(pt->entries, new_ecap * sizeof(BPEPairEntry));
  pt->entry_cap = new_ecap;

  size_t new_htcap = pt->ht_cap * 2;
  free(pt->ht);
  pt->ht = (int32_t *)malloc(new_htcap * sizeof(int32_t));
  for (size_t i = 0; i < new_htcap; i++) pt->ht[i] = -1;
  pt->ht_cap = new_htcap;

  size_t mask = new_htcap - 1;
  for (size_t i = 0; i < pt->num_entries; i++) {
    size_t slot = (size_t)bpe_hash_u64(pt->entries[i].key) & mask;
    while (pt->ht[slot] != -1) slot = (slot + 1) & mask;
    pt->ht[slot] = (int32_t)i;
  }
}

static inline void bpe_pt_add(BPEPairTable *pt, uint64_t key, int64_t delta) {
  if ((pt->num_entries + 1) * 2 >= pt->ht_cap) {
    bpe_pt_grow(pt);
  }
  size_t mask = pt->ht_cap - 1;
  size_t slot = (size_t)bpe_hash_u64(key) & mask;
  while (pt->ht[slot] != -1) {
    int32_t idx = pt->ht[slot];
    if (pt->entries[idx].key == key) {
      pt->entries[idx].count += delta;
      return;
    }
    slot = (slot + 1) & mask;
  }
  if (pt->num_entries >= pt->entry_cap) {
    bpe_pt_grow(pt);
    mask = pt->ht_cap - 1;
    slot = (size_t)bpe_hash_u64(key) & mask;
    while (pt->ht[slot] != -1) slot = (slot + 1) & mask;
  }
  int32_t idx = (int32_t)pt->num_entries++;
  pt->entries[idx].key = key;
  pt->entries[idx].count = delta;
  pt->ht[slot] = idx;
}

static void bpe_count_chunks_in_span(
  const uint8_t *span,
  size_t span_len,
  BPETrainWord **words_ptr,
  size_t *n_words_ptr,
  size_t *cap_words_ptr,
  int32_t **ht_ptr,
  size_t *ht_cap_ptr
) {
  BPETrainWord *words = *words_ptr;
  size_t n_words = *n_words_ptr;
  size_t cap_words = *cap_words_ptr;
  int32_t *ht = *ht_ptr;
  size_t ht_cap = *ht_cap_ptr;

  size_t pos = 0;
  while (pos < span_len) {
    size_t next = bpe_next_chunk(span, span_len, pos);
    size_t clen = next - pos;
    const uint8_t *chunk = span + pos;
    pos = next;

    if ((n_words + 1) * 2 >= ht_cap) {
      size_t new_ht_cap = ht_cap * 2;
      int32_t *new_ht = (int32_t *)malloc(new_ht_cap * sizeof(int32_t));
      for (size_t i = 0; i < new_ht_cap; i++) new_ht[i] = -1;
      size_t mask = new_ht_cap - 1;
      for (size_t i = 0; i < n_words; i++) {
        size_t slot = (size_t)bpe_hash_bytes(words[i].bytes, words[i].blen) & mask;
        while (new_ht[slot] != -1) slot = (slot + 1) & mask;
        new_ht[slot] = (int32_t)i;
      }
      free(ht);
      ht = new_ht;
      ht_cap = new_ht_cap;
    }

    size_t mask = ht_cap - 1;
    size_t slot = (size_t)bpe_hash_bytes(chunk, clen) & mask;
    int found = 0;
    while (ht[slot] != -1) {
      int32_t idx = ht[slot];
      if (words[idx].blen == clen && memcmp(words[idx].bytes, chunk, clen) == 0) {
        words[idx].count++;
        found = 1;
        break;
      }
      slot = (slot + 1) & mask;
    }
    if (!found) {
      if (n_words >= cap_words) {
        cap_words *= 2;
        words = (BPETrainWord *)realloc(words, cap_words * sizeof(BPETrainWord));
      }
      BPETrainWord *w = &words[n_words];
      memcpy(w->bytes, chunk, clen);
      w->blen = (uint8_t)clen;
      w->count = 1;
      w->ids = NULL;
      w->len = 0;
      ht[slot] = (int32_t)n_words;
      n_words++;
    }
  }

  *words_ptr = words;
  *n_words_ptr = n_words;
  *cap_words_ptr = cap_words;
  *ht_ptr = ht;
  *ht_cap_ptr = ht_cap;
}

BPE_API int bpe_train(
  BPETokenizer *tok,
  const uint8_t *data,
  size_t len,
  uint32_t target_vocab,
  int num_special, /* 0 = none, 1 = eot only (256), 4 = eot/sys/user/asst (256..259) */
  const char *eot_delim,
  uint64_t min_freq,
  int verbose
) {
  memset(tok, 0, sizeof(*tok));
  tok->eot_id = num_special >= 1 ? 256 : -1;
  tok->sys_id = num_special >= 4 ? 257 : -1;
  tok->user_id = num_special >= 4 ? 258 : -1;
  tok->asst_id = num_special >= 4 ? 259 : -1;
  uint32_t first_merge_id = 256u + (uint32_t)(num_special >= 4 ? 4 : (num_special >= 1 ? 1 : 0));
  if (target_vocab < first_merge_id) target_vocab = first_merge_id;
  uint32_t max_merges = target_vocab - first_merge_id;

  size_t cap_words = 16384;
  size_t n_words = 0;
  BPETrainWord *words = (BPETrainWord *)malloc(cap_words * sizeof(BPETrainWord));
  size_t ht_cap = 65536;
  int32_t *ht = (int32_t *)malloc(ht_cap * sizeof(int32_t));
  for (size_t i = 0; i < ht_cap; i++) ht[i] = -1;

  size_t delim_len = (eot_delim && eot_delim[0]) ? strlen(eot_delim) : 0;
  size_t doc_count = 0;
  if (delim_len > 0) {
    size_t pos = 0;
    while (pos < len) {
      const uint8_t *found = NULL;
      if (len - pos >= delim_len) {
        /* Fast scan for first byte of delimiter */
        const uint8_t *cur = data + pos;
        const uint8_t *end = data + len - delim_len + 1;
        while (cur < end) {
          const uint8_t *m = (const uint8_t *)memchr(cur, (unsigned char)eot_delim[0], (size_t)(end - cur));
          if (!m) break;
          if (memcmp(m, eot_delim, delim_len) == 0) {
            found = m;
            break;
          }
          cur = m + 1;
        }
      }
      size_t span_end = found ? (size_t)(found - data) : len;
      if (span_end > pos) {
        bpe_count_chunks_in_span(data + pos, span_end - pos, &words, &n_words, &cap_words, &ht, &ht_cap);
        doc_count++;
      }
      pos = found ? (span_end + delim_len) : len;
    }
  } else {
    bpe_count_chunks_in_span(data, len, &words, &n_words, &cap_words, &ht, &ht_cap);
    doc_count = 1;
  }
  free(ht);

  uint64_t total_chunks = 0;
  uint32_t *id_pool = (uint32_t *)malloc(n_words * BPE_MAX_CHUNK * sizeof(uint32_t));
  for (size_t i = 0; i < n_words; i++) {
    words[i].ids = id_pool + i * BPE_MAX_CHUNK;
    words[i].len = words[i].blen;
    for (int j = 0; j < words[i].len; j++) words[i].ids[j] = words[i].bytes[j];
    total_chunks += words[i].count;
  }

  if (verbose) {
    printf("[bpe] scanned %zu bytes (%zu docs) -> %llu chunks (%zu unique)\n",
           len, doc_count, (unsigned long long)total_chunks, n_words);
  }

  /* Initialize exact pair frequency table */
  BPEPairTable pt;
  bpe_pt_init(&pt, 65536);
  for (size_t i = 0; i < n_words; i++) {
    BPETrainWord *w = &words[i];
    for (int j = 0; j + 1 < w->len; j++) {
      bpe_pt_add(&pt, bpe_pair_key(w->ids[j], w->ids[j + 1]), (int64_t)w->count);
    }
  }

  tok->merges = (BPEMerge *)malloc((max_merges > 0 ? max_merges : 1) * sizeof(BPEMerge));
  tok->num_merges = 0;

  for (uint32_t step = 0; step < max_merges; step++) {
    int64_t best_count = 0;
    uint64_t best_key = UINT64_MAX;
    for (size_t i = 0; i < pt.num_entries; i++) {
      int64_t c = pt.entries[i].count;
      if (c > best_count || (c == best_count && c > 0 && pt.entries[i].key < best_key)) {
        best_count = c;
        best_key = pt.entries[i].key;
      }
    }
    if (best_count < (int64_t)min_freq) break;

    uint32_t a = (uint32_t)(best_key >> 32);
    uint32_t b = (uint32_t)(best_key & 0xFFFFFFFFu);
    uint32_t new_id = first_merge_id + step;
    tok->merges[tok->num_merges++] = (BPEMerge){ .left = a, .right = b, .id = new_id };

    /* Apply merge to every word containing (a, b) and update pair counts exactly */
    for (size_t i = 0; i < n_words; i++) {
      BPETrainWord *w = &words[i];
      if (w->len < 2) continue;
      int has_pair = 0;
      for (int j = 0; j + 1 < w->len; j++) {
        if (w->ids[j] == a && w->ids[j + 1] == b) {
          has_pair = 1;
          break;
        }
      }
      if (!has_pair) continue;

      int64_t wc = (int64_t)w->count;
      for (int j = 0; j + 1 < w->len; j++) {
        bpe_pt_add(&pt, bpe_pair_key(w->ids[j], w->ids[j + 1]), -wc);
      }

      int out_len = 0;
      for (int j = 0; j < w->len; ) {
        if (j + 1 < w->len && w->ids[j] == a && w->ids[j + 1] == b) {
          w->ids[out_len++] = new_id;
          j += 2;
        } else {
          w->ids[out_len++] = w->ids[j++];
        }
      }
      w->len = out_len;

      for (int j = 0; j + 1 < w->len; j++) {
        bpe_pt_add(&pt, bpe_pair_key(w->ids[j], w->ids[j + 1]), wc);
      }
    }

    if (verbose && ((step + 1) % 250 == 0 || step + 1 == max_merges)) {
      printf("[bpe] merge %u/%u (id=%u, freq=%lld)\n",
             step + 1, max_merges, new_id, (long long)best_count);
    }
  }

  tok->vocab_size = first_merge_id + tok->num_merges;
  bpe_pt_free(&pt);
  free(id_pool);
  free(words);

  return bpe_build_tables(tok);
}

/* ----------------------------------------------------------------------------
 * Fast Exact BPE Encoding & Decoding
 * ---------------------------------------------------------------------------- */

static int bpe_encode_chunk(const BPETokenizer *tok, const uint8_t *chunk, size_t clen, uint32_t *out_ids) {
  int n = (int)clen;
  for (int i = 0; i < n; i++) out_ids[i] = chunk[i];
  if (n < 2 || tok->num_merges == 0) return n;

  for (;;) {
    uint32_t best_rank = UINT32_MAX;
    uint32_t best_a = 0, best_b = 0, best_id = 0;
    for (int i = 0; i + 1 < n; i++) {
      uint32_t rank, id;
      if (bpe_lookup_merge(tok, out_ids[i], out_ids[i + 1], &rank, &id)) {
        if (rank < best_rank) {
          best_rank = rank;
          best_a = out_ids[i];
          best_b = out_ids[i + 1];
          best_id = id;
        }
      }
    }
    if (best_rank == UINT32_MAX) break;

    int out_n = 0;
    for (int i = 0; i < n; ) {
      if (i + 1 < n && out_ids[i] == best_a && out_ids[i + 1] == best_b) {
        out_ids[out_n++] = best_id;
        i += 2;
      } else {
        out_ids[out_n++] = out_ids[i++];
      }
    }
    n = out_n;
    if (n < 2) break;
  }
  return n;
}

typedef struct {
  uint8_t bytes[BPE_MAX_CHUNK];
  uint8_t blen;
  uint8_t n_ids;
  uint32_t ids[BPE_MAX_CHUNK];
} BPEEncodeCacheEntry;

static uint32_t *bpe_encode(
  const BPETokenizer *tok,
  const uint8_t *data,
  size_t len,
  const char *eot_delim,
  size_t *out_len
) {
  size_t out_cap = len / 2 + 64;
  if (out_cap < 64) out_cap = 64;
  uint32_t *out = (uint32_t *)malloc(out_cap * sizeof(uint32_t));
  size_t n_out = 0;

  /* Chunk memoization cache for large inputs */
  int use_cache = (len >= 4096);
  size_t c_ht_cap = use_cache ? 65536 : 0;
  size_t c_cap = use_cache ? 16384 : 0;
  size_t c_num = 0;
  int32_t *c_ht = NULL;
  BPEEncodeCacheEntry *c_entries = NULL;
  if (use_cache) {
    c_ht = (int32_t *)malloc(c_ht_cap * sizeof(int32_t));
    for (size_t i = 0; i < c_ht_cap; i++) c_ht[i] = -1;
    c_entries = (BPEEncodeCacheEntry *)malloc(c_cap * sizeof(BPEEncodeCacheEntry));
  }

  size_t delim_len = (eot_delim && eot_delim[0] && tok->eot_id >= 0) ? strlen(eot_delim) : 0;
  uint32_t tmp_ids[BPE_MAX_CHUNK];

  size_t pos = 0;
  while (pos < len) {
    const uint8_t *found = NULL;
    if (delim_len > 0 && len - pos >= delim_len) {
      const uint8_t *cur = data + pos;
      const uint8_t *end = data + len - delim_len + 1;
      while (cur < end) {
        const uint8_t *m = (const uint8_t *)memchr(cur, (unsigned char)eot_delim[0], (size_t)(end - cur));
        if (!m) break;
        if (memcmp(m, eot_delim, delim_len) == 0) {
          found = m;
          break;
        }
        cur = m + 1;
      }
    }
    size_t span_end = found ? (size_t)(found - data) : len;

    size_t p = pos;
    while (p < span_end) {
      size_t next = bpe_next_chunk(data, span_end, p);
      size_t clen = next - p;
      const uint8_t *chunk = data + p;
      p = next;

      const uint32_t *src_ids = tmp_ids;
      int n_ids = 0;

      if (use_cache) {
        if ((c_num + 1) * 2 >= c_ht_cap) {
          size_t new_ht_cap = c_ht_cap * 2;
          int32_t *new_ht = (int32_t *)malloc(new_ht_cap * sizeof(int32_t));
          for (size_t i = 0; i < new_ht_cap; i++) new_ht[i] = -1;
          size_t mask = new_ht_cap - 1;
          for (size_t i = 0; i < c_num; i++) {
            size_t slot = (size_t)bpe_hash_bytes(c_entries[i].bytes, c_entries[i].blen) & mask;
            while (new_ht[slot] != -1) slot = (slot + 1) & mask;
            new_ht[slot] = (int32_t)i;
          }
          free(c_ht);
          c_ht = new_ht;
          c_ht_cap = new_ht_cap;
        }
        size_t mask = c_ht_cap - 1;
        size_t slot = (size_t)bpe_hash_bytes(chunk, clen) & mask;
        int hit = 0;
        while (c_ht[slot] != -1) {
          int32_t idx = c_ht[slot];
          if (c_entries[idx].blen == clen && memcmp(c_entries[idx].bytes, chunk, clen) == 0) {
            src_ids = c_entries[idx].ids;
            n_ids = c_entries[idx].n_ids;
            hit = 1;
            break;
          }
          slot = (slot + 1) & mask;
        }
        if (!hit) {
          n_ids = bpe_encode_chunk(tok, chunk, clen, tmp_ids);
          if (c_num >= c_cap) {
            c_cap *= 2;
            c_entries = (BPEEncodeCacheEntry *)realloc(c_entries, c_cap * sizeof(BPEEncodeCacheEntry));
          }
          BPEEncodeCacheEntry *e = &c_entries[c_num];
          memcpy(e->bytes, chunk, clen);
          e->blen = (uint8_t)clen;
          e->n_ids = (uint8_t)n_ids;
          memcpy(e->ids, tmp_ids, (size_t)n_ids * sizeof(uint32_t));
          c_ht[slot] = (int32_t)c_num;
          c_num++;
        }
      } else {
        n_ids = bpe_encode_chunk(tok, chunk, clen, tmp_ids);
      }

      if (n_out + (size_t)n_ids + 2 > out_cap) {
        while (n_out + (size_t)n_ids + 2 > out_cap) out_cap *= 2;
        out = (uint32_t *)realloc(out, out_cap * sizeof(uint32_t));
      }
      memcpy(out + n_out, src_ids, (size_t)n_ids * sizeof(uint32_t));
      n_out += (size_t)n_ids;
    }

    if (found) {
      if (n_out + 2 > out_cap) {
        out_cap *= 2;
        out = (uint32_t *)realloc(out, out_cap * sizeof(uint32_t));
      }
      out[n_out++] = (uint32_t)tok->eot_id;
      pos = span_end + delim_len;
    } else {
      pos = len;
    }
  }

  free(c_ht);
  free(c_entries);
  *out_len = n_out;
  return out;
}

BPE_API uint8_t *bpe_decode(
  const BPETokenizer *tok,
  const uint32_t *ids,
  size_t n_ids,
  const char *eot_replacement,
  size_t *out_len
) {
  size_t eot_rep_len = eot_replacement ? strlen(eot_replacement) : 0;
  size_t total = 0;
  for (size_t i = 0; i < n_ids; i++) {
    if (tok->eot_id >= 0 && ids[i] == (uint32_t)tok->eot_id && eot_replacement) {
      total += eot_rep_len;
    } else if (ids[i] < tok->vocab_size) {
      total += tok->tok_lens[ids[i]];
    }
  }
  uint8_t *buf = (uint8_t *)malloc(total + 1);
  size_t off = 0;
  for (size_t i = 0; i < n_ids; i++) {
    if (tok->eot_id >= 0 && ids[i] == (uint32_t)tok->eot_id && eot_replacement) {
      memcpy(buf + off, eot_replacement, eot_rep_len);
      off += eot_rep_len;
    } else if (ids[i] < tok->vocab_size) {
      size_t blen = tok->tok_lens[ids[i]];
      memcpy(buf + off, tok->str_arena + tok->tok_offsets[ids[i]], blen);
      off += blen;
    }
  }
  buf[off] = '\0';
  if (out_len) *out_len = off;
  return buf;
}

#endif /* MATTGPT_BPE_H */
