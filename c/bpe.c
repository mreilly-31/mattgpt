/*
 * Standalone CLI for MattGPT Byte-Level BPE Tokenizer
 *
 * Usage:
 *   ./bpe train  <input.txt> <out.bpe> [--vocab 2048] [--eot-delim "\n\n---\n\n"] [--no-eot] [--min-freq 2]
 *   ./bpe encode <tok.bpe> <input.txt> <out.tokens.bin> [--eot-delim "\n\n---\n\n"]
 *   ./bpe decode <tok.bpe> <in.tokens.bin> [max_tokens] [--eot-delim "\n\n---\n\n"]
 *   ./bpe info   <tok.bpe>
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "bpe.h"

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static char *unescape_str(const char *s) {
  size_t n = strlen(s);
  char *out = (char *)malloc(n + 1);
  size_t j = 0;
  for (size_t i = 0; i < n; i++) {
    if (s[i] == '\\' && i + 1 < n) {
      char c = s[i + 1];
      if (c == 'n') { out[j++] = '\n'; i++; continue; }
      if (c == 'r') { out[j++] = '\r'; i++; continue; }
      if (c == 't') { out[j++] = '\t'; i++; continue; }
      if (c == '\\') { out[j++] = '\\'; i++; continue; }
    }
    out[j++] = s[i];
  }
  out[j] = '\0';
  return out;
}

static uint8_t *mmap_file(const char *path, size_t *out_len, int *out_fd) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    fprintf(stderr, "[bpe] cannot open %s\n", path);
    return NULL;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    close(fd);
    fprintf(stderr, "[bpe] empty or unreadable file %s\n", path);
    return NULL;
  }
  void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    close(fd);
    return NULL;
  }
  *out_len = (size_t)st.st_size;
  *out_fd = fd;
  return (uint8_t *)map;
}

static void print_escaped(const uint8_t *b, size_t len) {
  putchar('"');
  for (size_t i = 0; i < len; i++) {
    uint8_t c = b[i];
    if (c == '\n') printf("\\n");
    else if (c == '\r') printf("\\r");
    else if (c == '\t') printf("\\t");
    else if (c == '"') printf("\\\"");
    else if (c == '\\') printf("\\\\");
    else if (c >= 32 && c < 127) putchar((int)c);
    else printf("\\x%02x", c);
  }
  putchar('"');
}

static void usage(void) {
  fprintf(stderr,
    "Usage:\n"
    "  bpe train  <input.txt> <out.bpe> [--vocab 2048] [--eot-delim \"\\n\\n---\\n\\n\"] [--no-eot] [--min-freq 2]\n"
    "  bpe encode <tok.bpe> <input.txt> <out.tokens.bin> [--eot-delim \"\\n\\n---\\n\\n\"]\n"
    "  bpe decode <tok.bpe> <in.tokens.bin> [max_tokens] [--eot-delim \"\\n\\n---\\n\\n\"]\n"
    "  bpe sft    <tok.bpe> <in.tsv> <out.sft.bin> [--ctx 256]\n"
    "  bpe info   <tok.bpe>\n"
  );
}

int main(int argc, char **argv) {
  if (argc < 2) {
    usage();
    return 1;
  }
  const char *cmd = argv[1];

  if (strcmp(cmd, "train") == 0) {
    if (argc < 4) { usage(); return 1; }
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    uint32_t vocab_size = 2048;
    int num_special = 1;
    uint64_t min_freq = 2;
    char *eot_delim = NULL;

    for (int i = 4; i < argc; i++) {
      if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) vocab_size = (uint32_t)atoi(argv[++i]);
      else if (strcmp(argv[i], "--no-eot") == 0) num_special = 0;
      else if (strcmp(argv[i], "--chat-tokens") == 0) num_special = 4;
      else if (strcmp(argv[i], "--min-freq") == 0 && i + 1 < argc) min_freq = (uint64_t)strtoull(argv[++i], NULL, 10);
      else if (strcmp(argv[i], "--eot-delim") == 0 && i + 1 < argc) {
        free(eot_delim);
        eot_delim = unescape_str(argv[++i]);
      }
    }

    size_t len = 0;
    int fd = -1;
    uint8_t *data = mmap_file(in_path, &len, &fd);
    if (!data) { free(eot_delim); return 1; }

    double t0 = now_s();
    BPETokenizer tok;
    if (bpe_train(&tok, data, len, vocab_size, num_special, eot_delim, min_freq, 1) != 0) {
      munmap(data, len);
      close(fd);
      free(eot_delim);
      return 1;
    }
    if (bpe_save(&tok, out_path) != 0) {
      bpe_free(&tok);
      munmap(data, len);
      close(fd);
      free(eot_delim);
      return 1;
    }
    printf("[bpe] trained vocab=%u (merges=%u, eot=%d, sys=%d, user=%d, asst=%d) in %.2fs -> %s\n",
           tok.vocab_size, tok.num_merges, tok.eot_id, tok.sys_id, tok.user_id, tok.asst_id, now_s() - t0, out_path);
    bpe_free(&tok);
    munmap(data, len);
    close(fd);
    free(eot_delim);
    return 0;
  }

  if (strcmp(cmd, "encode") == 0) {
    if (argc < 5) { usage(); return 1; }
    const char *tok_path = argv[2];
    const char *in_path = argv[3];
    const char *out_path = argv[4];
    char *eot_delim = NULL;
    for (int i = 5; i < argc; i++) {
      if (strcmp(argv[i], "--eot-delim") == 0 && i + 1 < argc) {
        free(eot_delim);
        eot_delim = unescape_str(argv[++i]);
      }
    }

    BPETokenizer tok;
    if (bpe_load(&tok, tok_path) != 0) { free(eot_delim); return 1; }
    size_t len = 0;
    int fd = -1;
    uint8_t *data = mmap_file(in_path, &len, &fd);
    if (!data) { bpe_free(&tok); free(eot_delim); return 1; }

    double t0 = now_s();
    size_t n_tokens = 0;
    uint32_t *ids = bpe_encode(&tok, data, len, eot_delim, &n_tokens);
    FILE *f = fopen(out_path, "wb");
    if (!f || fwrite(ids, sizeof(uint32_t), n_tokens, f) != n_tokens) {
      if (f) fclose(f);
      fprintf(stderr, "[bpe] failed writing %s\n", out_path);
      free(ids);
      bpe_free(&tok);
      munmap(data, len);
      close(fd);
      free(eot_delim);
      return 1;
    }
    fclose(f);
    double dt = now_s() - t0;
    printf("[bpe] encoded %zu bytes -> %zu tokens (%.2fx compression) in %.2fs -> %s\n",
           len, n_tokens, (double)len / (double)(n_tokens > 0 ? n_tokens : 1), dt, out_path);
    free(ids);
    bpe_free(&tok);
    munmap(data, len);
    close(fd);
    free(eot_delim);
    return 0;
  }

  if (strcmp(cmd, "decode") == 0) {
    if (argc < 4) { usage(); return 1; }
    const char *tok_path = argv[2];
    const char *in_path = argv[3];
    size_t max_tokens = 0;
    char *eot_delim = NULL;
    for (int i = 4; i < argc; i++) {
      if (strcmp(argv[i], "--eot-delim") == 0 && i + 1 < argc) {
        free(eot_delim);
        eot_delim = unescape_str(argv[++i]);
      } else if (argv[i][0] != '-') {
        max_tokens = (size_t)strtoull(argv[i], NULL, 10);
      }
    }

    BPETokenizer tok;
    if (bpe_load(&tok, tok_path) != 0) { free(eot_delim); return 1; }
    size_t byte_len = 0;
    int fd = -1;
    uint8_t *raw = mmap_file(in_path, &byte_len, &fd);
    if (!raw) { bpe_free(&tok); free(eot_delim); return 1; }
    size_t n_ids = byte_len / sizeof(uint32_t);
    if (max_tokens > 0 && max_tokens < n_ids) n_ids = max_tokens;

    size_t out_len = 0;
    uint8_t *text = bpe_decode(&tok, (const uint32_t *)raw, n_ids, eot_delim, &out_len);
    fwrite(text, 1, out_len, stdout);
    free(text);
    bpe_free(&tok);
    munmap(raw, byte_len);
    close(fd);
    free(eot_delim);
    return 0;
  }

  if (strcmp(cmd, "sft") == 0) {
    if (argc < 5) { usage(); return 1; }
    const char *tok_path = argv[2];
    const char *in_path = argv[3];
    const char *out_path = argv[4];
    int ctx = 256;
    for (int i = 5; i < argc; i++) {
      if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx = atoi(argv[++i]);
    }
    if (ctx < 8) { fprintf(stderr, "[bpe] invalid --ctx %d\n", ctx); return 1; }

    BPETokenizer tok;
    if (bpe_load(&tok, tok_path) != 0) return 1;
    uint32_t pad_id = (tok.eot_id >= 0) ? (uint32_t)tok.eot_id : 0u;

    FILE *fin = fopen(in_path, "r");
    if (!fin) { fprintf(stderr, "[bpe] cannot open %s\n", in_path); bpe_free(&tok); return 1; }
    FILE *fout = fopen(out_path, "wb");
    if (!fout) { fprintf(stderr, "[bpe] cannot open %s for writing\n", out_path); fclose(fin); bpe_free(&tok); return 1; }

    double t0 = now_s();
    uint32_t hdr[4] = { 0x31544653u /* "SFT1" */, 1u, (uint32_t)ctx, 0u };
    fwrite(hdr, sizeof(uint32_t), 4, fout);

    size_t line_cap = 16384;
    char *line = (char *)malloc(line_cap);
    uint32_t *inp = (uint32_t *)malloc((size_t)ctx * sizeof(uint32_t));
    uint32_t *tgt = (uint32_t *)malloc((size_t)ctx * sizeof(uint32_t));

    uint32_t kept = 0, skipped_long = 0, total_lines = 0;
    uint64_t total_prompt_toks = 0, total_resp_toks = 0;

    while (fgets(line, (int)line_cap, fin)) {
      size_t llen = strlen(line);
      while (llen > 0 && (line[llen - 1] == '\n' || line[llen - 1] == '\r')) line[--llen] = '\0';
      char *tab = strchr(line, '\t');
      if (!tab) continue;
      *tab = '\0';
      total_lines++;

      char *prompt_str = unescape_str(line);
      char *resp_str = unescape_str(tab + 1);
      size_t p_len = 0, r_len = 0;
      uint32_t *p_ids = bpe_encode(&tok, (const uint8_t *)prompt_str, strlen(prompt_str), NULL, &p_len);
      uint32_t *r_ids = bpe_encode(&tok, (const uint8_t *)resp_str, strlen(resp_str), NULL, &r_len);
      free(prompt_str);
      free(resp_str);

      /* Append EOT to response so model learns exact stop boundary */
      size_t r_with_eot = r_len + (tok.eot_id >= 0 ? 1 : 0);
      size_t total = p_len + r_with_eot;
      if (p_len < 2 || r_len < 8 || total > (size_t)ctx + 1) {
        skipped_long++;
        free(p_ids);
        free(r_ids);
        continue;
      }

      /* Build aligned (inp[ctx], tgt[ctx]) with 0xFFFFFFFFu mask on prompt & padding */
      for (int i = 0; i < ctx; i++) {
        inp[i] = pad_id;
        tgt[i] = 0xFFFFFFFFu;
      }
      /* inp[0 .. total-2] = seq[0 .. total-2] */
      for (size_t i = 0; i + 1 < total; i++) {
        uint32_t tok_i = (i < p_len) ? p_ids[i] : r_ids[i - p_len];
        inp[i] = tok_i;
      }
      /* tgt[p_len-1 .. total-2] = r_ids[0 .. r_len-1] + [eot] */
      for (size_t j = 0; j < r_with_eot; j++) {
        uint32_t t_id = (j < r_len) ? r_ids[j] : (uint32_t)tok.eot_id;
        tgt[p_len - 1 + j] = t_id;
      }

      fwrite(inp, sizeof(uint32_t), (size_t)ctx, fout);
      fwrite(tgt, sizeof(uint32_t), (size_t)ctx, fout);
      kept++;
      total_prompt_toks += p_len;
      total_resp_toks += r_with_eot;
      free(p_ids);
      free(r_ids);
    }

    /* Patch header with final example count */
    hdr[3] = kept;
    fseek(fout, 0, SEEK_SET);
    fwrite(hdr, sizeof(uint32_t), 4, fout);
    fclose(fout);
    fclose(fin);
    free(line);
    free(inp);
    free(tgt);
    bpe_free(&tok);

    printf("[bpe] sft packed %u/%u examples (skipped=%u, ctx=%d, avg_prompt=%.1f, avg_resp=%.1f) in %.2fs -> %s\n",
           kept, total_lines, skipped_long, ctx,
           kept ? (double)total_prompt_toks / kept : 0.0,
           kept ? (double)total_resp_toks / kept : 0.0,
           now_s() - t0, out_path);
    return 0;
  }

  if (strcmp(cmd, "info") == 0) {
    if (argc < 3) { usage(); return 1; }
    BPETokenizer tok;
    if (bpe_load(&tok, argv[2]) != 0) return 1;
    printf("vocab_size=%u merges=%u eot_id=%d\n", tok.vocab_size, tok.num_merges, tok.eot_id);
    printf("first 20 merges:\n");
    for (uint32_t i = 0; i < 20 && i < tok.num_merges; i++) {
      uint32_t id = tok.merges[i].id;
      size_t blen = 0;
      const uint8_t *b = bpe_token_bytes(&tok, id, &blen);
      printf("  [%4u] ", id);
      print_escaped(b, blen);
      putchar('\n');
    }
    if (tok.num_merges > 20) {
      printf("last 20 merges:\n");
      uint32_t start = tok.num_merges > 20 ? tok.num_merges - 20 : 0;
      for (uint32_t i = start; i < tok.num_merges; i++) {
        uint32_t id = tok.merges[i].id;
        size_t blen = 0;
        const uint8_t *b = bpe_token_bytes(&tok, id, &blen);
        printf("  [%4u] ", id);
        print_escaped(b, blen);
        putchar('\n');
      }
    }
    bpe_free(&tok);
    return 0;
  }

  usage();
  return 1;
}
