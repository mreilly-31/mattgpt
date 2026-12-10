#!/usr/bin/env python3
"""
MattGPT Glass-Box Studio — Zero-Dependency Local Server (Python 3 stdlib + ctypes)

Wraps c/libglassbox.{dylib,so} to stream real-time mechanistic interpretability
telemetry (Logit Lens, Attention Flow, Token Entropy, Top-K Branching, KV Forking,
and Live Contrastive Activation Steering) over Server-Sent Events (SSE).

Usage:
  python3 glassbox/server.py [--port 8765] [--ckpt path/to/model.ckpt] [--tok path/to/tok.bpe]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import struct
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
GLASSBOX_DIR = Path(__file__).resolve().parent

CKPT_MAGIC = 0x5450474D  # "MGPT"
BPE_MAGIC = 0x31455042   # "BPE1"
GB_LENS_TOPK = 3
GB_FINAL_TOPK = 12
GB_MAX_STEERS = 8
GB_WEB_NODES = 12

ARCH_NAMES = {0: "GPT-2", 1: "Llama", 2: "Llama + QK-Norm"}


def _read_bpe_vocab(path: Path) -> Optional[int]:
    try:
        with open(path, "rb") as f:
            hdr = f.read(16)
            if len(hdr) < 16:
                return None
            magic, ver, vocab, _nmerges = struct.unpack("<IIII", hdr)
            if magic != BPE_MAGIC or ver not in (1, 2):
                return None
            return vocab
    except OSError:
        return None


def _read_ckpt_meta(path: Path) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64:
                return None
            magic, ver = struct.unpack("<II", hdr[:8])
            if magic != CKPT_MAGIC or ver not in (1, 2):
                return None
            if ver == 2:
                (
                    _m, _v, V, T, C, H, L, _drop, tie, arch,
                    gstep, _ostep, toks, best_val, _has_opt,
                ) = struct.unpack("<II5if2i2iQfI", hdr)
            else:
                (
                    _m, _v, V, T, C, H, L, _drop, tie,
                    gstep, _ostep, toks, best_val, _has_opt,
                ) = struct.unpack("<II5ifi2iQfI", hdr[:60])
                arch = 0
            return {
                "path": str(path),
                "name": path.name,
                "vocab_size": V,
                "context_length": T,
                "embed_dim": C,
                "num_heads": H,
                "num_layers": L,
                "tie_weights": tie,
                "arch": arch,
                "arch_name": ARCH_NAMES.get(arch, f"arch={arch}"),
                "global_step": gstep,
                "tokens_seen": toks,
                "best_val_loss": None if (math.isinf(best_val) or math.isnan(best_val)) else round(best_val, 4),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 1),
            }
    except OSError:
        return None


def discover_models(extra_ckpt: Optional[str] = None, extra_tok: Optional[str] = None) -> List[dict]:
    bpe_by_vocab: Dict[int, Path] = {}
    search_dirs = [REPO_ROOT, REPO_ROOT / "checkpoints"]
    if extra_tok:
        p = Path(extra_tok).resolve()
        v = _read_bpe_vocab(p)
        if v is not None:
            bpe_by_vocab[v] = p
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.bpe")):
            v = _read_bpe_vocab(p)
            if v is not None and v not in bpe_by_vocab:
                bpe_by_vocab[v] = p

    ckpts: List[Path] = []
    if extra_ckpt:
        ckpts.append(Path(extra_ckpt).resolve())
    ckpt_dir = REPO_ROOT / "checkpoints"
    if ckpt_dir.exists():
        for p in sorted(ckpt_dir.glob("*.ckpt")):
            if p.resolve() not in [c.resolve() for c in ckpts]:
                ckpts.append(p)
        for p in sorted(ckpt_dir.glob("*.ckpt.best")):
            # Only include .best if base doesn't exist
            base = Path(str(p)[:-5])
            if not base.exists() and p.resolve() not in [c.resolve() for c in ckpts]:
                ckpts.append(p)

    models: List[dict] = []
    for cp in ckpts:
        meta = _read_ckpt_meta(cp)
        if not meta:
            continue
        V = meta["vocab_size"]
        if V == 256:
            meta["tok_path"] = ""
            meta["tok_name"] = "byte-level (256)"
        elif V in bpe_by_vocab:
            meta["tok_path"] = str(bpe_by_vocab[V])
            meta["tok_name"] = bpe_by_vocab[V].name
        else:
            continue
        models.append(meta)

    # Sort biggest & newest (chat/sft) models first!
    def sort_key(m: dict):
        name = m["name"].lower()
        is_chat = 2 if ("chat" in name) else (1 if "sft" in name else 0)
        return (m["embed_dim"] * m["num_layers"], is_chat, m["vocab_size"])

    models.sort(key=sort_key, reverse=True)
    return models


class GlassBoxEngine:
    """Thread-safe ctypes wrapper around c/libglassbox.{dylib,so}."""

    def __init__(self, lib_path: Optional[str] = None):
        if lib_path is None:
            ext = "dylib" if platform.system() == "Darwin" else "so"
            p = REPO_ROOT / "c" / f"libglassbox.{ext}"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}. Compile with: make -C c libglassbox")
            lib_path = str(p)

        lib = ctypes.CDLL(lib_path)
        self._lib = lib

        lib.gb_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.gb_create.restype = ctypes.c_void_p
        lib.gb_clone_session.argtypes = [ctypes.c_void_p]
        lib.gb_clone_session.restype = ctypes.c_void_p
        lib.gb_free.argtypes = [ctypes.c_void_p]
        lib.gb_free.restype = None
        lib.gb_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
        lib.gb_get_info.restype = None
        lib.gb_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.gb_seed.restype = None
        lib.gb_reset.argtypes = [ctypes.c_void_p]
        lib.gb_reset.restype = None
        lib.gb_kv_len.argtypes = [ctypes.c_void_p]
        lib.gb_kv_len.restype = ctypes.c_int32
        lib.gb_rewind.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.gb_rewind.restype = ctypes.c_int32
        lib.gb_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
        ]
        lib.gb_encode.restype = ctypes.c_void_p
        lib.gb_encode_chat_turn.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_size_t)
        ]
        lib.gb_encode_chat_turn.restype = ctypes.c_void_p
        lib.gb_token_bytes.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
        lib.gb_token_bytes.restype = ctypes.c_void_p
        lib.gb_free_buf.argtypes = [ctypes.c_void_p]
        lib.gb_free_buf.restype = None
        lib.gb_feed_token.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32]
        lib.gb_feed_token.restype = ctypes.c_int32
        lib.gb_sample_next.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_float
        ]
        lib.gb_sample_next.restype = ctypes.c_uint32
        lib.gb_get_final_topk.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gb_get_final_topk.restype = None
        lib.gb_get_logit_lens.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gb_get_logit_lens.restype = None
        lib.gb_get_attention.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gb_get_attention.restype = ctypes.c_int32
        lib.gb_get_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.gb_get_logits.restype = None
        lib.gb_extract_steering.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gb_extract_steering.restype = ctypes.c_int32
        lib.gb_set_steering.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_int32
        ]
        lib.gb_set_steering.restype = None
        lib.gb_clear_steering.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.gb_clear_steering.restype = None
        lib.gb_get_web_weights.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.gb_get_web_weights.restype = ctypes.c_int32
        lib.gb_get_web_acts.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
        ]
        lib.gb_get_web_acts.restype = ctypes.c_int32

        self._handle: Optional[int] = None
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self.info: Dict[str, Any] = {}
        self.ckpt_path: str = ""
        self.tok_path: str = ""
        self._tok_cache: Dict[int, str] = {}
        self.steers: List[Dict[str, Any]] = []
        # Per-position full head attention cache: pos -> (seq_len, flat_heads_list)
        self._attn_cache: Dict[int, Tuple[int, List[float]]] = {}
        self._token_texts: List[str] = []

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.gb_free(self._handle)
                self._handle = None

    def load(self, ckpt_path: str, tok_path: str = "") -> dict:
        with self._lock:
            self._stop_event.set()
            if self._handle:
                self._lib.gb_free(self._handle)
                self._handle = None
            h = self._lib.gb_create(
                os.fsencode(ckpt_path),
                os.fsencode(tok_path) if tok_path else b"",
            )
            if not h:
                raise RuntimeError(f"Failed to load checkpoint={ckpt_path} tok={tok_path}")
            self._handle = h
            self.ckpt_path = ckpt_path
            self.tok_path = tok_path
            self._tok_cache.clear()
            self._attn_cache.clear()
            self._token_texts.clear()

            arr = (ctypes.c_int32 * 12)()
            self._lib.gb_get_info(h, arr)
            self.info = {
                "ckpt_name": Path(ckpt_path).name,
                "ckpt_path": ckpt_path,
                "tok_name": Path(tok_path).name if tok_path else "byte-level (256)",
                "tok_path": tok_path,
                "vocab_size": int(arr[0]),
                "context_length": int(arr[1]),
                "embed_dim": int(arr[2]),
                "num_heads": int(arr[3]),
                "num_layers": int(arr[4]),
                "arch": int(arr[5]),
                "arch_name": ARCH_NAMES.get(int(arr[5]), f"arch={arr[5]}"),
                "tie_weights": int(arr[6]),
                "num_params": int(arr[7]),
                "eot_id": int(arr[8]),
                "sys_id": int(arr[9]),
                "user_id": int(arr[10]),
                "asst_id": int(arr[11]),
                "has_chat_tokens": int(arr[10]) >= 0 and int(arr[11]) >= 0,
            }
            L = self.info["num_layers"]
            w_buf = (ctypes.c_float * (L * GB_WEB_NODES * GB_WEB_NODES))()
            self._lib.gb_get_web_weights(h, w_buf)
            web_w = []
            for l in range(L):
                mat = []
                for u in range(GB_WEB_NODES):
                    base = (l * GB_WEB_NODES + u) * GB_WEB_NODES
                    mat.append([round(float(w_buf[base + v]), 3) for v in range(GB_WEB_NODES)])
                web_w.append(mat)
            self.info["web_nodes"] = GB_WEB_NODES
            self.info["web_weights"] = web_w
            self.steers = []
            self._init_preset_steers()
            return self.info

    def _init_preset_steers(self) -> None:
        L = self.info["num_layers"]
        l0 = max(1, L // 3)
        l1 = max(l0, L - 2)
        V = self.info["vocab_size"]
        if V >= 16000:
            presets = [
                (
                    "✂️ Brief|📖 Detailed",
                    ["Give a short, brief, concise answer.", "Summarize in one crisp sentence."],
                    ["Write a long, thorough, detailed, step-by-step explanation.", "Elaborate extensively with lots of detail."],
                ),
                (
                    "🧒 Simple|🎓 Nerdy",
                    ["Explain this simply like I am five using everyday words.", "Use plain, simple language anyone can follow."],
                    ["Explain using rigorous technical terminology and formal theory.", "Give an advanced engineering and mathematical breakdown."],
                ),
                (
                    "😄 Playful|👔 Formal",
                    ["Answer in a warm, fun, witty, playful tone!", "Be cheerful, lighthearted, and expressive!"],
                    ["Provide a strictly formal, neutral, objective response.", "Maintain an academic, detached, businesslike tone."],
                ),
            ]
        elif V >= 1000:
            presets = [
                (
                    "☀️ Cheerful|👻 Spooky",
                    ["Once upon a time, on a bright sunny morning, the happy children laughed and played together.", "She smiled with joy in the warm garden full of flowers."],
                    ["Once upon a time, on a dark stormy night, a scary shadow crept through the spooky forest.", "He trembled with fear in the cold haunted cave."],
                ),
                (
                    "✨ Magical|🏠 Everyday",
                    ["A glowing magic wizard waved a sparkling wand and summoned a friendly flying dragon.", "The enchanted fairy cast a shimmering rainbow spell."],
                    ["Mom cooked eggs in the kitchen before walking to the grocery store.", "Tim brushed his teeth, put on his shoes, and rode the bus to school."],
                ),
                (
                    "⚡ Exciting|🌙 Peaceful",
                    ["He sprinted fast, leaped over the rushing river, and raced to rescue his friend!", "Suddenly a loud crash shook the hill and they dashed forward!"],
                    ["She sat softly by the quiet window, took a slow breath, and drifted into a peaceful nap.", "The gentle breeze whispered slowly as everything rested."],
                ),
            ]
        else:
            presets = [
                (
                    "☀️ Joyful|🎭 Tragic",
                    ["O happy day! Sweet love and gentle laughter fill my heart with joy!"],
                    ["Alas, dark death and bitter sorrow haunt this cursed tragic night!"],
                ),
            ]

        for idx, (name, pos_p, neg_p) in enumerate(presets):
            if idx >= GB_MAX_STEERS:
                break
            self.extract_steering(idx, name, pos_p, neg_p, l0, l1)

    def token_text(self, tid: int) -> str:
        cached = self._tok_cache.get(tid)
        if cached is not None:
            return cached
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.gb_token_bytes(self._handle, ctypes.c_uint32(tid), ctypes.byref(out_len))
        if not ptr or out_len.value == 0:
            s = f"<{tid}>"
        else:
            raw = ctypes.string_at(ptr, out_len.value)
            s = raw.decode("utf-8", errors="replace")
        self._tok_cache[tid] = s
        return s

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.gb_encode(self._handle, raw, len(raw), ctypes.byref(out_len))
        n = int(out_len.value)
        if not ptr or n == 0:
            if ptr:
                self._lib.gb_free_buf(ptr)
            return []
        ids = list((ctypes.c_uint32 * n).from_address(ptr))
        self._lib.gb_free_buf(ptr)
        return ids

    def encode_chat_turn(self, sys_prompt: str, user_msg: str, is_first_turn: bool) -> List[int]:
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.gb_encode_chat_turn(
            self._handle,
            sys_prompt.encode("utf-8", errors="ignore"),
            user_msg.encode("utf-8", errors="ignore"),
            1 if is_first_turn else 0,
            ctypes.byref(out_len),
        )
        n = int(out_len.value)
        if not ptr or n == 0:
            if ptr:
                self._lib.gb_free_buf(ptr)
            return []
        ids = list((ctypes.c_uint32 * n).from_address(ptr))
        self._lib.gb_free_buf(ptr)
        return ids

    def extract_steering(
        self,
        slot: int,
        name: str,
        pos_prompts: List[str],
        neg_prompts: List[str],
        layer_start: int,
        layer_end: int,
    ) -> dict:
        with self._lock:
            pos_seqs = [self.encode(p) for p in pos_prompts if p.strip()]
            neg_seqs = [self.encode(p) for p in neg_prompts if p.strip()]
            pos_seqs = [s for s in pos_seqs if len(s) > 0]
            neg_seqs = [s for s in neg_seqs if len(s) > 0]
            if not pos_seqs or not neg_seqs:
                raise ValueError("Positive and negative prompts must be non-empty.")

            pos_flat = [t for s in pos_seqs for t in s]
            pos_lens = [len(s) for s in pos_seqs]
            neg_flat = [t for s in neg_seqs for t in s]
            neg_lens = [len(s) for s in neg_seqs]

            L = self.info["num_layers"]
            sep_arr = (ctypes.c_float * L)()
            rc = self._lib.gb_extract_steering(
                self._handle,
                slot,
                (ctypes.c_uint32 * len(pos_flat))(*pos_flat),
                (ctypes.c_int32 * len(pos_lens))(*pos_lens),
                len(pos_lens),
                (ctypes.c_uint32 * len(neg_flat))(*neg_flat),
                (ctypes.c_int32 * len(neg_lens))(*neg_lens),
                len(neg_lens),
                layer_start,
                layer_end,
                sep_arr,
            )
            if rc != 0:
                raise RuntimeError("gb_extract_steering failed")

            entry = {
                "slot": slot,
                "name": name,
                "pos_prompts": pos_prompts,
                "neg_prompts": neg_prompts,
                "alpha": 0.0,
                "layer_start": max(0, layer_start),
                "layer_end": min(L - 1, layer_end),
                "sep_per_layer": [round(float(sep_arr[l]), 4) for l in range(L)],
            }
            self.steers = [s for s in self.steers if s["slot"] != slot]
            self.steers.append(entry)
            self.steers.sort(key=lambda x: x["slot"])
            return entry

    def set_steering(self, slot: int, alpha: float, layer_start: int = -1, layer_end: int = -1) -> dict:
        # Note: deliberately lock-light on C float write so slider drags apply mid-stream instantly!
        self._lib.gb_set_steering(self._handle, slot, ctypes.c_float(alpha), layer_start, layer_end)
        for s in self.steers:
            if s["slot"] == slot:
                s["alpha"] = round(float(alpha), 3)
                if layer_start >= 0:
                    s["layer_start"] = layer_start
                if layer_end >= 0:
                    s["layer_end"] = layer_end
                return s
        return {"slot": slot, "alpha": alpha}

    def clear_steering(self, slot: int) -> None:
        self._lib.gb_clear_steering(self._handle, slot)
        self.steers = [s for s in self.steers if s["slot"] != slot]

    def reset(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._lib.gb_reset(self._handle)
            self._attn_cache.clear()
            self._token_texts.clear()

    def stop(self) -> None:
        self._stop_event.set()

    def _capture_step_telemetry(self, pos: int) -> dict:
        L = self.info["num_layers"]
        H = self.info["num_heads"]

        # Final top-12 + entropy
        f_ids = (ctypes.c_int32 * GB_FINAL_TOPK)()
        f_probs = (ctypes.c_float * GB_FINAL_TOPK)()
        f_logits = (ctypes.c_float * GB_FINAL_TOPK)()
        f_ent = ctypes.c_float(0.0)
        self._lib.gb_get_final_topk(self._handle, f_ids, f_probs, f_logits, ctypes.byref(f_ent))

        topk = [
            {
                "id": int(f_ids[k]),
                "text": self.token_text(int(f_ids[k])),
                "prob": round(float(f_probs[k]), 5),
                "logit": round(float(f_logits[k]), 3),
            }
            for k in range(min(10, GB_FINAL_TOPK))
        ]

        # Logit Lens across all L layers
        l_ids = (ctypes.c_int32 * (L * GB_LENS_TOPK))()
        l_probs = (ctypes.c_float * (L * GB_LENS_TOPK))()
        l_ent = (ctypes.c_float * L)()
        l_rms = (ctypes.c_float * L)()
        self._lib.gb_get_logit_lens(self._handle, l_ids, l_probs, l_ent, l_rms)

        lens = []
        for l in range(L):
            b = l * GB_LENS_TOPK
            lens.append({
                "l": l,
                "top1_id": int(l_ids[b]),
                "top1_text": self.token_text(int(l_ids[b])),
                "top1_prob": round(float(l_probs[b]), 4),
                "top2_text": self.token_text(int(l_ids[b + 1])),
                "top2_prob": round(float(l_probs[b + 1]), 4),
                "entropy": round(float(l_ent[l]), 3),
                "rms": round(float(l_rms[l]), 3),
            })

        # Attention weights
        seq_len = pos + 1
        avg_buf = (ctypes.c_float * (L * seq_len))()
        all_buf = (ctypes.c_float * (L * H * seq_len))()
        got = self._lib.gb_get_attention(self._handle, avg_buf, all_buf)
        attn_avg = []
        head_peaks = []
        if got == seq_len:
            for l in range(L):
                base = l * seq_len
                attn_avg.append([round(float(avg_buf[base + t]), 4) for t in range(seq_len)])
                layer_peaks = []
                for h in range(H):
                    hb = (l * H + h) * seq_len
                    best_t = 0
                    best_w = -1.0
                    for t in range(seq_len):
                        w = all_buf[hb + t]
                        if w > best_w:
                            best_w = w
                            best_t = t
                    layer_peaks.append([best_t, round(float(best_w), 3)])
                head_peaks.append(layer_peaks)
            # Cache full per-head floats for on-demand head inspection (cap at 512 entries)
            if len(self._attn_cache) > 512:
                oldest = min(self._attn_cache.keys())
                del self._attn_cache[oldest]
            self._attn_cache[pos] = (seq_len, [float(all_buf[i]) for i in range(L * H * seq_len)])

        in_buf = (ctypes.c_float * GB_WEB_NODES)()
        lay_buf = (ctypes.c_float * (L * GB_WEB_NODES))()
        self._lib.gb_get_web_acts(self._handle, in_buf, lay_buf)
        web_in = [round(float(in_buf[u]), 3) for u in range(GB_WEB_NODES)]
        web_acts = [
            [round(float(lay_buf[l * GB_WEB_NODES + u]), 3) for u in range(GB_WEB_NODES)]
            for l in range(L)
        ]

        return {
            "entropy": round(float(f_ent.value), 3),
            "top1_prob": round(float(f_probs[0]), 5),
            "topk": topk,
            "logit_lens": lens,
            "attn_avg": attn_avg,
            "head_peaks": head_peaks,
            "web_in": web_in,
            "web_acts": web_acts,
        }

    def get_head_attention(self, pos: int, layer: int, head: int) -> Optional[List[float]]:
        item = self._attn_cache.get(pos)
        if not item:
            return None
        seq_len, flat = item
        L = self.info["num_layers"]
        H = self.info["num_heads"]
        if not (0 <= layer < L and 0 <= head < H):
            return None
        off = (layer * H + head) * seq_len
        return [round(flat[off + t], 4) for t in range(seq_len)]

    def stream_generate(
        self,
        prompt: str,
        mode: str = "chat",
        sys_prompt: str = "You are MattGPT, a helpful, clear, and concise AI assistant.",
        max_tokens: int = 128,
        temp: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        rep_penalty: float = 1.05,
        seed: int = 42,
        continue_turn: bool = False,
        delay_ms: int = 0,
    ):
        """Generator yielding (event_name, dict_payload) tuples."""
        with self._lock:
            self._stop_event.clear()
            if not continue_turn:
                self._lib.gb_reset(self._handle)
                self._attn_cache.clear()
                self._token_texts.clear()
                self._lib.gb_seed(self._handle, ctypes.c_uint64(seed))

            is_first = (self._lib.gb_kv_len(self._handle) == 0)
            if mode == "chat":
                p_ids = self.encode_chat_turn(sys_prompt, prompt, is_first_turn=is_first)
            else:
                p_ids = self.encode(prompt)
                if not p_ids:
                    p_ids = [self.info["eot_id"] if self.info["eot_id"] >= 0 else 10]

            prompt_tokens_out = []
            # Prefill prompt tokens (capture telemetry on the final prompt token!)
            for i, tid in enumerate(p_ids):
                is_last = (i == len(p_ids) - 1)
                pos = int(self._lib.gb_kv_len(self._handle))
                t0 = time.perf_counter()
                self._lib.gb_feed_token(self._handle, tid, 1 if is_last else 0)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                txt = self.token_text(tid)
                self._token_texts.append(txt)
                tok_ev = {"pos": pos, "id": int(tid), "text": txt, "role": "prompt", "ms": round(dt_ms, 2)}
                if is_last:
                    tok_ev["telemetry"] = self._capture_step_telemetry(pos)
                prompt_tokens_out.append(tok_ev)

            yield ("prompt", {"tokens": prompt_tokens_out, "kv_len": int(self._lib.gb_kv_len(self._handle))})

            # Autoregressive generation loop
            eot_id = self.info["eot_id"]
            for step in range(max_tokens):
                if self._stop_event.is_set():
                    break
                # Capture the distribution that produced this token (from previous forward step!)
                prev_pos = int(self._lib.gb_kv_len(self._handle)) - 1
                pred_tel = self._capture_step_telemetry(prev_pos)

                t0 = time.perf_counter()
                next_id = int(self._lib.gb_sample_next(self._handle, temp, top_k, top_p, rep_penalty))
                if eot_id >= 0 and next_id == eot_id:
                    # Feed EOT into KV cache in chat mode so multi-turn stays aligned!
                    if mode == "chat":
                        self._lib.gb_feed_token(self._handle, next_id, 0)
                        self._token_texts.append(self.token_text(next_id))
                    yield ("done", {"reason": "eot", "kv_len": int(self._lib.gb_kv_len(self._handle))})
                    return

                new_pos = int(self._lib.gb_kv_len(self._handle))
                self._lib.gb_feed_token(self._handle, next_id, 1)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                txt = self.token_text(next_id)
                self._token_texts.append(txt)

                # Attach pred_tel (what predicted next_id: logit lens, top-k, entropy)
                # AND post_attn (how next_id itself attends back to earlier tokens!)
                post_tel = self._capture_step_telemetry(new_pos)
                chosen_prob = next((c["prob"] for c in pred_tel["topk"] if c["id"] == next_id), None)

                yield ("token", {
                    "pos": new_pos,
                    "pred_from_pos": prev_pos,
                    "id": next_id,
                    "text": txt,
                    "role": "gen",
                    "ms": round(dt_ms, 2),
                    "chosen_prob": chosen_prob,
                    "entropy": pred_tel["entropy"],
                    "top1_prob": pred_tel["top1_prob"],
                    "topk": pred_tel["topk"],
                    "logit_lens": pred_tel["logit_lens"],
                    "web_in": pred_tel["web_in"],
                    "web_acts": pred_tel["web_acts"],
                    "attn_avg": post_tel["attn_avg"],
                    "head_peaks": post_tel["head_peaks"],
                    "active_steers": [
                        {"slot": s["slot"], "name": s["name"], "alpha": s["alpha"]}
                        for s in self.steers if abs(s["alpha"]) > 1e-4
                    ],
                })
                if delay_ms > 0:
                    time.sleep(delay_ms / 1000.0)

            yield ("done", {"reason": "max_tokens", "kv_len": int(self._lib.gb_kv_len(self._handle))})

    def stream_fork(
        self,
        fork_pos: int,
        forced_id: int,
        mode: str = "chat",
        max_tokens: int = 128,
        temp: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        rep_penalty: float = 1.05,
        delay_ms: int = 0,
    ):
        """
        Zero-recompute KV rewind to fork_pos, force forced_id, and stream the new timeline!
        """
        with self._lock:
            self._stop_event.clear()
            cur_len = int(self._lib.gb_kv_len(self._handle))
            if fork_pos < 1 or fork_pos > cur_len:
                yield ("error", {"message": f"Invalid fork_pos={fork_pos} for kv_len={cur_len}"})
                return

            # Rewind KV cache to fork_pos (keeps tokens 0..fork_pos-1 intact!)
            self._lib.gb_rewind(self._handle, fork_pos)
            self._token_texts = self._token_texts[:fork_pos]
            for k in list(self._attn_cache.keys()):
                if k >= fork_pos:
                    del self._attn_cache[k]

            # Re-run the token at fork_pos-1 (only 1 token!) to restore exact logits & pred telemetry
            # Wait: rewind to fork_pos-1 and re-feed history[fork_pos-1] with telemetry!
            # Even simpler: we stored token_texts, or we can read history via rewind(fork_pos-1).
            # Wait: let's keep a Python copy of token_ids too! Let's check:
            # We only need to feed forced_id right at fork_pos!
            t0 = time.perf_counter()
            self._lib.gb_feed_token(self._handle, forced_id, 1)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            txt = self.token_text(forced_id)
            self._token_texts.append(txt)
            post_tel = self._capture_step_telemetry(fork_pos)

            yield ("fork_start", {"fork_pos": fork_pos, "forced_id": forced_id, "text": txt})
            yield ("token", {
                "pos": fork_pos,
                "pred_from_pos": fork_pos - 1,
                "id": int(forced_id),
                "text": txt,
                "role": "gen",
                "forced": True,
                "ms": round(dt_ms, 2),
                "chosen_prob": None,
                "entropy": post_tel["entropy"],
                "top1_prob": post_tel["top1_prob"],
                "topk": post_tel["topk"],
                "logit_lens": post_tel["logit_lens"],
                "web_in": post_tel["web_in"],
                "web_acts": post_tel["web_acts"],
                "attn_avg": post_tel["attn_avg"],
                "head_peaks": post_tel["head_peaks"],
                "active_steers": [
                    {"slot": s["slot"], "name": s["name"], "alpha": s["alpha"]}
                    for s in self.steers if abs(s["alpha"]) > 1e-4
                ],
            })

            eot_id = self.info["eot_id"]
            for _ in range(max_tokens - 1):
                if self._stop_event.is_set():
                    break
                prev_pos = int(self._lib.gb_kv_len(self._handle)) - 1
                pred_tel = self._capture_step_telemetry(prev_pos)

                t0 = time.perf_counter()
                next_id = int(self._lib.gb_sample_next(self._handle, temp, top_k, top_p, rep_penalty))
                if eot_id >= 0 and next_id == eot_id:
                    if mode == "chat":
                        self._lib.gb_feed_token(self._handle, next_id, 0)
                        self._token_texts.append(self.token_text(next_id))
                    yield ("done", {"reason": "eot", "kv_len": int(self._lib.gb_kv_len(self._handle))})
                    return

                new_pos = int(self._lib.gb_kv_len(self._handle))
                self._lib.gb_feed_token(self._handle, next_id, 1)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                txt = self.token_text(next_id)
                self._token_texts.append(txt)
                post_tel = self._capture_step_telemetry(new_pos)
                chosen_prob = next((c["prob"] for c in pred_tel["topk"] if c["id"] == next_id), None)

                yield ("token", {
                    "pos": new_pos,
                    "pred_from_pos": prev_pos,
                    "id": next_id,
                    "text": txt,
                    "role": "gen",
                    "ms": round(dt_ms, 2),
                    "chosen_prob": chosen_prob,
                    "entropy": pred_tel["entropy"],
                    "top1_prob": pred_tel["top1_prob"],
                    "topk": pred_tel["topk"],
                    "logit_lens": pred_tel["logit_lens"],
                    "web_in": pred_tel["web_in"],
                    "web_acts": pred_tel["web_acts"],
                    "attn_avg": post_tel["attn_avg"],
                    "head_peaks": post_tel["head_peaks"],
                    "active_steers": [
                        {"slot": s["slot"], "name": s["name"], "alpha": s["alpha"]}
                        for s in self.steers if abs(s["alpha"]) > 1e-4
                    ],
                })
                if delay_ms > 0:
                    time.sleep(delay_ms / 1000.0)

            yield ("done", {"reason": "max_tokens", "kv_len": int(self._lib.gb_kv_len(self._handle))})


    def clone_session(self) -> "GlassBoxEngine":
        """Create a lightweight per-user session sharing this engine's read-only model weights."""
        with self._lock:
            child = GlassBoxEngine.__new__(GlassBoxEngine)
            child._lib = self._lib
            child._handle = self._lib.gb_clone_session(self._handle)
            if not child._handle:
                raise RuntimeError("gb_clone_session failed")
            child._lock = threading.RLock()
            child._stop_event = threading.Event()
            child.info = self.info
            child.ckpt_path = self.ckpt_path
            child.tok_path = self.tok_path
            child._tok_cache = dict(self._tok_cache)
            child.steers = [dict(s, alpha=0.0) for s in self.steers]
            child._attn_cache = {}
            child._token_texts = []
            return child


class SessionManager:
    """Manages isolated per-visitor sessions sharing a single loaded model in RAM."""

    def __init__(self, root: GlassBoxEngine, max_sessions: int = 12, lock_model: bool = False):
        self.root = root
        self.max_sessions = max(1, max_sessions)
        self.lock_model = lock_model
        self._lock = threading.RLock()
        self._sessions: Dict[str, Tuple[GlassBoxEngine, float]] = {}

    def get(self, sid: str) -> GlassBoxEngine:
        key = (sid or "default").strip()[:64] or "default"
        now = time.time()
        with self._lock:
            if key in self._sessions:
                eng, _ = self._sessions[key]
                self._sessions[key] = (eng, now)
                return eng
            # Evict oldest idle session if at capacity
            while len(self._sessions) >= self.max_sessions:
                oldest_k = min(self._sessions, key=lambda k: self._sessions[k][1])
                old_eng, _ = self._sessions.pop(oldest_k)
                old_eng.close()
            eng = self.root.clone_session()
            self._sessions[key] = (eng, now)
            return eng

    def reload_model(self, ckpt_path: str, tok_path: str) -> dict:
        with self._lock:
            for eng, _ in self._sessions.values():
                eng.close()
            self._sessions.clear()
            return self.root.load(ckpt_path, tok_path)

    def close_all(self) -> None:
        with self._lock:
            for eng, _ in self._sessions.values():
                eng.close()
            self._sessions.clear()
            self.root.close()

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)


def make_handler(mgr: SessionManager, models: List[dict]):
    index_path = GLASSBOX_DIR / "index.html"

    class GlassBoxHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # quiet HTTP logs

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _stream_sse(self, eng: GlassBoxEngine, events_iter) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                for ev_name, payload in events_iter:
                    msg = f"event: {ev_name}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                eng.stop()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            sid = qs.get("sid", ["default"])[0]

            if parsed.path == "/healthz":
                self._send_json({
                    "ok": True,
                    "model": mgr.root.info.get("ckpt_name"),
                    "sessions": mgr.active_count(),
                })
                return

            if parsed.path in ("/", "/index.html"):
                body = index_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            eng = mgr.get(sid)

            if parsed.path == "/api/models":
                self._send_json({
                    "active": eng.info,
                    "steers": eng.steers,
                    "models": models,
                    "locked_model": mgr.lock_model,
                })
                return

            if parsed.path == "/api/attn":
                pos = int(qs.get("pos", ["0"])[0])
                layer = int(qs.get("layer", ["0"])[0])
                head = int(qs.get("head", ["0"])[0])
                weights = eng.get_head_attention(pos, layer, head)
                self._send_json({"pos": pos, "layer": layer, "head": head, "weights": weights})
                return

            if parsed.path == "/api/stream":
                prompt = qs.get("prompt", [""])[0]
                mode = qs.get("mode", ["chat"])[0]
                sys_p = qs.get("sys", ["You are MattGPT, a helpful, clear, and concise AI assistant."])[0]
                max_tokens = min(320, max(1, int(qs.get("max_tokens", ["120"])[0])))
                temp = float(qs.get("temp", ["0.7"])[0])
                top_k = int(qs.get("top_k", ["40"])[0])
                top_p = float(qs.get("top_p", ["0.9"])[0])
                rep_penalty = float(qs.get("rep_penalty", ["1.05"])[0])
                seed = int(qs.get("seed", ["42"])[0])
                cont = qs.get("continue", ["0"])[0] == "1"
                delay_ms = min(400, max(0, int(qs.get("delay_ms", ["0"])[0])))
                self._stream_sse(
                    eng,
                    eng.stream_generate(
                        prompt=prompt,
                        mode=mode,
                        sys_prompt=sys_p,
                        max_tokens=max_tokens,
                        temp=temp,
                        top_k=top_k,
                        top_p=top_p,
                        rep_penalty=rep_penalty,
                        seed=seed,
                        continue_turn=cont,
                        delay_ms=delay_ms,
                    ),
                )
                return

            if parsed.path == "/api/fork":
                fork_pos = int(qs.get("pos", ["1"])[0])
                forced_id = int(qs.get("id", ["0"])[0])
                mode = qs.get("mode", ["chat"])[0]
                max_tokens = min(320, max(1, int(qs.get("max_tokens", ["120"])[0])))
                temp = float(qs.get("temp", ["0.7"])[0])
                top_k = int(qs.get("top_k", ["40"])[0])
                top_p = float(qs.get("top_p", ["0.9"])[0])
                rep_penalty = float(qs.get("rep_penalty", ["1.05"])[0])
                delay_ms = min(400, max(0, int(qs.get("delay_ms", ["0"])[0])))
                self._stream_sse(
                    eng,
                    eng.stream_fork(
                        fork_pos=fork_pos,
                        forced_id=forced_id,
                        mode=mode,
                        max_tokens=max_tokens,
                        temp=temp,
                        top_k=top_k,
                        top_p=top_p,
                        rep_penalty=rep_penalty,
                        delay_ms=delay_ms,
                    ),
                )
                return

            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                data = self._read_json()
            except Exception as e:
                self._send_json({"error": str(e)}, status=400)
                return

            sid = str(data.get("sid") or "default")

            if parsed.path == "/api/load":
                if mgr.lock_model:
                    self._send_json({"error": "Model switching is disabled in public mode"}, status=403)
                    return
                ckpt = data.get("ckpt_path", "")
                tok = data.get("tok_path", "")
                try:
                    info = mgr.reload_model(ckpt, tok)
                    eng = mgr.get(sid)
                    self._send_json({"active": info, "steers": eng.steers})
                except Exception as e:
                    self._send_json({"error": str(e)}, status=400)
                return

            eng = mgr.get(sid)

            if parsed.path == "/api/steer/set":
                slot = int(data.get("slot", 0))
                alpha = float(data.get("alpha", 0.0))
                l0 = int(data.get("layer_start", -1))
                l1 = int(data.get("layer_end", -1))
                entry = eng.set_steering(slot, alpha, l0, l1)
                self._send_json({"ok": True, "steer": entry})
                return

            if parsed.path == "/api/steer/create":
                name = (data.get("name") or "Custom Vector").strip()
                pos_list = data.get("pos_prompts") or []
                neg_list = data.get("neg_prompts") or []
                if isinstance(pos_list, str):
                    pos_list = [s.strip() for s in pos_list.splitlines() if s.strip()]
                if isinstance(neg_list, str):
                    neg_list = [s.strip() for s in neg_list.splitlines() if s.strip()]
                used = {s["slot"] for s in eng.steers}
                slot = next((i for i in range(GB_MAX_STEERS) if i not in used), GB_MAX_STEERS - 1)
                L = eng.info["num_layers"]
                l0 = int(data.get("layer_start", max(1, L // 3)))
                l1 = int(data.get("layer_end", max(l0, L - 2)))
                try:
                    entry = eng.extract_steering(slot, name, pos_list, neg_list, l0, l1)
                    self._send_json({"ok": True, "steer": entry, "steers": eng.steers})
                except Exception as e:
                    self._send_json({"error": str(e)}, status=400)
                return

            if parsed.path == "/api/steer/clear":
                slot = int(data.get("slot", 0))
                eng.clear_steering(slot)
                self._send_json({"ok": True, "steers": eng.steers})
                return

            if parsed.path == "/api/stop":
                eng.stop()
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/reset":
                eng.reset()
                self._send_json({"ok": True})
                return

            self._send_json({"error": "not found"}, status=404)

    return GlassBoxHandler


def main() -> None:
    env_port = os.environ.get("PORT")
    default_port = int(env_port) if env_port else 8765
    default_host = "0.0.0.0" if env_port else "127.0.0.1"
    default_lock = os.environ.get("GLASSBOX_LOCK_MODEL", "0") == "1"
    default_max_sess = int(os.environ.get("GLASSBOX_MAX_SESSIONS", "12"))

    p = argparse.ArgumentParser(description="MattGPT Glass-Box Studio Server")
    p.add_argument("--host", type=str, default=default_host)
    p.add_argument("--port", type=int, default=default_port)
    p.add_argument("--ckpt", type=str, default=os.environ.get("GLASSBOX_CKPT") or None)
    p.add_argument("--tok", type=str, default=os.environ.get("GLASSBOX_TOK") or None)
    p.add_argument("--max-sessions", type=int, default=default_max_sess)
    p.add_argument("--lock-model", action="store_true", default=default_lock)
    args = p.parse_args()

    models = discover_models(args.ckpt, args.tok)
    if not models:
        raise SystemExit("No MGPT checkpoints found in checkpoints/. Pass --ckpt and --tok.")

    root = GlassBoxEngine()
    initial = models[0]
    if args.ckpt:
        match = next((m for m in models if Path(m["path"]).resolve() == Path(args.ckpt).resolve()), initial)
        initial = match
    info = root.load(initial["path"], initial["tok_path"])
    mgr = SessionManager(root, max_sessions=args.max_sessions, lock_model=args.lock_model)
    print(
        f"[glassbox] loaded {info['ckpt_name']} ({info['arch_name']}, "
        f"{info['num_params']/1e6:.2f}M params, L={info['num_layers']} H={info['num_heads']} "
        f"C={info['embed_dim']} V={info['vocab_size']}) | max_sessions={args.max_sessions} lock={args.lock_model}",
        flush=True,
    )
    print(f"[glassbox] listening on http://{args.host}:{args.port}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(mgr, models))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[glassbox] shutting down...")
    finally:
        server.server_close()
        mgr.close_all()


if __name__ == "__main__":
    main()
