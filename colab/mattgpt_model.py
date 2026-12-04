"""
MattGPT Llama PyTorch model + native C BPE wrapper + MGPT v2 binary exporter.

Matches c/mattgpt.c (arch=1, Llama: RMSNorm + adjacent-pair RoPE + SwiGLU,
bias-free linears, tied embeddings) to <1e-5 logit parity so models trained on
Colab A100/H100 export directly to native C/Metal checkpoints with zero conversion.
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT_MAGIC = 0x5450474D  # "MGPT"
CKPT_VERSION = 2


# ----------------------------------------------------------------------------
# Fast C BPE Tokenizer Wrapper (ctypes -> c/libbpe.{so,dylib}, 60M+ tok/s)
# ----------------------------------------------------------------------------


class BPETokenizer:
    def __init__(self, bpe_path: str, lib_path: Optional[str] = None):
        if lib_path is None:
            ext = "dylib" if platform.system() == "Darwin" else "so"
            repo_root = Path(__file__).resolve().parent.parent
            candidates = [
                repo_root / "c" / f"libbpe.{ext}",
                Path("c") / f"libbpe.{ext}",
                Path(f"libbpe.{ext}"),
            ]
            for c in candidates:
                if c.exists():
                    lib_path = str(c)
                    break
            if lib_path is None:
                raise FileNotFoundError(
                    f"Could not find libbpe.{ext}. Compile it with: make -C c libbpe"
                )

        self._lib = ctypes.CDLL(lib_path)
        self._lib.bpe_lib_load.argtypes = [ctypes.c_char_p]
        self._lib.bpe_lib_load.restype = ctypes.c_void_p
        self._lib.bpe_lib_free.argtypes = [ctypes.c_void_p]
        self._lib.bpe_lib_free.restype = None
        self._lib.bpe_lib_vocab_size.argtypes = [ctypes.c_void_p]
        self._lib.bpe_lib_vocab_size.restype = ctypes.c_uint32
        self._lib.bpe_lib_eot_id.argtypes = [ctypes.c_void_p]
        self._lib.bpe_lib_eot_id.restype = ctypes.c_int32
        self._lib.bpe_lib_sys_id.argtypes = [ctypes.c_void_p]
        self._lib.bpe_lib_sys_id.restype = ctypes.c_int32
        self._lib.bpe_lib_user_id.argtypes = [ctypes.c_void_p]
        self._lib.bpe_lib_user_id.restype = ctypes.c_int32
        self._lib.bpe_lib_asst_id.argtypes = [ctypes.c_void_p]
        self._lib.bpe_lib_asst_id.restype = ctypes.c_int32
        self._lib.bpe_lib_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.bpe_lib_encode.restype = ctypes.c_void_p
        self._lib.bpe_lib_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.bpe_lib_decode.restype = ctypes.c_void_p
        self._lib.bpe_lib_free_buf.argtypes = [ctypes.c_void_p]
        self._lib.bpe_lib_free_buf.restype = None

        self._handle = self._lib.bpe_lib_load(os.fsencode(bpe_path))
        if not self._handle:
            raise RuntimeError(f"Failed to load BPE tokenizer from {bpe_path}")
        self.vocab_size: int = int(self._lib.bpe_lib_vocab_size(self._handle))
        self.eot_id: int = int(self._lib.bpe_lib_eot_id(self._handle))
        self.sys_id: int = int(self._lib.bpe_lib_sys_id(self._handle))
        self.user_id: int = int(self._lib.bpe_lib_user_id(self._handle))
        self.asst_id: int = int(self._lib.bpe_lib_asst_id(self._handle))

    def encode(self, text: str) -> np.ndarray:
        raw = text.encode("utf-8", errors="ignore")
        if not raw:
            return np.empty(0, dtype=np.uint32)
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.bpe_lib_encode(self._handle, raw, len(raw), ctypes.byref(out_len))
        n = int(out_len.value)
        if not ptr or n == 0:
            if ptr:
                self._lib.bpe_lib_free_buf(ptr)
            return np.empty(0, dtype=np.uint32)
        arr = np.ctypeslib.as_array((ctypes.c_uint32 * n).from_address(ptr)).copy()
        self._lib.bpe_lib_free_buf(ptr)
        return arr

    def decode(self, ids) -> str:
        arr = np.ascontiguousarray(ids, dtype=np.uint32)
        if arr.size == 0:
            return ""
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.bpe_lib_decode(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            arr.size,
            ctypes.byref(out_len),
        )
        n = int(out_len.value)
        if not ptr or n == 0:
            if ptr:
                self._lib.bpe_lib_free_buf(ptr)
            return ""
        raw = ctypes.string_at(ptr, n)
        self._lib.bpe_lib_free_buf(ptr)
        return raw.decode("utf-8", errors="replace")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.bpe_lib_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


# ----------------------------------------------------------------------------
# Exact MattGPT Llama Architecture (matches c/mattgpt.c arch=1)
# ----------------------------------------------------------------------------


@dataclass
class LlamaConfig:
    vocab_size: int = 32768
    context_length: int = 1024
    embed_dim: int = 768
    num_heads: int = 12
    num_layers: int = 16
    dropout: float = 0.0
    tie_weights: int = 1
    arch: int = 2  # 1 = Llama, 2 = Llama + parameter-free QK-Norm

    @property
    def ff_dim(self) -> int:
        raw = (8 * self.embed_dim) // 3
        if self.embed_dim >= 64:
            mult = 64
            return ((raw + mult // 2) // mult) * mult
        return max(raw, 4)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rstd).to(orig_dtype) * self.weight


def precompute_rope_cache(
    seq_len: int, head_dim: int, theta: float = 10000.0, device=None
) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    p = torch.arange(half, dtype=torch.float32, device=device)
    freqs = 1.0 / (theta ** ((2.0 * p) / float(head_dim)))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)  # [T, half]
    return torch.cos(angles), torch.sin(angles)


def apply_rope_adjacent(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """
    Adjacent-pair RoPE matching c/mattgpt.c rope_apply:
      x: [B, H, T, hs]
      cos, sin: [T, hs/2]
    """
    orig_dtype = x.dtype
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, hs/2]
    s = sin.unsqueeze(0).unsqueeze(0)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    out = torch.stack((y0, y1), dim=-1).flatten(-2)
    return out.to(orig_dtype)


def qk_rmsnorm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.embed_dim
        ff = cfg.ff_dim
        self.ln1 = RMSNorm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.attproj = nn.Linear(C, C, bias=False)
        self.ln2 = RMSNorm(C)
        # Fused [gate, up] projection matching c/mattgpt.c fc1_w
        self.fc1 = nn.Linear(C, 2 * ff, bias=False)
        self.fc2 = nn.Linear(ff, C, bias=False)
        self.ff_dim = ff

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, C = x.shape
        H = self.cfg.num_heads
        hs = C // H

        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, H, hs).transpose(1, 2)
        k = k.view(B, T, H, hs).transpose(1, 2)
        v = v.view(B, T, H, hs).transpose(1, 2)

        if self.cfg.arch == 2:
            q = qk_rmsnorm(q)
            k = qk_rmsnorm(k)

        q = apply_rope_adjacent(q, cos, sin)
        k = apply_rope_adjacent(k, cos, sin)

        drop_p = self.cfg.dropout if self.training else 0.0
        att = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        att = att.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.attproj(att)

        h2 = self.ln2(x)
        gate_up = self.fc1(h2)
        gate, up = gate_up.split(self.ff_dim, dim=-1)
        act = F.silu(gate) * up
        if drop_p > 0.0:
            act = F.dropout(act, p=drop_p, training=True)
        x = x + self.fc2(act)
        return x


class MattGPTLlama(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.blocks = nn.ModuleList([LlamaBlock(cfg) for _ in range(cfg.num_layers)])
        self.lnf = RMSNorm(cfg.embed_dim)
        if not cfg.tie_weights:
            self.lm_head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        else:
            self.lm_head = None

        cos, sin = precompute_rope_cache(cfg.context_length, cfg.embed_dim // cfg.num_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        base_std = 0.02
        resid_std = 0.02 / math.sqrt(2.0 * self.cfg.num_layers)
        nn.init.normal_(self.wte.weight, mean=0.0, std=base_std)
        for blk in self.blocks:
            nn.init.ones_(blk.ln1.weight)
            nn.init.ones_(blk.ln2.weight)
            nn.init.normal_(blk.qkv.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.attproj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.fc1.weight, mean=0.0, std=base_std)
            nn.init.normal_(blk.fc2.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.lnf.weight)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=base_std)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        x = self.wte(idx)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.lnf(x)
        if self.cfg.tie_weights:
            logits = F.linear(x, self.wte.weight)
        else:
            logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        eot_id: Optional[int] = 256,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.context_length :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()
            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    mask = cum - sorted_probs > top_p
                    sorted_probs[mask] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    sampled = torch.multinomial(sorted_probs, num_samples=1)
                    next_id = sorted_idx.gather(-1, sampled)
                else:
                    next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eot_id is not None and int(next_id.item()) == eot_id:
                break
        return idx


# ----------------------------------------------------------------------------
# Exact MGPT v2 Binary Checkpoint Export / Load (100% compatible with c/mattgpt)
# ----------------------------------------------------------------------------

_HDR_FMT = "<II5if2i2iQfI"  # 64 bytes exact match with C CheckpointHeader


def export_mgpt_checkpoint(
    model: MattGPTLlama,
    path: str,
    global_step: int = 0,
    tokens_seen: int = 0,
    best_val_loss: float = float("inf"),
) -> None:
    """Export PyTorch MattGPTLlama weights directly to native C MGPT v2 .ckpt."""
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    cfg = raw.cfg
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    hdr = struct.pack(
        _HDR_FMT,
        CKPT_MAGIC,
        CKPT_VERSION,
        cfg.vocab_size,
        cfg.context_length,
        cfg.embed_dim,
        cfg.num_heads,
        cfg.num_layers,
        float(cfg.dropout),
        int(cfg.tie_weights),
        int(cfg.arch),  # 1 = Llama, 2 = Llama + QK-Norm
        int(global_step),
        0,  # opt_step
        int(tokens_seen),
        float(best_val_loss),
        0,  # has_optimizer = 0 (compact inference/SFT-init checkpoint)
    )
    assert len(hdr) == 64

    def to_f32(t: torch.Tensor) -> np.ndarray:
        return t.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()

    chunks: List[np.ndarray] = []
    # Exact order of c/mattgpt.c bind_param_tensors for arch=1:
    # wte, ln1_w, qkvw, attproj_w, ln2_w, fc1_w, fc2_w, lnf_w, [lm_head]
    chunks.append(to_f32(raw.wte.weight))
    chunks.append(np.stack([to_f32(b.ln1.weight) for b in raw.blocks], axis=0))
    chunks.append(np.stack([to_f32(b.qkv.weight.T) for b in raw.blocks], axis=0))
    chunks.append(np.stack([to_f32(b.attproj.weight.T) for b in raw.blocks], axis=0))
    chunks.append(np.stack([to_f32(b.ln2.weight) for b in raw.blocks], axis=0))
    chunks.append(np.stack([to_f32(b.fc1.weight.T) for b in raw.blocks], axis=0))
    chunks.append(np.stack([to_f32(b.fc2.weight.T) for b in raw.blocks], axis=0))
    chunks.append(to_f32(raw.lnf.weight))
    if not cfg.tie_weights:
        chunks.append(to_f32(raw.lm_head.weight.T))

    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        for arr in chunks:
            f.write(arr.tobytes())
    os.replace(tmp_path, path)


def load_mgpt_checkpoint(path: str, device: str = "cpu") -> Tuple[MattGPTLlama, dict]:
    """Load a native C MGPT v2 Llama checkpoint into PyTorch."""
    with open(path, "rb") as f:
        hdr_bytes = f.read(64)
        (
            magic,
            version,
            vocab_size,
            context_length,
            embed_dim,
            num_heads,
            num_layers,
            dropout,
            tie_weights,
            arch,
            global_step,
            opt_step,
            tokens_seen,
            best_val_loss,
            has_optimizer,
        ) = struct.unpack(_HDR_FMT, hdr_bytes)
        if magic != CKPT_MAGIC or version != CKPT_VERSION or arch not in (1, 2):
            raise ValueError(
                f"Expected MGPT v2 Llama checkpoint (magic={hex(magic)}, ver={version}, arch={arch})"
            )

        cfg = LlamaConfig(
            vocab_size=vocab_size,
            context_length=context_length,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            tie_weights=tie_weights,
            arch=arch,
        )
        model = MattGPTLlama(cfg)
        L, C, ff, V = num_layers, embed_dim, cfg.ff_dim, vocab_size

        def read_f32(shape) -> torch.Tensor:
            n = 1
            for s in shape:
                n *= s
            data = np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(shape).copy()
            return torch.from_numpy(data)

        with torch.no_grad():
            model.wte.weight.copy_(read_f32((V, C)))
            ln1_w = read_f32((L, C))
            qkvw = read_f32((L, C, 3 * C))
            attproj_w = read_f32((L, C, C))
            ln2_w = read_f32((L, C))
            fc1_w = read_f32((L, C, 2 * ff))
            fc2_w = read_f32((L, ff, C))
            model.lnf.weight.copy_(read_f32((C,)))
            for l, blk in enumerate(model.blocks):
                blk.ln1.weight.copy_(ln1_w[l])
                blk.qkv.weight.copy_(qkvw[l].T)
                blk.attproj.weight.copy_(attproj_w[l].T)
                blk.ln2.weight.copy_(ln2_w[l])
                blk.fc1.weight.copy_(fc1_w[l].T)
                blk.fc2.weight.copy_(fc2_w[l].T)
            if not tie_weights:
                model.lm_head.weight.copy_(read_f32((C, V)).T)

    model.to(device)
    meta = {
        "global_step": global_step,
        "opt_step": opt_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "has_optimizer": has_optimizer,
    }
    return model, meta
