"""
MattGPT-126M From-Scratch Pretraining on Google Colab (A100 / H100 / L4)

Data mix (100% ungated, streamed via Hugging Face datasets):
  - 60% HuggingFaceTB/smollm-corpus (fineweb-edu-dedup)
  - 30% HuggingFaceTB/smollm-corpus (cosmopedia-v2)
  - 10% codeparrot/codeparrot-clean

Exports native MGPT v2 checkpoints directly compatible with local c/mattgpt.
Supports seamless --resume from Google Drive across Colab disconnects.
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
from datasets import load_dataset

# Allow running from repo root or colab/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mattgpt_model import (
    BPETokenizer,
    LlamaConfig,
    MattGPTLlama,
    export_mgpt_checkpoint,
)


def parse_tokens_str(s: str) -> int:
    s = s.strip().lower().replace("_", "")
    if s.endswith("b"):
        return int(float(s[:-1]) * 1_000_000_000)
    if s.endswith("m"):
        return int(float(s[:-1]) * 1_000_000)
    if s.endswith("k"):
        return int(float(s[:-1]) * 1_000)
    return int(s)


def make_corpus_iterators(skip_docs: Dict[str, int]) -> Dict[str, Iterator[str]]:
    """Create infinite cycling iterators over the 3 ungated HF streaming datasets."""

    def stream_text(ds_name: str, config: str | None, col: str, skip: int) -> Iterator[str]:
        epoch = 0
        while True:
            ds = (
                load_dataset(ds_name, config, split="train", streaming=True)
                if config
                else load_dataset(ds_name, split="train", streaming=True)
            )
            if epoch == 0 and skip > 0:
                ds = ds.skip(skip)
            for row in ds:
                txt = row.get(col, "")
                if isinstance(txt, str) and len(txt) >= 120:
                    yield txt
            epoch += 1

    return {
        "fineweb": stream_text(
            "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "text", skip_docs.get("fineweb", 0)
        ),
        "cosmo": stream_text(
            "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text", skip_docs.get("cosmo", 0)
        ),
        "code": stream_text(
            "codeparrot/codeparrot-clean", None, "content", skip_docs.get("code", 0)
        ),
    }


def ensure_tokenizer_and_val(
    out_dir: Path,
    vocab_size: int,
    tok_sample_mb: int = 120,
    val_tokens_target: int = 1_048_576,
) -> Tuple[Path, Path, Dict[str, int]]:
    """Train c/bpe tokenizer (once) and build a fixed 1M-token validation shard (once)."""
    bpe_path = out_dir / f"mattgpt_{vocab_size // 1024}k.bpe"
    val_path = out_dir / "val_1m.tokens.bin"
    repo_root = Path(__file__).resolve().parent.parent
    bpe_bin = repo_root / "c" / "bpe"
    if not bpe_bin.exists():
        raise FileNotFoundError(f"Missing {bpe_bin}. Build with: make -C c bpe libbpe")

    # Fixed initial offset reserved for tokenizer sample + validation shard
    # so training streams never overlap with the validation documents!
    train_start_skip = {"fineweb": 60_000, "cosmo": 30_000, "code": 15_000}

    if not bpe_path.exists():
        print(f"[tok] collecting ~{tok_sample_mb} MB balanced corpus sample for V={vocab_size} BPE...")
        tmp_txt = out_dir / "_tok_sample.txt"
        iters = make_corpus_iterators({"fineweb": 0, "cosmo": 0, "code": 0})
        rng = random.Random(1234)
        target_bytes = tok_sample_mb * 1024 * 1024
        written = 0
        docs = 0
        with open(tmp_txt, "w", encoding="utf-8") as f:
            while written < target_bytes:
                r = rng.random()
                key = "fineweb" if r < 0.60 else ("cosmo" if r < 0.90 else "code")
                txt = next(iters[key]).replace("\r", "").strip()
                if len(txt) > 16_000:
                    txt = txt[:16_000]
                chunk = txt + "\n\n---\n\n"
                f.write(chunk)
                written += len(chunk.encode("utf-8", errors="ignore"))
                docs += 1
        print(f"[tok] sampled {docs:,} docs ({written / 1e6:.1f} MB), training c/bpe...")
        subprocess.run(
            [
                str(bpe_bin),
                "train",
                str(tmp_txt),
                str(bpe_path),
                "--vocab",
                str(vocab_size),
                "--chat-tokens",
                "--eot-delim",
                "\\n\\n---\\n\\n",
            ],
            check=True,
        )
        tmp_txt.unlink(missing_ok=True)
    else:
        print(f"[tok] reusing existing tokenizer: {bpe_path}")

    if not val_path.exists():
        print(f"[val] building fixed {val_tokens_target:,}-token validation shard...")
        tok = BPETokenizer(str(bpe_path))
        # Take validation docs right after tokenizer sample, well before train_start_skip
        val_iters = make_corpus_iterators({"fineweb": 45_000, "cosmo": 22_000, "code": 10_000})
        rng = random.Random(9999)
        chunks: List[np.ndarray] = []
        total_toks = 0
        total_bytes = 0
        while total_toks < val_tokens_target + 4096:
            r = rng.random()
            key = "fineweb" if r < 0.60 else ("cosmo" if r < 0.90 else "code")
            txt = next(val_iters[key]).replace("\r", "").strip()
            total_bytes += len(txt.encode("utf-8", errors="ignore"))
            ids = tok.encode(txt)
            if ids.size == 0:
                continue
            chunks.append(ids)
            chunks.append(np.array([tok.eot_id], dtype=np.uint32))
            total_toks += int(ids.size) + 1
        val_arr = np.concatenate(chunks)[:val_tokens_target].astype(np.uint32)
        val_arr.tofile(str(val_path))
        bytes_per_tok = total_bytes / max(total_toks, 1)
        (out_dir / "val_stats.txt").write_text(f"{bytes_per_tok:.4f}\n")
        tok.close()
        print(
            f"[val] saved {val_arr.size:,} val tokens (compression={bytes_per_tok:.2f} bytes/tok) -> {val_path}"
        )
    else:
        print(f"[val] reusing existing validation shard: {val_path}")

    return bpe_path, val_path, train_start_skip


class PrefetchStreamLoader:
    """Background-threaded streaming token packer (60M+ tok/s C BPE, zero GPU stalls)."""

    def __init__(
        self,
        bpe_path: str,
        batch_size: int,
        seq_len: int,
        skip_docs: Dict[str, int],
        seed: int = 42,
        queue_size: int = 32,
    ):
        self.bpe_path = bpe_path
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.skip_docs = dict(skip_docs)
        self.docs_read = dict(skip_docs)
        self.seed = seed
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self.anneal_mode = threading.Event()
        self._err: List[BaseException] = []
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        tok = BPETokenizer(self.bpe_path)
        try:
            iters = make_corpus_iterators(self.skip_docs)
            rng = random.Random(self.seed)
            B, T = self.batch_size, self.seq_len
            need = B * T + 1
            buf = np.empty(0, dtype=np.uint32)
            pending: List[np.ndarray] = []
            pending_len = 0

            while not self._stop.is_set():
                while buf.size + pending_len < need * 4:
                    r = rng.random()
                    if self.anneal_mode.is_set():
                        # High-quality annealing mix: 45% Cosmopedia textbooks, 35% FineWeb-Edu, 20% Python
                        key = "cosmo" if r < 0.45 else ("fineweb" if r < 0.80 else "code")
                    else:
                        # Stable pretraining mix: 60% FineWeb-Edu, 30% Cosmopedia, 10% Python
                        key = "fineweb" if r < 0.60 else ("cosmo" if r < 0.90 else "code")
                    txt = next(iters[key]).replace("\r", "").strip()
                    self.docs_read[key] += 1
                    ids = tok.encode(txt)
                    if ids.size == 0:
                        continue
                    pending.append(ids)
                    pending.append(np.array([tok.eot_id], dtype=np.uint32))
                    pending_len += int(ids.size) + 1

                if pending:
                    buf = np.concatenate([buf] + pending)
                    pending.clear()
                    pending_len = 0

                while buf.size >= need and not self._stop.is_set():
                    chunk = buf[:need]
                    buf = buf[B * T :]
                    x = torch.from_numpy(chunk[:-1].astype(np.int64)).view(B, T)
                    y = torch.from_numpy(chunk[1:].astype(np.int64)).view(B, T)
                    while not self._stop.is_set():
                        try:
                            self._q.put((x, y), timeout=0.5)
                            break
                        except queue.Full:
                            continue
        except BaseException as e:
            self._err.append(e)
        finally:
            tok.close()

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        while True:
            if self._err:
                raise self._err[0]
            try:
                return self._q.get(timeout=1.0)
            except queue.Empty:
                continue

    def close(self) -> None:
        self._stop.set()


def lr_schedule(step: int, base_lr: float, warmup: int, max_steps: int, decay_frac: float = 0.12) -> float:
    """WSD (Warmup-Stable-Decay) schedule: linear warmup -> constant peak -> cosine cooldown to 1%."""
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    decay_steps = max(1, int(max_steps * decay_frac))
    decay_start = max(warmup, max_steps - decay_steps)
    if step < decay_start:
        return base_lr
    prog = float(step - decay_start) / float(max(max_steps - decay_start, 1))
    prog = min(max(prog, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    min_lr = base_lr * 0.01
    return min_lr + (base_lr - min_lr) * cosine


@torch.no_grad()
def evaluate_val(
    model: MattGPTLlama,
    val_tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: str,
    max_batches: int = 32,
) -> float:
    model.eval()
    stride = batch_size * seq_len
    n_batches = min(max_batches, (val_tokens.size - 1) // stride)
    total_loss = 0.0
    for i in range(n_batches):
        off = i * stride
        chunk = val_tokens[off : off + stride + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64)).view(batch_size, seq_len).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[1:].astype(np.int64)).view(batch_size, seq_len).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total_loss += float(loss.item())
    model.train()
    return total_loss / max(n_batches, 1)


def main() -> None:
    p = argparse.ArgumentParser(description="MattGPT-138M Colab Pretraining (WSD + QK-Norm)")
    p.add_argument("--out-dir", type=str, required=True, help="Output dir (e.g. /content/drive/MyDrive/mattgpt_138m)")
    p.add_argument("--total-tokens", type=str, default="20b", help="Total training tokens (e.g. 50m, 5b, 20b)")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--arch", type=int, default=2, help="1=Llama, 2=Llama+QK-Norm")
    p.add_argument("--batch-size", type=int, default=32, help="Microbatch size per GPU step")
    p.add_argument("--grad-accum", type=int, default=16, help="Grad accum steps (32*1024*16 = 524,288 tok/step)")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--decay-frac", type=float, default=0.12, help="Final fraction of steps for WSD cooldown + annealing")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--sample-every", type=int, default=400)
    p.add_argument("--resume", action="store_true", help="Resume from out-dir/pretrain_latest.pt")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required (select A100, H100, or L4 in Colab)"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    device = "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bpe_path, val_path, base_skip = ensure_tokenizer_and_val(out_dir, args.vocab_size)
    val_tokens = np.fromfile(str(val_path), dtype=np.uint32)
    bytes_per_tok = float((out_dir / "val_stats.txt").read_text().strip()) if (out_dir / "val_stats.txt").exists() else 4.3

    tok = BPETokenizer(str(bpe_path))
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size,
        context_length=args.ctx,
        embed_dim=args.dim,
        num_heads=args.heads,
        num_layers=args.layers,
        dropout=0.0,
        tie_weights=1,
        arch=args.arch,
    )
    model = MattGPTLlama(cfg).to(device)
    n_params = model.num_parameters()

    # Parameter groups: decay 2D+ matrices, no decay on 1D RMSNorm weights
    decay_params = [param for param in model.parameters() if param.ndim >= 2]
    nodecay_params = [param for param in model.parameters() if param.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.wd},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    total_tokens = parse_tokens_str(args.total_tokens)
    tokens_per_step = args.batch_size * args.ctx * args.grad_accum
    max_steps = max(1, total_tokens // tokens_per_step)
    warmup = min(args.warmup_steps, max(1, max_steps // 10))
    anneal_start = max(warmup, max_steps - max(1, int(max_steps * args.decay_frac)))

    start_step = 0
    tokens_seen = 0
    best_val = float("inf")
    skip_docs = dict(base_skip)

    pt_ckpt_path = out_dir / "pretrain_latest.pt"
    c_ckpt_path = out_dir / "mattgpt_138m_base.c.ckpt"
    c_best_path = out_dir / "mattgpt_138m_base.c.ckpt.best"

    if args.resume and pt_ckpt_path.exists():
        print(f"[resume] loading {pt_ckpt_path}...")
        state = torch.load(str(pt_ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        tokens_seen = int(state["tokens_seen"])
        best_val = float(state.get("best_val", float("inf")))
        skip_docs = state.get("docs_read", base_skip)
        print(
            f"[resume] step={start_step}/{max_steps}, tokens_seen={tokens_seen:,}, best_val={best_val:.4f}, docs={skip_docs}"
        )

    compiled_model = model if args.no_compile else torch.compile(model)

    gpu_name = torch.cuda.get_device_name(0)
    arch_str = "llama+qknorm" if cfg.arch == 2 else "llama"
    print(f"[setup] GPU={gpu_name} | arch={arch_str} params={n_params:,} (V={cfg.vocab_size} T={cfg.context_length} C={cfg.embed_dim} H={cfg.num_heads} L={cfg.num_layers} ff={cfg.ff_dim})")
    print(f"[setup] target={total_tokens/1e9:.2f}B tok | steps={max_steps:,} (anneal@{anneal_start:,}) | eff_batch={tokens_per_step:,} tok/step | WSD peak_lr={args.lr:.1e}")

    loader = PrefetchStreamLoader(
        str(bpe_path),
        batch_size=args.batch_size,
        seq_len=args.ctx,
        skip_docs=skip_docs,
        seed=args.seed + start_step,
    )

    def save_all(step_num: int, is_best: bool = False) -> None:
        raw_state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step_num,
            "tokens_seen": tokens_seen,
            "best_val": best_val,
            "docs_read": dict(loader.docs_read),
            "cfg": cfg.__dict__,
        }
        tmp_pt = str(pt_ckpt_path) + ".tmp"
        torch.save(raw_state, tmp_pt)
        os.replace(tmp_pt, str(pt_ckpt_path))
        export_mgpt_checkpoint(model, str(c_ckpt_path), step_num, tokens_seen, best_val)
        if is_best:
            export_mgpt_checkpoint(model, str(c_best_path), step_num, tokens_seen, best_val)

    t_run = time.time()
    initial_tokens = tokens_seen

    try:
        anneal_announced = False
        for step in range(start_step, max_steps):
            t0 = time.time()
            if step >= anneal_start and not anneal_announced:
                loader.anneal_mode.set()
                anneal_announced = True
                print(f"[anneal] step={step+1}: entering final {args.decay_frac*100:.0f}% WSD cooldown + high-quality data mix!", flush=True)
            lr = lr_schedule(step, args.lr, warmup, max_steps, args.decay_frac)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(args.grad_accum):
                x, y = loader.next_batch()
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = compiled_model(x, y)
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
                loss_accum += float(loss.detach().item()) / args.grad_accum

            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            tokens_seen += tokens_per_step

            if step == start_step or (step + 1) % args.log_every == 0 or step == max_steps - 1:
                torch.cuda.synchronize()
                dt = time.time() - t0
                elapsed = time.time() - t_run
                avg_tps = (tokens_seen - initial_tokens) / max(elapsed, 1e-6)
                rem_s = max(0.0, (max_steps - step - 1) * tokens_per_step / max(avg_tps, 1.0))
                bpb = loss_accum / (bytes_per_tok * math.log(2.0))
                print(
                    f"[train] step={step+1:5d}/{max_steps} loss={loss_accum:.4f} bpb={bpb:.3f} "
                    f"lr={lr:.2e} gnorm={gnorm:.3f} step_s={dt:.2f} tok/s={avg_tps:,.0f} "
                    f"seen={tokens_seen/1e9:.3f}B eta={rem_s/60:.1f}m",
                    flush=True,
                )

            if (step + 1) % args.val_every == 0 or step == max_steps - 1:
                vloss = evaluate_val(compiled_model, val_tokens, args.batch_size, args.ctx, device)
                vbpb = vloss / (bytes_per_tok * math.log(2.0))
                is_best = vloss < best_val
                if is_best:
                    best_val = vloss
                print(
                    f"[val]   step={step+1:5d} val_loss={vloss:.4f} val_ppl={math.exp(min(vloss,20)):.2f} "
                    f"val_bpb={vbpb:.3f} {'*BEST*' if is_best else ''}",
                    flush=True,
                )
                if is_best:
                    save_all(step + 1, is_best=True)

            if (step + 1) % args.save_every == 0:
                save_all(step + 1, is_best=False)
                print(f"[ckpt]  saved {c_ckpt_path} (step={step+1})", flush=True)

            if args.sample_every > 0 and (step + 1) % args.sample_every == 0:
                prompt = "The reason why the sky appears blue is"
                pids = torch.tensor([tok.encode(prompt).tolist()], dtype=torch.long, device=device)
                gen = model.generate(pids, max_new_tokens=100, temperature=0.7, top_k=40, top_p=0.9, eot_id=tok.eot_id)
                print(f"\n[sample step={step+1}]\n{tok.decode(gen[0].tolist())}\n", flush=True)
                model.train()

        save_all(max_steps, is_best=False)
        print(f"[done] finished {max_steps} steps ({tokens_seen/1e9:.3f}B tok) in {(time.time()-t_run)/60:.1f}m -> {c_ckpt_path}")
    finally:
        loader.close()
        tok.close()


if __name__ == "__main__":
    main()
