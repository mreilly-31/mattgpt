"""
MattGPT-138M Multi-Turn Chat SFT on HuggingFaceTB/smoltalk (Colab A100 / H100 / L4)

Loads a pretrained native MGPT v2 base checkpoint, runs multi-turn assistant-masked
SFT on SmolTalk using dedicated v2 chat special tokens (<|system|>, <|user|>,
<|assistant|>, <|endoftext|>), and exports mattgpt_138m_sft.c.ckpt.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mattgpt_model import (
    BPETokenizer,
    export_mgpt_checkpoint,
    load_mgpt_checkpoint,
)

DEFAULT_SYS_PROMPT = "You are MattGPT, a helpful, clear, and concise AI assistant."

# High-signal SmolTalk subsets tailored for 138M-class helpful assistants
SMOLTALK_SUBSETS = [
    ("everyday-conversations", 2_500),
    ("smol-magpie-ultra", 60_000),
    ("openhermes-100k", 35_000),
    ("smol-summarize", 15_000),
    ("smol-rewrite", 15_000),
    ("self-oss-instruct", 15_000),
    ("smol-constraints", 10_000),
]


def format_chat_prompt_ids(
    tok: BPETokenizer,
    user_msg: str,
    sys_prompt: str = DEFAULT_SYS_PROMPT,
    is_first_turn: bool = True,
) -> List[int]:
    """Build single-turn prompt token IDs matching c/mattgpt.c build_chat_turn_ids()."""
    if tok.user_id >= 0 and tok.asst_id >= 0 and tok.eot_id >= 0:
        ids: List[int] = []
        if is_first_turn and sys_prompt and tok.sys_id >= 0:
            ids.append(tok.sys_id)
            ids.extend(tok.encode(sys_prompt).tolist())
            ids.append(tok.eot_id)
        ids.append(tok.user_id)
        ids.extend(tok.encode(user_msg).tolist())
        ids.append(tok.eot_id)
        ids.append(tok.asst_id)
        return ids
    prefix = f"{'' if is_first_turn else chr(10)}User: {user_msg}\nAssistant:\n"
    return tok.encode(prefix).tolist()


def encode_conversation(
    tok: BPETokenizer,
    messages: List[dict],
    ctx: int,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray] | None:
    """
    Encode multi-turn conversation matching c/mattgpt --chat exactly:
      v2 tokenizer (dedicated chat tokens):
        [Optional] [sys_id] + encode(sys_msg) + [eot]                  (masked -100)
        Turn k:    [user_id] + encode(u_k) + [eot] + [asst_id]         (masked -100)
                   + encode(a_k) + [eot]                               (trained)
      v1 tokenizer fallback:
        Turn k:    "\nUser: <u_k>\nAssistant:\n" (masked) + <a_k> + [eot] (trained)
    """
    use_v2_chat = (tok.user_id >= 0 and tok.asst_id >= 0 and tok.eot_id >= 0)
    seq: List[int] = []
    mask: List[bool] = []  # True = train on predicting this token

    # Extract optional leading system message
    sys_text = ""
    i = 0
    n = len(messages)
    while i < n and messages[i].get("role", "") == "system":
        c = (messages[i].get("content") or "").strip()
        if c and not sys_text:
            sys_text = c
        i += 1

    if use_v2_chat and tok.sys_id >= 0:
        # Use conversation's system prompt if present; otherwise inject DEFAULT_SYS_PROMPT
        # 80% of the time (20% omitted so model works cleanly both with and without --sys "").
        chosen_sys = sys_text if sys_text else (DEFAULT_SYS_PROMPT if rng.random() < 0.8 else "")
        if chosen_sys:
            s_ids = [tok.sys_id] + tok.encode(chosen_sys).tolist() + [tok.eot_id]
            if len(s_ids) < ctx // 2:
                seq.extend(s_ids)
                mask.extend([False] * len(s_ids))

    turn = 0
    while i < n:
        role = messages[i].get("role", "")
        content = (messages[i].get("content") or "").strip()
        if role != "user" or not content:
            i += 1
            continue
        if i + 1 >= n or messages[i + 1].get("role") != "assistant":
            break
        reply = (messages[i + 1].get("content") or "").strip()
        i += 2
        if not reply:
            continue

        if use_v2_chat:
            p_ids = [tok.user_id] + tok.encode(content).tolist() + [tok.eot_id, tok.asst_id]
        else:
            prefix = f"{'' if turn == 0 else chr(10)}User: {content}\nAssistant:\n"
            p_ids = tok.encode(prefix).tolist()

        r_ids = tok.encode(reply).tolist() + [tok.eot_id]
        if len(seq) + len(p_ids) + len(r_ids) > ctx + 1:
            if turn == 0:
                return None  # single turn too long for ctx
            break  # keep complete earlier turns without truncating mid-answer

        seq.extend(p_ids)
        mask.extend([False] * len(p_ids))
        seq.extend(r_ids)
        mask.extend([True] * len(r_ids))
        turn += 1

    if turn == 0 or sum(mask) < 8:
        return None

    inp = np.full(ctx, tok.eot_id, dtype=np.int32)
    tgt = np.full(ctx, -100, dtype=np.int32)
    L = len(seq) - 1
    inp[:L] = seq[:-1]
    for pos in range(L):
        if mask[pos + 1]:
            tgt[pos] = seq[pos + 1]
    return inp, tgt


def build_or_load_sft_cache(
    out_dir: Path,
    tok: BPETokenizer,
    ctx: int,
    max_examples: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tag = "chatv2" if tok.user_id >= 0 else "v1"
    cache_path = out_dir / f"smoltalk_sft_{tag}_v{tok.vocab_size}_ctx{ctx}.pt"
    if cache_path.exists():
        print(f"[sft] loading cached SFT dataset: {cache_path}")
        d = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        return d["train_x"], d["train_y"], d["val_x"], d["val_y"]

    from datasets import load_dataset

    print(f"[sft] streaming & packing SmolTalk conversations (format={tag}, ctx={ctx})...")
    rng = random.Random(42)
    train_x_list: List[np.ndarray] = []
    train_y_list: List[np.ndarray] = []
    val_x_list: List[np.ndarray] = []
    val_y_list: List[np.ndarray] = []

    scale = max_examples / sum(cap for _, cap in SMOLTALK_SUBSETS)
    for cfg_name, base_cap in SMOLTALK_SUBSETS:
        cap = max(500, int(base_cap * scale))
        kept = 0
        ds = load_dataset("HuggingFaceTB/smoltalk", cfg_name, split="train", streaming=True)
        for row in ds:
            msgs = row.get("messages")
            if not msgs:
                continue
            enc = encode_conversation(tok, msgs, ctx, rng)
            if enc is None:
                continue
            train_x_list.append(enc[0])
            train_y_list.append(enc[1])
            kept += 1
            if kept >= cap:
                break

        val_kept = 0
        ds_val = load_dataset("HuggingFaceTB/smoltalk", cfg_name, split="test", streaming=True)
        for row in ds_val:
            msgs = row.get("messages")
            if not msgs:
                continue
            enc = encode_conversation(tok, msgs, ctx, rng)
            if enc is None:
                continue
            val_x_list.append(enc[0])
            val_y_list.append(enc[1])
            val_kept += 1
            if val_kept >= 250:
                break
        print(f"  [{cfg_name:24s}] train={kept:6d}  val={val_kept:4d}", flush=True)

    # Shuffle train
    order = list(range(len(train_x_list)))
    rng.shuffle(order)
    train_x = torch.from_numpy(np.stack([train_x_list[i] for i in order]))
    train_y = torch.from_numpy(np.stack([train_y_list[i] for i in order]))
    val_x = torch.from_numpy(np.stack(val_x_list))
    val_y = torch.from_numpy(np.stack(val_y_list))

    torch.save({"train_x": train_x, "train_y": train_y, "val_x": val_x, "val_y": val_y}, str(cache_path))
    print(f"[sft] cached {len(train_x):,} train / {len(val_x):,} val conversations -> {cache_path}")
    return train_x, train_y, val_x, val_y


def lr_schedule(step: int, base_lr: float, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    prog = min(max(float(step - warmup) / float(max(max_steps - warmup, 1)), 0.0), 1.0)
    return base_lr * 0.1 + (base_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_sft(model, val_x: torch.Tensor, val_y: torch.Tensor, batch_size: int, device: str) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = min(32, len(val_x) // batch_size)
    for i in range(n_batches):
        x = val_x[i * batch_size : (i + 1) * batch_size].long().to(device, non_blocking=True)
        y = val_y[i * batch_size : (i + 1) * batch_size].long().to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total_loss += float(loss.item())
    model.train()
    return total_loss / max(n_batches, 1)


def main() -> None:
    p = argparse.ArgumentParser(description="MattGPT-138M Multi-Turn Chat SFT")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--base-ckpt", type=str, required=True, help="Path to mattgpt_138m_base.c.ckpt")
    p.add_argument("--tok", type=str, required=True, help="Path to mattgpt_32k.bpe")
    p.add_argument("--out-name", type=str, default="mattgpt_138m_sft.c.ckpt")
    p.add_argument("--max-examples", type=int, default=120_000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4, help="32*4 = 128 conversations/step")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    device = "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer(args.tok)
    print(
        f"[sft] tokenizer: V={tok.vocab_size} eot={tok.eot_id} "
        f"sys={tok.sys_id} user={tok.user_id} asst={tok.asst_id}"
    )

    model, meta = load_mgpt_checkpoint(args.base_ckpt, device=device)
    model.cfg.dropout = args.dropout
    for blk in model.blocks:
        blk.cfg.dropout = args.dropout
    print(
        f"[sft] loaded base checkpoint {args.base_ckpt} "
        f"(arch={model.cfg.arch}, params={model.num_parameters():,}, base_val={meta['best_val_loss']:.4f})"
    )

    train_x, train_y, val_x, val_y = build_or_load_sft_cache(
        out_dir, tok, model.cfg.context_length, args.max_examples
    )

    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = len(train_x) // eff_bs
    max_steps = max(1, steps_per_epoch * args.epochs)
    warmup = max(10, max_steps // 20)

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

    compiled_model = model if args.no_compile else torch.compile(model)
    sft_ckpt_path = out_dir / args.out_name
    sft_best_path = out_dir / (args.out_name + ".best")
    best_val = float("inf")
    tokens_seen = 0
    t_start = time.time()

    print(
        f"[sft] epochs={args.epochs} | steps={max_steps} ({eff_bs} convs/step) | "
        f"lr={args.lr:.1e} | dropout={args.dropout}"
    )

    g_step = 0
    for ep in range(args.epochs):
        perm = torch.randperm(len(train_x))
        for s in range(steps_per_epoch):
            lr = lr_schedule(g_step, args.lr, warmup, max_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            base_idx = s * eff_bs
            for a in range(args.grad_accum):
                idx = perm[base_idx + a * args.batch_size : base_idx + (a + 1) * args.batch_size]
                x = train_x[idx].long().to(device, non_blocking=True)
                y = train_y[idx].long().to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = compiled_model(x, y)
                    (loss / args.grad_accum).backward()
                loss_accum += float(loss.detach().item()) / args.grad_accum
                tokens_seen += int((y != -100).sum().item())

            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()
            g_step += 1

            if g_step == 1 or g_step % args.log_every == 0 or g_step == max_steps:
                elapsed = time.time() - t_start
                print(
                    f"[sft] step={g_step:4d}/{max_steps} (ep={ep+1}) loss={loss_accum:.4f} "
                    f"ppl={math.exp(min(loss_accum, 20)):.2f} lr={lr:.2e} gnorm={gnorm:.3f} elapsed={elapsed/60:.1f}m",
                    flush=True,
                )

            if g_step % args.val_every == 0 or g_step == max_steps:
                vloss = evaluate_sft(compiled_model, val_x, val_y, args.batch_size, device)
                is_best = vloss < best_val
                if is_best:
                    best_val = vloss
                    export_mgpt_checkpoint(model, str(sft_best_path), g_step, tokens_seen, best_val)
                print(
                    f"[val] step={g_step:4d} val_loss={vloss:.4f} val_ppl={math.exp(min(vloss, 20)):.2f} "
                    f"{'*BEST*' if is_best else ''}",
                    flush=True,
                )

                # Print a quick live chat sample using exact C chat-token format
                test_q = "Explain how a refrigerator keeps food cold in simple terms."
                pids = torch.tensor(
                    [format_chat_prompt_ids(tok, test_q, DEFAULT_SYS_PROMPT, is_first_turn=True)],
                    dtype=torch.long,
                    device=device,
                )
                gen = model.generate(pids, max_new_tokens=150, temperature=0.7, top_k=40, top_p=0.9, eot_id=tok.eot_id)
                ans = tok.decode(gen[0, pids.size(1) :].tolist()).replace("<|endoftext|>", "")
                print(f"\n[chat sample] Q: {test_q}\nA: {ans}\n", flush=True)
                model.train()

    export_mgpt_checkpoint(model, str(sft_ckpt_path), g_step, tokens_seen, best_val)
    print(f"[sft] done in {(time.time()-t_start)/60:.1f}m -> {sft_ckpt_path} (best_val={best_val:.4f})")
    tok.close()


if __name__ == "__main__":
    main()
