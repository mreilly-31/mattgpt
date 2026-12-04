"""
MattGPT-138M Direct Preference Optimization (DPO) on UltraFeedback (Colab A100 / H100 / L4)

Loads mattgpt_138m_sft.c.ckpt, runs 1 epoch of DPO (beta=0.1 + 0.05 NLL anchor on
chosen responses) over HuggingFaceH4/ultrafeedback_binarized using exact v2 chat tokens,
and exports the final mattgpt_138m_chat.c.ckpt ready for local c/mattgpt --chat.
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mattgpt_model import (
    BPETokenizer,
    export_mgpt_checkpoint,
    load_mgpt_checkpoint,
)
from train_sft import DEFAULT_SYS_PROMPT, format_chat_prompt_ids


def _encode_messages_final_turn(
    tok: BPETokenizer,
    messages: List[dict],
    ctx: int,
    fallback_sys: str,
) -> Tuple[np.ndarray, np.ndarray] | None:
    """
    Encode a conversation (chosen or rejected) where ONLY the final assistant turn
    is unmasked for DPO log-prob scoring.
    """
    if not messages or len(messages) < 2:
        return None
    if messages[-1].get("role") != "assistant":
        return None
    final_reply = (messages[-1].get("content") or "").strip()
    if not final_reply:
        return None

    use_v2_chat = (tok.user_id >= 0 and tok.asst_id >= 0 and tok.eot_id >= 0)
    seq: List[int] = []
    mask: List[bool] = []

    sys_text = ""
    i = 0
    n_prefix = len(messages) - 1
    while i < n_prefix and messages[i].get("role", "") == "system":
        c = (messages[i].get("content") or "").strip()
        if c and not sys_text:
            sys_text = c
        i += 1

    if use_v2_chat and tok.sys_id >= 0:
        chosen_sys = sys_text if sys_text else fallback_sys
        if chosen_sys:
            s_ids = [tok.sys_id] + tok.encode(chosen_sys).tolist() + [tok.eot_id]
            if len(s_ids) < ctx // 2:
                seq.extend(s_ids)
                mask.extend([False] * len(s_ids))

    turn = 0
    # Encode all turns up to and including the final user message
    while i < n_prefix:
        role = messages[i].get("role", "")
        content = (messages[i].get("content") or "").strip()
        if role == "user" and content:
            if use_v2_chat:
                p_ids = [tok.user_id] + tok.encode(content).tolist() + [tok.eot_id, tok.asst_id]
            else:
                prefix = f"{'' if turn == 0 else chr(10)}User: {content}\nAssistant:\n"
                p_ids = tok.encode(prefix).tolist()
            seq.extend(p_ids)
            mask.extend([False] * len(p_ids))
            turn += 1
            # If there is an earlier assistant turn before the final turn, append it (masked)
            if i + 1 < n_prefix and messages[i + 1].get("role") == "assistant":
                prev_reply = (messages[i + 1].get("content") or "").strip()
                if prev_reply:
                    r_ids = tok.encode(prev_reply).tolist() + [tok.eot_id]
                    seq.extend(r_ids)
                    mask.extend([False] * len(r_ids))
                i += 2
                continue
        i += 1

    if turn == 0:
        return None

    r_ids = tok.encode(final_reply).tolist() + [tok.eot_id]
    if len(r_ids) < 4 or len(seq) + len(r_ids) > ctx + 1:
        return None

    seq.extend(r_ids)
    mask.extend([True] * len(r_ids))

    inp = np.full(ctx, tok.eot_id, dtype=np.int32)
    tgt = np.full(ctx, -100, dtype=np.int32)
    L = len(seq) - 1
    inp[:L] = seq[:-1]
    for pos in range(L):
        if mask[pos + 1]:
            tgt[pos] = seq[pos + 1]
    return inp, tgt


def encode_dpo_pair(
    tok: BPETokenizer,
    chosen_msgs: List[dict],
    rejected_msgs: List[dict],
    ctx: int,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if not chosen_msgs or not rejected_msgs:
        return None
    c_last = (chosen_msgs[-1].get("content") or "").strip()
    r_last = (rejected_msgs[-1].get("content") or "").strip()
    if not c_last or not r_last or c_last == r_last:
        return None

    # Use the exact same fallback system prompt choice for both chosen and rejected
    fallback_sys = DEFAULT_SYS_PROMPT if rng.random() < 0.8 else ""
    c_enc = _encode_messages_final_turn(tok, chosen_msgs, ctx, fallback_sys)
    if c_enc is None:
        return None
    r_enc = _encode_messages_final_turn(tok, rejected_msgs, ctx, fallback_sys)
    if r_enc is None:
        return None
    return c_enc[0], c_enc[1], r_enc[0], r_enc[1]


def build_or_load_dpo_cache(
    out_dir: Path,
    tok: BPETokenizer,
    ctx: int,
    max_examples: int,
    val_examples: int = 1000,
) -> dict[str, torch.Tensor]:
    tag = "chatv2" if tok.user_id >= 0 else "v1"
    cache_path = out_dir / f"ultrafeedback_dpo_{tag}_v{tok.vocab_size}_ctx{ctx}.pt"
    if cache_path.exists():
        print(f"[dpo] loading cached DPO dataset: {cache_path}")
        return torch.load(str(cache_path), map_location="cpu", weights_only=True)

    from datasets import load_dataset

    print(f"[dpo] streaming & encoding HuggingFaceH4/ultrafeedback_binarized (format={tag}, ctx={ctx})...")
    rng = random.Random(42)

    def collect(split: str, cap: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cx_l, cy_l, rx_l, ry_l = [], [], [], []
        ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=split, streaming=True)
        for row in ds:
            pair = encode_dpo_pair(tok, row.get("chosen"), row.get("rejected"), ctx, rng)
            if pair is None:
                continue
            cx_l.append(pair[0])
            cy_l.append(pair[1])
            rx_l.append(pair[2])
            ry_l.append(pair[3])
            if len(cx_l) >= cap:
                break
        return (
            torch.from_numpy(np.stack(cx_l)),
            torch.from_numpy(np.stack(cy_l)),
            torch.from_numpy(np.stack(rx_l)),
            torch.from_numpy(np.stack(ry_l)),
        )

    tr_cx, tr_cy, tr_rx, tr_ry = collect("train_prefs", max_examples)
    va_cx, va_cy, va_rx, va_ry = collect("test_prefs", val_examples)
    data = {
        "train_cx": tr_cx, "train_cy": tr_cy, "train_rx": tr_rx, "train_ry": tr_ry,
        "val_cx": va_cx, "val_cy": va_cy, "val_rx": va_rx, "val_ry": va_ry,
    }
    torch.save(data, str(cache_path))
    print(f"[dpo] cached {len(tr_cx):,} train / {len(va_cx):,} val preference pairs -> {cache_path}")
    return data


def compute_sequence_logps(
    model,
    cx: torch.Tensor,
    cy: torch.Tensor,
    rx: torch.Tensor,
    ry: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run one concatenated forward pass on [chosen; rejected] and return:
      (chosen_logp [B], rejected_logp [B], chosen_mean_nll scalar)
    """
    B, T = cx.shape
    x = torch.cat([cx, rx], dim=0)
    y = torch.cat([cy, ry], dim=0)
    logits, _ = model(x)
    per_tok_nll = F.cross_entropy(
        logits.float().view(-1, logits.size(-1)),
        y.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(2 * B, T)
    seq_logp = -per_tok_nll.sum(dim=-1)
    c_logp, r_logp = seq_logp[:B], seq_logp[B:]
    c_nll_mean = per_tok_nll[:B].sum() / (cy != -100).sum().clamp_min(1)
    return c_logp, r_logp, c_nll_mean


def lr_schedule(step: int, base_lr: float, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    prog = min(max(float(step - warmup) / float(max(max_steps - warmup, 1)), 0.0), 1.0)
    return base_lr * 0.1 + (base_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_dpo(
    policy,
    ref_model,
    data: dict[str, torch.Tensor],
    batch_size: int,
    beta: float,
    sft_weight: float,
    device: str,
) -> Tuple[float, float, float]:
    policy.eval()
    val_cx, val_cy = data["val_cx"], data["val_cy"]
    val_rx, val_ry = data["val_rx"], data["val_ry"]
    n_batches = min(40, len(val_cx) // batch_size)
    tot_loss = 0.0
    tot_acc = 0.0
    tot_margin = 0.0

    for i in range(n_batches):
        sl = slice(i * batch_size, (i + 1) * batch_size)
        cx = val_cx[sl].long().to(device, non_blocking=True)
        cy = val_cy[sl].long().to(device, non_blocking=True)
        rx = val_rx[sl].long().to(device, non_blocking=True)
        ry = val_ry[sl].long().to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            pi_c, pi_r, c_nll = compute_sequence_logps(policy, cx, cy, rx, ry)
            ref_c, ref_r, _ = compute_sequence_logps(ref_model, cx, cy, rx, ry)
        chosen_r = beta * (pi_c - ref_c)
        rejected_r = beta * (pi_r - ref_r)
        margin = chosen_r - rejected_r
        loss = -F.logsigmoid(margin).mean() + sft_weight * c_nll
        tot_loss += float(loss.item())
        tot_acc += float((margin > 0).float().mean().item())
        tot_margin += float(margin.mean().item())

    policy.train()
    denom = max(n_batches, 1)
    return tot_loss / denom, tot_acc / denom, tot_margin / denom


def main() -> None:
    p = argparse.ArgumentParser(description="MattGPT-138M Post-SFT DPO on UltraFeedback")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sft-ckpt", type=str, required=True, help="Path to mattgpt_138m_sft.c.ckpt")
    p.add_argument("--tok", type=str, required=True, help="Path to mattgpt_32k.bpe")
    p.add_argument("--out-name", type=str, default="mattgpt_138m_chat.c.ckpt")
    p.add_argument("--max-examples", type=int, default=40_000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8, help="Preference pairs per microbatch (2x seqs)")
    p.add_argument("--grad-accum", type=int, default=8, help="8*8 = 64 preference pairs/step")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--sft-weight", type=float, default=0.05, help="NLL anchor weight on chosen answers")
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--val-every", type=int, default=100)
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

    policy, meta = load_mgpt_checkpoint(args.sft_ckpt, device=device)
    policy.cfg.dropout = 0.0
    for blk in policy.blocks:
        blk.cfg.dropout = 0.0

    ref_model, _ = load_mgpt_checkpoint(args.sft_ckpt, device=device)
    ref_model.cfg.dropout = 0.0
    for blk in ref_model.blocks:
        blk.cfg.dropout = 0.0
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    print(
        f"[dpo] loaded SFT checkpoint {args.sft_ckpt} "
        f"(arch={policy.cfg.arch}, params={policy.num_parameters():,}, sft_val={meta['best_val_loss']:.4f})"
    )

    data = build_or_load_dpo_cache(out_dir, tok, policy.cfg.context_length, args.max_examples)
    n_train = len(data["train_cx"])

    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, n_train // eff_bs)
    max_steps = steps_per_epoch * args.epochs
    warmup = max(10, max_steps // 10)

    decay_params = [param for param in policy.parameters() if param.ndim >= 2]
    nodecay_params = [param for param in policy.parameters() if param.ndim < 2]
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

    compiled_policy = policy if args.no_compile else torch.compile(policy)
    compiled_ref = ref_model if args.no_compile else torch.compile(ref_model)

    chat_ckpt_path = out_dir / args.out_name
    chat_best_path = out_dir / (args.out_name + ".best")
    best_val = float("inf")
    pairs_seen = 0
    t_start = time.time()

    print(
        f"[dpo] epochs={args.epochs} | steps={max_steps} ({eff_bs} pairs/step) | "
        f"lr={args.lr:.1e} | beta={args.beta} | sft_weight={args.sft_weight}"
    )

    # Baseline eval before step 1
    vloss0, vacc0, vmargin0 = evaluate_dpo(
        compiled_policy, compiled_ref, data, args.batch_size, args.beta, args.sft_weight, device
    )
    print(f"[val] step=   0 val_loss={vloss0:.4f} reward_acc={vacc0*100:.1f}% margin={vmargin0:+.3f}", flush=True)

    g_step = 0
    for ep in range(args.epochs):
        perm = torch.randperm(n_train)
        for s in range(steps_per_epoch):
            lr = lr_schedule(g_step, args.lr, warmup, max_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            acc_acc = 0.0
            margin_acc = 0.0
            base_idx = s * eff_bs

            for a in range(args.grad_accum):
                idx = perm[base_idx + a * args.batch_size : base_idx + (a + 1) * args.batch_size]
                cx = data["train_cx"][idx].long().to(device, non_blocking=True)
                cy = data["train_cy"][idx].long().to(device, non_blocking=True)
                rx = data["train_rx"][idx].long().to(device, non_blocking=True)
                ry = data["train_ry"][idx].long().to(device, non_blocking=True)

                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        ref_c, ref_r, _ = compute_sequence_logps(compiled_ref, cx, cy, rx, ry)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pi_c, pi_r, c_nll = compute_sequence_logps(compiled_policy, cx, cy, rx, ry)
                    margin = args.beta * ((pi_c - ref_c) - (pi_r - ref_r))
                    dpo_loss = -F.logsigmoid(margin).mean()
                    loss = dpo_loss + args.sft_weight * c_nll
                    (loss / args.grad_accum).backward()

                loss_acc += float(loss.detach().item()) / args.grad_accum
                acc_acc += float((margin.detach() > 0).float().mean().item()) / args.grad_accum
                margin_acc += float(margin.detach().mean().item()) / args.grad_accum
                pairs_seen += len(idx)

            gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
            optimizer.step()
            g_step += 1

            if g_step == 1 or g_step % args.log_every == 0 or g_step == max_steps:
                elapsed = time.time() - t_start
                print(
                    f"[dpo] step={g_step:4d}/{max_steps} (ep={ep+1}) loss={loss_acc:.4f} "
                    f"acc={acc_acc*100:.1f}% margin={margin_acc:+.3f} lr={lr:.2e} "
                    f"gnorm={gnorm:.3f} elapsed={elapsed/60:.1f}m",
                    flush=True,
                )

            if g_step % args.val_every == 0 or g_step == max_steps:
                vloss, vacc, vmargin = evaluate_dpo(
                    compiled_policy, compiled_ref, data, args.batch_size, args.beta, args.sft_weight, device
                )
                is_best = vloss < best_val
                if is_best:
                    best_val = vloss
                    export_mgpt_checkpoint(policy, str(chat_best_path), g_step, pairs_seen, best_val)
                print(
                    f"[val] step={g_step:4d} val_loss={vloss:.4f} reward_acc={vacc*100:.1f}% "
                    f"margin={vmargin:+.3f} {'*BEST*' if is_best else ''}",
                    flush=True,
                )

                test_q = "Give me three practical tips for getting better sleep."
                pids = torch.tensor(
                    [format_chat_prompt_ids(tok, test_q, DEFAULT_SYS_PROMPT, is_first_turn=True)],
                    dtype=torch.long,
                    device=device,
                )
                gen = policy.generate(pids, max_new_tokens=150, temperature=0.7, top_k=40, top_p=0.9, eot_id=tok.eot_id)
                ans = tok.decode(gen[0, pids.size(1) :].tolist()).replace("<|endoftext|>", "")
                print(f"\n[dpo sample] Q: {test_q}\nA: {ans}\n", flush=True)
                policy.train()

    export_mgpt_checkpoint(policy, str(chat_ckpt_path), g_step, pairs_seen, best_val)
    print(f"[dpo] done in {(time.time()-t_start)/60:.1f}m -> {chat_ckpt_path} (best_val={best_val:.4f})")
    tok.close()


if __name__ == "__main__":
    main()
