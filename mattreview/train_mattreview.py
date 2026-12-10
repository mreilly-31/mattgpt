"""
MattReview-14B Trainer (Unsloth + TRL: SFT -> Verifiable GRPO RL -> Eval -> GGUF Export)

Specializes unsloth/Qwen3-14B-unsloth-bnb-4bit into a ruthlessly high-signal
TypeScript / JavaScript / React + SQL code reviewer that runs locally on Apple M4 Pro.

Stages:
  --stage eval   : Benchmark stock base model OR trained LoRA on held-out eval.jsonl
  --stage sft    : Stage 1 LoRA SFT (assistant-only loss) -> <out-dir>/lora_sft
  --stage grpo   : Stage 2 Verifiable GRPO RL -> <out-dir>/lora_grpo
  --stage export : Merge & export Q4_K_M GGUF (Ollama / llama.cpp) -> <out-dir>/gguf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, List

# Unsloth MUST be imported before trl/transformers/peft so its patches apply!
from unsloth import FastLanguageModel  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import (  # noqa: E402
    compute_review_reward,
    parse_review_response,
    validate_review_schema,
)

DEFAULT_BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_model_and_tokenizer(
    model_name_or_path: str,
    max_seq_len: int = 3072,
    for_training: bool = True,
    lora_rank: int = 32,
    fast_inference: bool = False,
):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name_or_path,
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        fast_inference=fast_inference,
        gpu_memory_utilization=0.75 if fast_inference else 0.85,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if for_training and not hasattr(model, "peft_config"):
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_rank,
            target_modules=LORA_TARGETS,
            lora_alpha=lora_rank,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
    return model, tokenizer


# ---------------------------------------------------------------------------
# Stage 1: Assistant-Masked LoRA SFT
# ---------------------------------------------------------------------------


def run_sft(args: argparse.Namespace) -> None:
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    out_dir = Path(args.out_dir)
    sft_rows = load_jsonl(out_dir / "train_sft.jsonl")
    if args.max_samples > 0:
        sft_rows = sft_rows[: args.max_samples]

    model, tokenizer = load_model_and_tokenizer(
        args.base_model,
        max_seq_len=args.max_seq_len,
        for_training=True,
        lora_rank=args.lora_rank,
    )

    def format_row(row: dict) -> dict:
        text = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = Dataset.from_list([format_row(r) for r in sft_rows])
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bs = 4 if vram_gb >= 36 else 2
    accum = max(1, 16 // bs)  # 16 effective examples/step

    save_dir = out_dir / "lora_sft"
    print(f"[sft] model={args.base_model} | n={len(ds)} | VRAM={vram_gb:.1f}GB -> bs={bs}, accum={accum}", flush=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq_len,
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=accum,
            warmup_ratio=0.06,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            logging_steps=10,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=2,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=str(out_dir / "sft_runs"),
            report_to="none",
        ),
    )

    # Mask user prompt tokens so SFT trains strictly on the assistant's <think>+JSON review
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    t0 = time.time()
    trainer.train()
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"[sft] DONE in {(time.time()-t0)/60:.1f}m -> {save_dir}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Verifiable GRPO RL (Precision + Bug Recall + Line Grounding)
# ---------------------------------------------------------------------------


def _completion_text(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict):
        return str(c[0].get("content", ""))
    return str(c)


def make_grpo_reward_funcs():
    def _eval_batch(completions, ground_truth, key: str) -> List[float]:
        scores: List[float] = []
        for comp, gt in zip(completions, ground_truth):
            res = compute_review_reward(_completion_text(comp), gt)
            scores.append(float(res[key]))
        return scores

    def reward_format(completions, ground_truth, **kwargs) -> List[float]:
        return _eval_batch(completions, ground_truth, "format")

    def reward_verdict(completions, ground_truth, **kwargs) -> List[float]:
        return _eval_batch(completions, ground_truth, "verdict")

    def reward_grounding(completions, ground_truth, **kwargs) -> List[float]:
        return _eval_batch(completions, ground_truth, "grounding")

    def reward_semantic(completions, ground_truth, **kwargs) -> List[float]:
        return _eval_batch(completions, ground_truth, "semantic")

    return [reward_format, reward_verdict, reward_grounding, reward_semantic]


def run_grpo(args: argparse.Namespace) -> None:
    from trl import GRPOConfig, GRPOTrainer

    out_dir = Path(args.out_dir)
    sft_dir = out_dir / "lora_sft"
    start_model = str(sft_dir) if sft_dir.exists() else args.base_model

    grpo_rows = load_jsonl(out_dir / "train_grpo.jsonl")
    if args.max_samples > 0:
        grpo_rows = grpo_rows[: args.max_samples]

    model, tokenizer = load_model_and_tokenizer(
        start_model,
        max_seq_len=args.max_seq_len,
        for_training=True,
        lora_rank=args.lora_rank,
        fast_inference=False,
    )

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    num_gens = 6 if vram_gb >= 36 else 4
    grad_accum = 4 if vram_gb >= 36 else 8

    # Format prompts for TRL GRPOTrainer
    formatted = []
    for r in grpo_rows:
        prompt_str = tokenizer.apply_chat_template(
            r["prompt"],
            tokenize=False,
            add_generation_prompt=True,
        )
        formatted.append({
            "prompt": prompt_str,
            "ground_truth": r["ground_truth"],
        })
    ds = Dataset.from_list(formatted)

    save_dir = out_dir / "lora_grpo"
    print(
        f"[grpo] init={start_model} | n={len(ds)} | VRAM={vram_gb:.1f}GB -> "
        f"num_generations={num_gens}, grad_accum={grad_accum}, max_steps={args.grpo_steps}",
        flush=True,
    )

    grpo_args = GRPOConfig(
        output_dir=str(out_dir / "grpo_runs"),
        learning_rate=args.grpo_lr,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.05,
        warmup_ratio=0.08,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_gens,
        max_prompt_length=args.max_seq_len - 640,
        max_completion_length=640,
        max_steps=args.grpo_steps,
        save_steps=50,
        save_total_limit=2,
        logging_steps=5,
        max_grad_norm=0.5,
        beta=0.04,
        seed=42,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=make_grpo_reward_funcs(),
        args=grpo_args,
        train_dataset=ds,
    )

    t0 = time.time()
    trainer.train()
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"[grpo] DONE in {(time.time()-t0)/60:.1f}m -> {save_dir}", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Before vs. After Benchmark Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    eval_rows = load_jsonl(out_dir / "eval.jsonl")
    if args.max_samples > 0:
        eval_rows = eval_rows[: args.max_samples]

    model_path = args.eval_model or args.base_model
    label = args.eval_label or Path(model_path).name

    model, tokenizer = load_model_and_tokenizer(
        model_path,
        max_seq_len=args.max_seq_len,
        for_training=False,
    )
    FastLanguageModel.for_inference(model)

    tp = fp = tn = fn = 0
    schema_valid = 0
    localized_hits = 0
    total_bugs = 0
    rewards: List[float] = []
    sample_logs = []

    print(f"[eval:{label}] running {len(eval_rows)} held-out TS/JS/React + SQL diffs...", flush=True)
    t0 = time.time()
    for idx, row in enumerate(eval_rows):
        prompt_text = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=args.max_seq_len - 640).to("cuda")
        out_ids = model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        comp = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        gt = row["ground_truth"]
        rew = compute_review_reward(comp, gt)
        rewards.append(rew["total"])

        parsed, _ = parse_review_response(comp)
        ok_schema = bool(parsed and validate_review_schema(parsed))
        if ok_schema:
            schema_valid += 1

        pred_bug = bool(parsed and parsed.get("verdict") == "REQUEST_CHANGES" and parsed.get("findings"))
        gt_bug = bool(gt["has_bug"])
        if gt_bug:
            total_bugs += 1
            if pred_bug:
                tp += 1
                if rew["grounding"] >= 1.0:
                    localized_hits += 1
            else:
                fn += 1
        else:
            if pred_bug:
                fp += 1
            else:
                tn += 1

        if idx < 4:
            sample_logs.append({"source": row["source"], "gt_bug": gt_bug, "reward": rew, "output": comp[:400]})
        if (idx + 1) % 20 == 0 or idx + 1 == len(eval_rows):
            print(f"  [{idx+1:3d}/{len(eval_rows)}] TP={tp} FP={fp} TN={tn} FN={fn} avg_R={sum(rewards)/len(rewards):.2f}", flush=True)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    lgtm_acc = tn / max(1, tn + fp)
    loc_acc = localized_hits / max(1, total_bugs)

    summary = {
        "label": label,
        "model": model_path,
        "n_eval": len(eval_rows),
        "bug_recall": round(rec * 100, 1),
        "bug_precision": round(prec * 100, 1),
        "clean_lgtm_acc": round(lgtm_acc * 100, 1),
        "f1": round(f1 * 100, 1),
        "line_localization": round(loc_acc * 100, 1),
        "schema_valid": round(schema_valid / max(1, len(eval_rows)) * 100, 1),
        "mean_grpo_reward": round(sum(rewards) / max(1, len(rewards)), 3),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "samples": sample_logs,
    }
    out_file = out_dir / f"eval_{label.replace('/', '_')}.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 62)
    print(f"SCORECARD [{label}] ({len(eval_rows)} diffs, {summary['elapsed_min']}m)")
    print(f"  Bug Recall (caught real bugs)     : {summary['bug_recall']:5.1f}%  (TP={tp}, FN={fn})")
    print(f"  Clean-Diff LGTM Accuracy (no spam): {summary['clean_lgtm_acc']:5.1f}%  (TN={tn}, FP={fp})")
    print(f"  Bug Precision                     : {summary['bug_precision']:5.1f}%")
    print(f"  Overall F1 Score                  : {summary['f1']:5.1f}%")
    print(f"  Exact Line Localization (±5 lines): {summary['line_localization']:5.1f}%")
    print(f"  Valid JSON Schema                 : {summary['schema_valid']:5.1f}%")
    print(f"  Mean Verifiable GRPO Reward       : {summary['mean_grpo_reward']:+.3f}")
    print("=" * 62, flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Export GGUF (Q4_K_M / Q8_0) for Local Mac Ollama / llama.cpp
# ---------------------------------------------------------------------------


def run_export(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    grpo_dir = out_dir / "lora_grpo"
    sft_dir = out_dir / "lora_sft"
    src = str(grpo_dir) if grpo_dir.exists() else str(sft_dir)
    if not Path(src).exists():
        raise FileNotFoundError(f"No trained LoRA found in {out_dir}")

    print(f"[export] loading {src} and exporting GGUF ({args.quant})...", flush=True)
    model, tokenizer = load_model_and_tokenizer(src, max_seq_len=args.max_seq_len, for_training=False)

    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(
        str(gguf_dir),
        tokenizer,
        quantization_method=args.quant,
    )
    print(f"[export] DONE! GGUF saved to {gguf_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="MattReview-14B Unsloth SFT + GRPO Trainer")
    p.add_argument("--stage", choices=["sft", "grpo", "eval", "export"], required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    p.add_argument("--max-seq-len", type=int, default=3072)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--grpo-steps", type=int, default=250)
    p.add_argument("--grpo-lr", type=float, default=5e-6)
    p.add_argument("--max-samples", type=int, default=0, help="0 = use full split")
    p.add_argument("--eval-model", type=str, default="", help="Override checkpoint path for --stage eval")
    p.add_argument("--eval-label", type=str, default="", help="Label for eval output JSON")
    p.add_argument("--quant", type=str, default="q4_k_m", help="GGUF quant (q4_k_m, q8_0)")
    args = p.parse_args()

    if args.stage == "sft":
        run_sft(args)
    elif args.stage == "grpo":
        run_grpo(args)
    elif args.stage == "eval":
        run_eval(args)
    elif args.stage == "export":
        run_export(args)


if __name__ == "__main__":
    main()
