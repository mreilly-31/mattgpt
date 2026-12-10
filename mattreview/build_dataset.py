"""
Build Curated TS / JS / React + SQL Code-Review Dataset for MattReview-14B (SFT + GRPO + Eval).

Combines 4 verified ungated sources into balanced ~50% REQUEST_CHANGES / ~50% LGTM splits:
  1. ronantakizawa/github-codereview  (real GitHub PR diffs & high-quality human comments + clean negatives)
  2. yannelli/js-ts-code-review-decisions (audited TS/JS/React substantive flaws + clean snippets)
  3. bigcode/commitpackft (sql, jsx, typescript, javascript bug-fix commits -> buggy & clean diffs)
  4. gold_cases.py (curated TS/React/SQL production bugs & clean diffs)

Outputs:
  <out-dir>/train_sft.jsonl
  <out-dir>/train_grpo.jsonl
  <out-dir>/eval.jsonl
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gold_cases import GOLD_CASES
from schema import (
    SYSTEM_PROMPT,
    _tokenize_keywords,
    add_line_numbers_to_diff,
    format_user_prompt,
)

# Substantive flaws only (exclude petty style/naming/comment nitpicks!)
SUBSTANTIVE_FLAGS = {
    "error_handling_problem": ("high", "bug"),
    "type_safety_hole": ("medium", "typescript"),
    "unsafe_input": ("high", "security"),
    "dead_code": ("low", "bug"),
    "duplicated_logic": ("low", "performance"),
}

BUG_SUBJECT_RE = re.compile(
    r"\b(fix|bug|null|undefined|crash|leak|race|inject|xss|sql|where|join|overflow|broken|error|fail|prevent|missing|incorrect|wrong|invalid|edge|deadlock|async|await|hook|effect|state)\b",
    re.IGNORECASE,
)


def _infer_category(lang: str, text: str) -> str:
    low = (lang + " " + text).lower()
    if any(k in low for k in ("xss", "inject", "csrf", "sanitize", "auth", "secret", "password", "token")):
        return "security"
    if any(k in low for k in ("sql", "select ", "delete ", "insert ", "update ", "join ", "where ", "index", "postgres", "mysql")):
        return "sql"
    if any(k in low for k in ("useeffect", "usestate", "usememo", "usecallback", "react", "render", "jsx", "tsx", "hook", "component")):
        return "react"
    if any(k in low for k in ("typescript", "type ", "interface", "nullable", "strict", "any", "as ")):
        return "typescript"
    if any(k in low for k in ("perf", "slow", "n+1", "memory", "leak", "cache", "loop", "debounce")):
        return "performance"
    return "bug"


def _make_sft_assistant_response(item: dict) -> str:
    if not item["has_bug"]:
        think = (
            "Checking the diff for correctness, type safety, React lifecycle/state issues, "
            "SQL pitfalls, and security vulnerabilities. The changes look sound with no material bugs or risks."
        )
        payload = {"verdict": "LGTM", "findings": []}
    else:
        finding = {
            "file": item["target_file"],
            "line": int(item["target_lines"][0]) if item["target_lines"] else 1,
            "severity": item.get("severity", "medium"),
            "category": item.get("category", "bug"),
            "title": item["title"][:100],
            "explanation": item["explanation"][:350],
            "suggestion": item["suggestion"][:300],
        }
        think = (
            f"Inspecting `{finding['file']}` around line {finding['line']}: "
            f"{finding['title']}. {finding['explanation']}"
        )
        payload = {"verdict": "REQUEST_CHANGES", "findings": [finding]}

    return f"<think>\n{think}\n</think>\n{json.dumps(payload, indent=2)}"


def _to_record(item: dict) -> dict:
    user_prompt = format_user_prompt(item["diff_text"], item["language"], item.get("pr_title", ""))
    assistant_resp = _make_sft_assistant_response(item)
    return {
        "source": item["source"],
        "language": item["language"],
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_resp},
        ],
        "ground_truth": {
            "has_bug": bool(item["has_bug"]),
            "target_file": item["target_file"],
            "target_lines": item["target_lines"],
            "keywords": item["keywords"][:12],
            "diff_text": item["diff_text"],
        },
    }


def collect_github_codereview(max_pos: int, max_neg: int) -> List[dict]:
    from datasets import load_dataset

    out: List[dict] = []
    pos_n, neg_n = 0, 0
    wanted_langs = {"typescript", "javascript", "tsx", "jsx", "sql", "plpgsql", "tsql"}

    ds = load_dataset("ronantakizawa/github-codereview", split="train", streaming=True)
    for row in ds:
        lang = (row.get("language") or "").strip()
        fpath = (row.get("file_path") or "").strip()
        ext = Path(fpath).suffix.lower()
        if lang.lower() not in wanted_langs and ext not in {".ts", ".tsx", ".js", ".jsx", ".sql"}:
            continue

        diff = (row.get("diff_context") or "").strip()
        if not diff or len(diff) < 60 or len(diff) > 3200:
            continue

        # Ensure file header exists for grounding
        if "+++ " not in diff:
            diff = f"--- a/{fpath}\n+++ b/{fpath}\n{diff}"
        numbered = add_line_numbers_to_diff(diff)

        is_neg = bool(row.get("is_negative", False))
        if is_neg:
            if neg_n >= max_neg:
                continue
            out.append({
                "source": "github-codereview",
                "language": lang or ext.lstrip(".").upper(),
                "pr_title": row.get("pr_title") or "",
                "diff_text": numbered,
                "has_bug": False,
                "target_file": fpath,
                "target_lines": [],
                "keywords": [],
            })
            neg_n += 1
        else:
            if pos_n >= max_pos:
                continue
            q = float(row.get("quality_score") or 0.0)
            comment = (row.get("reviewer_comment") or "").strip()
            ctype = (row.get("comment_type") or "").lower()
            if q < 0.58 or len(comment) < 35 or len(comment) > 450:
                continue
            if ctype in {"praise", "nitpick", "style"}:
                continue
            # Filter out conversational non-bug comments
            if any(w in comment.lower() for w in ("lgtm", "looks good", "thanks!", "nice!", "nit:")):
                continue

            cline = int(row.get("comment_line") or 1)
            # Parse actual hunk start to estimate new-file line anchor if comment_line is relative
            m = re.search(r"@@ -\d+(?:,\d+)? \+(\d+)", diff)
            hunk_start = int(m.group(1)) if m else 1
            anchor_line = cline if cline >= hunk_start else (hunk_start + max(0, cline - 1))

            cat = _infer_category(lang, comment + " " + fpath)
            first_sent = re.split(r"[.!?\n]", comment)[0].strip()
            title = first_sent[:80] if len(first_sent) >= 12 else f"Potential {cat} issue in {Path(fpath).name}"
            kw = sorted(_tokenize_keywords(comment))
            out.append({
                "source": "github-codereview",
                "language": lang or ext.lstrip(".").upper(),
                "pr_title": row.get("pr_title") or "",
                "diff_text": numbered,
                "has_bug": True,
                "target_file": fpath,
                "target_lines": [anchor_line],
                "severity": "high" if cat == "security" else "medium",
                "category": cat,
                "title": title,
                "explanation": comment,
                "suggestion": "Address the issue noted above directly in the changed block.",
                "keywords": kw,
            })
            pos_n += 1

        if pos_n >= max_pos and neg_n >= max_neg:
            break

    print(f"  [github-codereview] pos={pos_n} neg={neg_n}", flush=True)
    return out


def collect_js_ts_decisions(max_pos: int, max_neg: int) -> List[dict]:
    from datasets import load_dataset

    out: List[dict] = []
    pos_n, neg_n = 0, 0
    ds = load_dataset("yannelli/js-ts-code-review-decisions", split="train", streaming=True)
    for row in ds:
        code = (row.get("code") or "").strip()
        if not code or len(code) > 3200:
            continue
        lang_tag = (row.get("lang") or "ts").lower()
        ctx = (row.get("context") or "module").lower()
        ext = "tsx" if ("react" in ctx and lang_tag == "ts") else ("jsx" if "react" in ctx else lang_tag)
        slug = (row.get("task_slug") or "snippet")[:40]
        fpath = f"src/{slug}.{ext}"

        lines = code.splitlines()
        numbered = (
            f"--- a/{fpath}\n+++ b/{fpath}\n@@ -0,0 +1,{len(lines)} @@\n"
            + "\n".join(f"+{i + 1:4d} | {ln}" for i, ln in enumerate(lines))
        )

        findings = [
            f for f in (row.get("findings") or [])
            if f.get("audit_verdict") == "valid" and f.get("flag") in SUBSTANTIVE_FLAGS
        ]

        if findings and pos_n < max_pos:
            f0 = findings[0]
            sev, base_cat = SUBSTANTIVE_FLAGS[f0["flag"]]
            expl = (f0.get("explanation") or "").strip()
            cat = "react" if ("react" in ctx and base_cat == "bug") else base_cat
            start_ln = int(f0.get("start_line") or 1)
            end_ln = int(f0.get("end_line") or start_ln)
            t_lines = list(range(start_ln, min(end_ln + 1, start_ln + 6)))
            out.append({
                "source": "js-ts-decisions",
                "language": f"{lang_tag.upper()} ({ctx})",
                "pr_title": row.get("description") or "",
                "diff_text": numbered,
                "has_bug": True,
                "target_file": fpath,
                "target_lines": t_lines,
                "severity": sev,
                "category": cat,
                "title": f0["flag"].replace("_", " ").capitalize() + f" in {Path(fpath).name}",
                "explanation": expl,
                "suggestion": f"Fix the {f0['flag'].replace('_', ' ')} around line {start_ln}.",
                "keywords": sorted(_tokenize_keywords(expl + " " + (f0.get("excerpt") or ""))),
            })
            pos_n += 1
        elif not findings and int(row.get("quality") or 0) >= 4 and neg_n < max_neg:
            # No substantive bug flags -> clean LGTM example!
            out.append({
                "source": "js-ts-decisions",
                "language": f"{lang_tag.upper()} ({ctx})",
                "pr_title": row.get("description") or "",
                "diff_text": numbered,
                "has_bug": False,
                "target_file": fpath,
                "target_lines": [],
                "keywords": [],
            })
            neg_n += 1

        if pos_n >= max_pos and neg_n >= max_neg:
            break

    print(f"  [js-ts-decisions]   pos={pos_n} neg={neg_n}", flush=True)
    return out


def collect_commitpack_lang(lang_key: str, lang_label: str, max_pos: int, max_neg: int) -> List[dict]:
    """Stream bigcode/commitpackft/{sql,jsx,typescript,javascript} for real bug-fix diffs."""
    from datasets import load_dataset

    out: List[dict] = []
    pos_n, neg_n = 0, 0
    url = f"https://huggingface.co/datasets/bigcode/commitpackft/resolve/main/data/{lang_key}/data.jsonl"
    ds = load_dataset("json", data_files=url, split="train", streaming=True)

    for row in ds:
        old_c = (row.get("old_contents") or "").replace("\r", "")
        new_c = (row.get("new_contents") or "").replace("\r", "")
        subj = (row.get("subject") or "").strip()
        fpath = (row.get("new_file") or row.get("old_file") or f"file.{lang_key}").strip()
        if not old_c or not new_c or old_c == new_c:
            continue
        if len(old_c) > 2600 or len(new_c) > 2600 or len(old_c) < 40:
            continue

        old_lines = old_c.splitlines()
        new_lines = new_c.splitlines()
        if len(old_lines) > 75 or len(new_lines) > 75:
            continue

        # Find exact lines that changed between old (buggy) and new (fixed)
        sm = difflib.SequenceMatcher(None, old_lines, new_lines)
        bug_lines: List[int] = []
        fix_snippet_lines: List[str] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                bug_lines.extend(range(i1 + 1, max(i1 + 2, i2 + 1)))
                fix_snippet_lines.extend(new_lines[j1:j2])
        if not bug_lines or len(bug_lines) > 15:
            continue

        is_bugfix = bool(BUG_SUBJECT_RE.search(subj))
        if is_bugfix and pos_n < max_pos:
            # Show the buggy file as an added diff; ground truth = the real commit fix!
            numbered = (
                f"--- a/{fpath}\n+++ b/{fpath}\n@@ -0,0 +1,{len(old_lines)} @@\n"
                + "\n".join(f"+{i + 1:4d} | {ln}" for i, ln in enumerate(old_lines))
            )
            fix_preview = " ".join(ln.strip() for ln in fix_snippet_lines[:3])[:220]
            cat = "sql" if lang_key == "sql" else _infer_category(lang_label, subj + " " + fpath)
            out.append({
                "source": f"commitpack-{lang_key}",
                "language": lang_label,
                "pr_title": f"Review changes in {Path(fpath).name}",
                "diff_text": numbered,
                "has_bug": True,
                "target_file": fpath,
                "target_lines": sorted(set(bug_lines))[:6],
                "severity": "high" if cat in ("security", "sql") else "medium",
                "category": cat,
                "title": subj[:90],
                "explanation": f"Bug identified around line {bug_lines[0]}: {subj}.",
                "suggestion": f"Apply fix: `{fix_preview}`" if fix_preview else subj,
                "keywords": sorted(_tokenize_keywords(subj + " " + fix_preview)),
            })
            pos_n += 1
        elif neg_n < max_neg:
            # Show the already-fixed clean diff -> ground truth LGTM!
            udiff = "\n".join(
                difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{fpath}", tofile=f"b/{fpath}", lineterm="")
            )
            if 50 <= len(udiff) <= 2800:
                out.append({
                    "source": f"commitpack-{lang_key}",
                    "language": lang_label,
                    "pr_title": subj,
                    "diff_text": add_line_numbers_to_diff(udiff),
                    "has_bug": False,
                    "target_file": fpath,
                    "target_lines": [],
                    "keywords": [],
                })
                neg_n += 1

        if pos_n >= max_pos and neg_n >= max_neg:
            break

    print(f"  [commitpack-{lang_key:10s}] pos={pos_n} neg={neg_n}", flush=True)
    return out


def build_gold_items() -> List[dict]:
    items = []
    for g in GOLD_CASES:
        items.append({
            "source": "gold-curated",
            "language": g["language"],
            "pr_title": g["pr_title"],
            "diff_text": g["diff"],
            "has_bug": g["has_bug"],
            "target_file": g["file"],
            "target_lines": g["target_lines"],
            "severity": g.get("severity", "medium"),
            "category": g.get("category", "bug"),
            "title": g.get("title", ""),
            "explanation": g.get("explanation", ""),
            "suggestion": g.get("suggestion", ""),
            "keywords": g.get("keywords", []),
        })
    return items


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Build MattReview TS/JS/React + SQL dataset")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sft-size", type=int, default=3600, help="Target SFT examples (balanced 50/50)")
    p.add_argument("--grpo-size", type=int, default=1600, help="Target GRPO RL prompts (balanced 50/50)")
    p.add_argument("--eval-size", type=int, default=120, help="Held-out eval examples (includes 24 gold cases)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    total_need = args.sft_size + args.grpo_size + args.eval_size
    half = total_need // 2 + 200

    print(f"[data] collecting ~{total_need:,} balanced TS/JS/React + SQL review examples...", flush=True)
    pool: List[dict] = []
    pool.extend(collect_github_codereview(int(half * 0.35), int(half * 0.35)))
    pool.extend(collect_js_ts_decisions(int(half * 0.25), int(half * 0.25)))
    pool.extend(collect_commitpack_lang("sql", "SQL", int(half * 0.18), int(half * 0.18)))
    pool.extend(collect_commitpack_lang("jsx", "React JSX", int(half * 0.12), int(half * 0.12)))
    pool.extend(collect_commitpack_lang("typescript", "TypeScript", int(half * 0.12), int(half * 0.12)))

    pos_pool = [x for x in pool if x["has_bug"]]
    neg_pool = [x for x in pool if not x["has_bug"]]
    rng.shuffle(pos_pool)
    rng.shuffle(neg_pool)

    # Reserve exact 50/50 balanced splits; put all 24 curated GOLD_CASES into eval!
    gold_items = build_gold_items()
    eval_extra_each = max(0, (args.eval_size - len(gold_items)) // 2)
    eval_items = gold_items + pos_pool[:eval_extra_each] + neg_pool[:eval_extra_each]
    pos_pool = pos_pool[eval_extra_each:]
    neg_pool = neg_pool[eval_extra_each:]

    grpo_each = min(args.grpo_size // 2, len(pos_pool) // 3, len(neg_pool) // 3)
    grpo_items = pos_pool[:grpo_each] + neg_pool[:grpo_each]
    pos_pool = pos_pool[grpo_each:]
    neg_pool = neg_pool[grpo_each:]

    sft_each = min(args.sft_size // 2, len(pos_pool), len(neg_pool))
    sft_items = pos_pool[:sft_each] + neg_pool[:sft_each]

    for split in (sft_items, grpo_items, eval_items):
        rng.shuffle(split)

    write_jsonl(out_dir / "train_sft.jsonl", [_to_record(x) for x in sft_items])
    write_jsonl(out_dir / "train_grpo.jsonl", [_to_record(x) for x in grpo_items])
    write_jsonl(out_dir / "eval.jsonl", [_to_record(x) for x in eval_items])

    print(
        f"[data] DONE -> {out_dir}\n"
        f"  train_sft.jsonl : {len(sft_items):5d} ({sum(x['has_bug'] for x in sft_items)} bugs / {sum(not x['has_bug'] for x in sft_items)} LGTM)\n"
        f"  train_grpo.jsonl: {len(grpo_items):5d} ({sum(x['has_bug'] for x in grpo_items)} bugs / {sum(not x['has_bug'] for x in grpo_items)} LGTM)\n"
        f"  eval.jsonl      : {len(eval_items):5d} ({sum(x['has_bug'] for x in eval_items)} bugs / {sum(not x['has_bug'] for x in eval_items)} LGTM, incl. 24 gold TS/React/SQL cases)"
    )


if __name__ == "__main__":
    main()
