"""
MattReview-14B Schema, Prompt Formatting, and Verifiable GRPO Reward Functions.

Shared across dataset generation, SFT, GRPO RL training, evaluation, and the local
Mac `mattreview` CLI so training and inference formats match 100%.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

SYSTEM_PROMPT = """You are MattReview, a senior staff engineer specializing in TypeScript, JavaScript, React, and SQL code reviews.
Review the provided unified diff for REAL bugs, security vulnerabilities, data loss risks, race conditions, React hook/state bugs, TypeScript type-safety holes, or SQL correctness/performance bugs.

Rules:
- Be ruthlessly high-signal: DO NOT report style, formatting, naming, or cosmetic nitpicks.
- If the diff has no real bugs or risks, output verdict "LGTM" with an empty findings list.
- Every finding MUST reference an exact file path and line number that appears in the diff.
- Think briefly inside <think>...</think>, then output ONLY a valid JSON object matching:
{
  "verdict": "LGTM" | "REQUEST_CHANGES",
  "findings": [
    {
      "file": "<path>",
      "line": <int>,
      "severity": "high" | "medium" | "low",
      "category": "bug" | "security" | "react" | "typescript" | "sql" | "performance",
      "title": "<short 5-10 word summary>",
      "explanation": "<1-2 concise sentences explaining root cause and impact>",
      "suggestion": "<minimal concrete fix>"
    }
  ]
}"""

VALID_VERDICTS = {"LGTM", "REQUEST_CHANGES"}
VALID_SEVERITIES = {"high", "medium", "low"}
VALID_CATEGORIES = {"bug", "security", "react", "typescript", "sql", "performance"}

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "will", "should",
    "would", "could", "when", "where", "which", "into", "your", "there", "their",
    "been", "being", "than", "then", "also", "only", "make", "sure", "using",
    "used", "use", "code", "line", "file", "change", "diff", "check", "value",
    "function", "method", "variable", "return", "instead", "avoid", "need",
}


def format_user_prompt(diff_text: str, language: str = "", pr_title: str = "") -> str:
    header_parts = []
    if language:
        header_parts.append(f"Language: {language}")
    if pr_title:
        header_parts.append(f"Context: {pr_title.strip()[:160]}")
    header = ("\n".join(header_parts) + "\n\n") if header_parts else ""
    return f"{header}Review this diff:\n```diff\n{diff_text.strip()}\n```"


def extract_diff_valid_lines(diff_text: str) -> Dict[str, Set[int]]:
    """
    Parse a unified diff (or numbered snippet diff) to map each file path -> set of
    valid 1-based new-file line numbers present in the diff.
    """
    valid: Dict[str, Set[int]] = {}
    cur_file = ""
    cur_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    num_re = re.compile(r"^[+ -]?\s*(\d+)\s*\|")

    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            cur_file = raw[6:].strip()
            valid.setdefault(cur_file, set())
            continue
        if raw.startswith("+++ ") and raw[4:].strip() != "/dev/null":
            cur_file = raw[4:].strip().lstrip("b/")
            valid.setdefault(cur_file, set())
            continue
        if raw.startswith("--- a/") and not cur_file:
            cur_file = raw[6:].strip()
            valid.setdefault(cur_file, set())
            continue
        m = hunk_re.match(raw)
        if m:
            cur_line = int(m.group(1))
            valid.setdefault(cur_file, set())
            continue
        nm = num_re.match(raw)
        if nm:
            ln = int(nm.group(1))
            valid.setdefault(cur_file, set()).add(ln)
            continue
        if cur_line > 0:
            if raw.startswith("+") and not raw.startswith("+++"):
                valid.setdefault(cur_file, set()).add(cur_line)
                cur_line += 1
            elif raw.startswith(" ") or raw == "":
                valid.setdefault(cur_file, set()).add(cur_line)
                cur_line += 1
            elif raw.startswith("-") and not raw.startswith("---"):
                # Deleted line sits at current new-file anchor line too
                valid.setdefault(cur_file, set()).add(cur_line)
    return valid


def add_line_numbers_to_diff(diff_text: str) -> str:
    """Annotate unified diff lines with explicit new-file line numbers for grounding."""
    out: List[str] = []
    cur_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff_text.splitlines():
        if raw.startswith(("diff --git", "index ", "--- ", "+++ ")):
            out.append(raw)
            continue
        m = hunk_re.match(raw)
        if m:
            cur_line = int(m.group(1))
            out.append(raw)
            continue
        if cur_line > 0:
            if raw.startswith("+"):
                out.append(f"+{cur_line:4d} | {raw[1:]}")
                cur_line += 1
            elif raw.startswith("-"):
                out.append(f"-    | {raw[1:]}")
            elif raw.startswith(" "):
                out.append(f" {cur_line:4d} | {raw[1:]}")
                cur_line += 1
            else:
                out.append(raw)
        else:
            out.append(raw)
    return "\n".join(out)


def parse_review_response(text: str) -> Tuple[Optional[dict], bool]:
    """
    Extract (parsed_json_dict, has_think_block) from a model completion.
    Accepts optional <think>...</think> followed by raw JSON or ```json ... ```.
    """
    has_think = bool(re.search(r"<think>.*?</think>", text, flags=re.DOTALL))
    # Strip <think>...</think> block before searching for JSON
    body = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Try fenced JSON first
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", body, flags=re.DOTALL)
    candidate = m.group(1) if m else body

    # Fallback: slice from first '{' to last '}'
    if not candidate.startswith("{"):
        i = candidate.find("{")
        j = candidate.rfind("}")
        if i != -1 and j != -1 and j > i:
            candidate = candidate[i : j + 1]

    try:
        obj = json.loads(candidate)
    except Exception:
        return None, has_think

    if not isinstance(obj, dict):
        return None, has_think
    return obj, has_think


def _tokenize_keywords(text: str) -> Set[str]:
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text.lower())
    return {t for t in toks if t not in _STOPWORDS}


def validate_review_schema(obj: dict) -> bool:
    verdict = obj.get("verdict")
    findings = obj.get("findings")
    if verdict not in VALID_VERDICTS or not isinstance(findings, list):
        return False
    if verdict == "LGTM" and len(findings) != 0:
        return False
    if verdict == "REQUEST_CHANGES" and len(findings) == 0:
        return False
    for f in findings:
        if not isinstance(f, dict):
            return False
        if not isinstance(f.get("file"), str) or not f["file"].strip():
            return False
        if not isinstance(f.get("line"), int) or f["line"] <= 0:
            return False
        if f.get("severity") not in VALID_SEVERITIES:
            return False
        if f.get("category") not in VALID_CATEGORIES:
            return False
        if not isinstance(f.get("title"), str) or len(f["title"].strip()) < 3:
            return False
        if not isinstance(f.get("explanation"), str) or len(f["explanation"].strip()) < 8:
            return False
    return True


def compute_review_reward(completion: str, ground_truth: dict) -> Dict[str, float]:
    """
    Verifiable multi-component reward for GRPO RL on code reviews.

    ground_truth keys:
      - has_bug (bool)
      - target_file (str)
      - target_lines (list[int])
      - keywords (list[str])
      - diff_text (str)
    Returns dict of sub-rewards + 'total' (roughly in [-3.5, +5.5]).
    """
    parsed, has_think = parse_review_response(completion)
    if parsed is None:
        return {"format": -1.5, "verdict": -1.0, "grounding": 0.0, "semantic": 0.0, "total": -2.5}

    schema_ok = validate_review_schema(parsed)
    fmt_r = (0.35 if schema_ok else -0.5) + (0.15 if has_think else 0.0)

    verdict = parsed.get("verdict")
    findings = parsed.get("findings") if isinstance(parsed.get("findings"), list) else []
    gt_has_bug = bool(ground_truth.get("has_bug", False))

    # 1. Verdict precision & restraint
    if not gt_has_bug:
        if verdict == "LGTM" and len(findings) == 0:
            return {"format": fmt_r, "verdict": 2.0, "grounding": 0.5, "semantic": 0.5, "total": fmt_r + 3.0}
        # False positive spam on a clean diff -> harsh penalty!
        fp_pen = -2.0 - min(1.0, 0.25 * max(0, len(findings) - 1))
        return {"format": fmt_r, "verdict": fp_pen, "grounding": -0.5, "semantic": 0.0, "total": fmt_r + fp_pen - 0.5}

    # Ground truth HAS a real bug
    if verdict != "REQUEST_CHANGES" or not findings:
        return {"format": fmt_r, "verdict": -1.5, "grounding": 0.0, "semantic": 0.0, "total": fmt_r - 1.5}

    verdict_r = 1.0

    # 2. Grounding & line localization
    diff_text = ground_truth.get("diff_text", "")
    valid_map = extract_diff_valid_lines(diff_text) if diff_text else {}
    all_valid_lines: Set[int] = set().union(*valid_map.values()) if valid_map else set()
    gt_file = (ground_truth.get("target_file") or "").strip().lower()
    gt_lines = [int(x) for x in (ground_truth.get("target_lines") or []) if isinstance(x, (int, float))]

    grounding_r = 0.0
    best_loc = 0.0
    hallucinated_lines = 0

    for f in findings:
        if not isinstance(f, dict):
            continue
        f_file = str(f.get("file", "")).strip().lower()
        f_line = f.get("line") if isinstance(f.get("line"), int) else -1

        # Check line exists in diff
        if all_valid_lines and f_line not in all_valid_lines:
            hallucinated_lines += 1

        # Check localization against target file & lines
        file_match = (not gt_file) or (gt_file in f_file) or (f_file in gt_file) or (
            gt_file.split("/")[-1] == f_file.split("/")[-1]
        )
        if file_match and gt_lines and f_line > 0:
            min_dist = min(abs(f_line - tl) for tl in gt_lines)
            if min_dist <= 2:
                best_loc = max(best_loc, 1.5)
            elif min_dist <= 5:
                best_loc = max(best_loc, 1.0)
            elif min_dist <= 12:
                best_loc = max(best_loc, 0.4)
        elif file_match and not gt_lines:
            best_loc = max(best_loc, 0.8)

    grounding_r = best_loc - min(1.5, 0.5 * hallucinated_lines)

    # 3. Semantic match with ground truth bug keywords + conciseness (no spammy lists)
    gt_kw = {k.lower() for k in (ground_truth.get("keywords") or []) if len(k) >= 3}
    pred_text = " ".join(
        f"{f.get('title', '')} {f.get('explanation', '')} {f.get('suggestion', '')}"
        for f in findings
        if isinstance(f, dict)
    )
    pred_kw = _tokenize_keywords(pred_text)
    if gt_kw:
        overlap = len(gt_kw & pred_kw) / max(1, min(len(gt_kw), 6))
        sem_r = min(1.2, overlap * 1.4)
    else:
        sem_r = 0.4

    # Reward focused reviews (1-3 findings); penalize shotgunning >4 findings
    if len(findings) <= 2:
        sem_r += 0.3
    elif len(findings) > 4:
        sem_r -= min(0.8, 0.25 * (len(findings) - 4))

    total = fmt_r + verdict_r + grounding_r + sem_r
    return {
        "format": round(fmt_r, 3),
        "verdict": round(verdict_r, 3),
        "grounding": round(grounding_r, 3),
        "semantic": round(sem_r, 3),
        "total": round(total, 3),
    }
