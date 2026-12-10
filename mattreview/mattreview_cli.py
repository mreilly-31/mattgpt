#!/usr/bin/env python3
"""
MattReview Local CLI — Offline TypeScript / JavaScript / React + SQL Code Reviewer.

Talks to your local Ollama or llama-server / mlx_lm.server instance (zero cloud APIs,
100% private on your Mac M4 Pro) using the exact numbered-diff format MattReview-14B
was trained on.

Usage:
  git diff | python3 mattreview/mattreview_cli.py
  python3 mattreview/mattreview_cli.py --staged
  python3 mattreview/mattreview_cli.py --base main
  python3 mattreview/mattreview_cli.py --file path/to/patch.diff --show-think
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import (
    SYSTEM_PROMPT,
    add_line_numbers_to_diff,
    format_user_prompt,
    parse_review_response,
)

# ANSI colors
RED = "\033[91m"
AMBER = "\033[93m"
CYAN = "\033[96m"
GREEN = "\033[92m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"

EXT_LANG = {
    ".ts": "TypeScript",
    ".tsx": "TypeScript React",
    ".js": "JavaScript",
    ".jsx": "React JSX",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".sql": "SQL",
}


def split_diff_by_file(full_diff: str) -> List[Tuple[str, str]]:
    """Split a multi-file `git diff` into [(file_path, file_diff_text), ...]."""
    chunks: List[Tuple[str, str]] = []
    cur_lines: List[str] = []
    cur_file = ""

    for line in full_diff.splitlines():
        if line.startswith("diff --git "):
            if cur_lines:
                chunks.append((cur_file, "\n".join(cur_lines)))
            cur_lines = [line]
            m = re.search(r" b/(.+)$", line)
            cur_file = m.group(1).strip() if m else ""
        else:
            if not cur_file and line.startswith("+++ b/"):
                cur_file = line[6:].strip()
            cur_lines.append(line)
    if cur_lines:
        chunks.append((cur_file, "\n".join(cur_lines)))
    return [(f, txt) for f, txt in chunks if txt.strip()]


def call_local_model(
    user_prompt: str,
    backend: str,
    url: str,
    model: str,
    temp: float,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if backend == "ollama":
        endpoint = url.rstrip("/") + "/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temp, "num_predict": 700},
        }
    else:
        endpoint = url.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": 700,
        }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach local {backend} server at {endpoint}: {e}\n"
            f"Start Ollama (`ollama serve`) or pass --backend openai --url http://127.0.0.1:8080"
        ) from e

    if backend == "ollama":
        return str(data.get("message", {}).get("content", ""))
    return str(data["choices"][0]["message"]["content"])


def get_diff_input(args: argparse.Namespace) -> str:
    if args.file:
        return Path(args.file).read_text(encoding="utf-8", errors="replace")
    if args.staged:
        return subprocess.check_output(["git", "diff", "--cached", "-U4"], text=True)
    if args.base:
        return subprocess.check_output(["git", "diff", f"{args.base}...HEAD", "-U4"], text=True)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    # Default: unstaged working-tree diff
    return subprocess.check_output(["git", "diff", "-U4"], text=True)


def main() -> None:
    p = argparse.ArgumentParser(description="MattReview-14B Offline Code Reviewer CLI")
    p.add_argument("--staged", action="store_true", help="Review `git diff --cached`")
    p.add_argument("--base", type=str, default="", help="Review `git diff <base>...HEAD`")
    p.add_argument("--file", type=str, default="", help="Read diff from a file path")
    p.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    p.add_argument("--url", type=str, default="", help="Server URL (default: 11434 for ollama, 8080 for openai)")
    p.add_argument("--model", type=str, default="mattreview", help="Local model name in Ollama/server")
    p.add_argument("--temp", type=float, default=0.15)
    p.add_argument("--show-think", action="store_true", help="Print <think> reasoning trace")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p.add_argument("--strict", action="store_true", help="Exit 1 on any finding (default: exit 1 on high only)")
    p.add_argument("--all-files", action="store_true", help="Review all file extensions, not just TS/JS/React/SQL")
    args = p.parse_args()

    url = args.url or ("http://127.0.0.1:11434" if args.backend == "ollama" else "http://127.0.0.1:8080")
    raw_diff = get_diff_input(args)
    if not raw_diff.strip():
        print(f"{GREEN}✓ Empty diff — nothing to review.{RESET}")
        return

    file_diffs = split_diff_by_file(raw_diff)
    if not args.all_files:
        filtered = [
            (f, d) for f, d in file_diffs
            if not f or Path(f).suffix.lower() in EXT_LANG
        ]
        if filtered:
            file_diffs = filtered

    all_findings = []
    for fpath, fdiff in file_diffs:
        if len(fdiff) > 14_000:
            fdiff = fdiff[:14_000] + "\n... [truncated]"
        lang = EXT_LANG.get(Path(fpath).suffix.lower(), "Code") if fpath else ""
        numbered = add_line_numbers_to_diff(fdiff)
        prompt = format_user_prompt(numbered, language=lang)
        raw_out = call_local_model(prompt, args.backend, url, args.model, args.temp)

        if args.show_think:
            m = re.search(r"<think>(.*?)</think>", raw_out, flags=re.DOTALL)
            if m:
                print(f"{DIM}[think {fpath or 'diff'}]\n{m.group(1).strip()}{RESET}\n")

        parsed, _ = parse_review_response(raw_out)
        if not parsed:
            print(f"{AMBER}[warn] could not parse JSON for {fpath or 'diff'}:{RESET}\n{raw_out}\n", file=sys.stderr)
            continue
        for finding in parsed.get("findings") or []:
            all_findings.append(finding)

    if args.json:
        verdict = "REQUEST_CHANGES" if all_findings else "LGTM"
        print(json.dumps({"verdict": verdict, "findings": all_findings}, indent=2))
    elif not all_findings:
        print(f"{GREEN}{BOLD}✓ LGTM{RESET} {DIM}({len(file_diffs)} file(s) reviewed locally by {args.model}){RESET}")
    else:
        sev_color = {"high": RED, "medium": AMBER, "low": CYAN}
        print(f"{BOLD}MattReview found {len(all_findings)} issue(s):{RESET}\n")
        for f in all_findings:
            sev = str(f.get("severity", "medium")).lower()
            col = sev_color.get(sev, AMBER)
            print(f"{col}{BOLD}[{sev.upper()}]{RESET} {BOLD}{f.get('file')}:{f.get('line')}{RESET} — {f.get('title')}")
            print(f"  {f.get('explanation')}")
            if f.get("suggestion"):
                print(f"  {CYAN}Fix:{RESET} {f.get('suggestion')}")
            print()

    has_high = any(str(f.get("severity", "")).lower() == "high" for f in all_findings)
    if (args.strict and all_findings) or has_high:
        sys.exit(1)


if __name__ == "__main__":
    main()
