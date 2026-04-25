#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path


def split_terms(query: str) -> list[str]:
    terms = [x.strip() for x in re.split(r"[\s,;/|]+", query) if len(x.strip()) >= 2]
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        key = term.lower()
        if key not in seen:
            seen.add(key)
            out.append(term)
    return out


def score_line(text: str, terms: list[str]) -> int:
    lower = text.lower()
    return sum(1 for t in terms if t.lower() in lower)


def rg_search(root: Path, query: str, top_k: int) -> list[dict]:
    terms = split_terms(query)
    if not terms:
        return []
    pattern = "|".join(re.escape(t) for t in terms)
    cmd = ["rg", "-n", "-i", "--no-heading", pattern, str(root)]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    results: list[dict] = []
    for line in proc.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        path, lineno, snippet = parts
        try:
            line_no = int(lineno)
        except ValueError:
            continue
        results.append(
            {
                "path": path,
                "line": line_no,
                "snippet": snippet[:500],
                "score": score_line(snippet, terms),
            }
        )
    results.sort(key=lambda x: (-x["score"], x["path"], x["line"]))
    return results[:top_k]


def grep_fallback(root: Path, query: str, top_k: int) -> list[dict]:
    terms = split_terms(query)
    results: list[dict] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".txt", ".cu", ".cuh", ".py", ".json", ".jsonl", ".toml"}:
            continue
        try:
            lines = path.read_text(errors="ignore").splitlines()
        except Exception:
            continue
        for idx, line in enumerate(lines, 1):
            s = score_line(line, terms)
            if s:
                results.append(
                    {
                        "path": str(path),
                        "line": idx,
                        "snippet": line[:500],
                        "score": s,
                    }
                )
    results.sort(key=lambda x: (-x["score"], x["path"], x["line"]))
    return results[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve local docs/skills/prompts with rg/grep.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--json-out")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    search_roots = [
        framework_root / "docs",
        framework_root / "skills",
        framework_root / "prompts",
    ]

    all_results: list[dict] = []
    for root in search_roots:
        if not root.exists():
            continue
        if shutil.which("rg"):
            all_results.extend(rg_search(root, args.query, args.top_k))
        else:
            all_results.extend(grep_fallback(root, args.query, args.top_k))

    all_results.sort(key=lambda x: (-x["score"], x["path"], x["line"]))
    payload = {
        "query": args.query,
        "framework_root": str(framework_root),
        "results": all_results[: args.top_k],
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json_out:
        Path(args.json_out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
