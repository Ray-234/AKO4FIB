#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any


PTX_PATTERNS = {
    "ld_global": r"\bld\.global(?:\.|\b)",
    "st_global": r"\bst\.global(?:\.|\b)",
    "ld_shared": r"\bld\.shared(?:\.|\b)",
    "st_shared": r"\bst\.shared(?:\.|\b)",
    "ld_local": r"\bld\.local(?:\.|\b)",
    "st_local": r"\bst\.local(?:\.|\b)",
    "shfl": r"\bshfl\.",
    "bar_sync": r"\bbar\.sync\b",
    "cp_async": r"\bcp\.async\b",
}

SASS_PATTERNS = {
    "ld_global": r"\bLDG(?:\.|[A-Z])",
    "st_global": r"\bSTG(?:\.|[A-Z])",
    "ld_shared": r"\bLDS(?:\.|[A-Z])",
    "st_shared": r"\bSTS(?:\.|[A-Z])",
    "ld_local": r"\bLDL(?:\.|[A-Z])",
    "st_local": r"\bSTL(?:\.|[A-Z])",
    "shfl": r"\bSHFL\b",
    "bar_sync": r"\bBAR(?:\.SYNC)?\b",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def read_text(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="ignore")


def count_patterns(text: str, patterns: dict[str, str]) -> dict[str, int]:
    return {name: len(re.findall(pattern, text, flags=re.I)) for name, pattern in patterns.items()}


def get_solution_record(manifest: dict[str, Any], solution_name: str) -> dict[str, Any]:
    for item in manifest.get("solutions", []):
        if item.get("solution_name") == solution_name:
            return item
    raise KeyError(f"solution not found in manifest: {solution_name}")


def summarize_solution(record: dict[str, Any]) -> dict[str, Any]:
    ptx_text = read_text((record.get("ptx_dump") or {}).get("output_path"))
    sass_text = read_text((record.get("sass_dump") or {}).get("output_path"))
    nvdisasm_text = read_text((record.get("nvdisasm_dump") or {}).get("output_path"))
    sass_source = sass_text if sass_text.strip() else nvdisasm_text
    return {
        "solution_name": record.get("solution_name"),
        "build_ok": (record.get("build") or {}).get("build_ok", False),
        "artifacts": record.get("artifacts"),
        "tool_status": record.get("tool_status"),
        "ptx_counts": count_patterns(ptx_text, PTX_PATTERNS),
        "sass_counts": count_patterns(sass_source, SASS_PATTERNS),
        "ptx_available": bool(ptx_text.strip()),
        "sass_available": bool(sass_source.strip()),
    }


def diff_counts(baseline: dict[str, int], candidate: dict[str, int]) -> dict[str, int]:
    keys = sorted(set(baseline) | set(candidate))
    return {key: int(candidate.get(key, 0)) - int(baseline.get(key, 0)) for key in keys}


def infer_signals(ptx_delta: dict[str, int], sass_delta: dict[str, int]) -> list[str]:
    signals: list[str] = []
    if sass_delta.get("shfl", 0) >= 4 or ptx_delta.get("shfl", 0) >= 4:
        signals.append("extra_shuffle_overhead")
    if (sass_delta.get("ld_global", 0) + sass_delta.get("st_global", 0)) >= 4 or (
        ptx_delta.get("ld_global", 0) + ptx_delta.get("st_global", 0)
    ) >= 4:
        signals.append("extra_global_ldst")
    if (sass_delta.get("ld_shared", 0) + sass_delta.get("st_shared", 0)) >= 4 or (
        ptx_delta.get("ld_shared", 0) + ptx_delta.get("st_shared", 0)
    ) >= 4:
        signals.append("shared_staging_overhead")
    if (sass_delta.get("ld_local", 0) + sass_delta.get("st_local", 0)) > 0 or (
        ptx_delta.get("ld_local", 0) + ptx_delta.get("st_local", 0)
    ) > 0:
        signals.append("spill_risk")
    if (ptx_delta.get("cp_async", 0)) > 0:
        signals.append("async_copy_path")
    return signals


def summary_lines(ptx_delta: dict[str, int], sass_delta: dict[str, int], signals: list[str]) -> list[str]:
    lines: list[str] = []
    if sass_delta.get("shfl", 0):
        lines.append(f"sass shfl delta = {sass_delta['shfl']:+d}")
    if sass_delta.get("bar_sync", 0):
        lines.append(f"sass bar_sync delta = {sass_delta['bar_sync']:+d}")
    if sass_delta.get("ld_global", 0) or sass_delta.get("st_global", 0):
        lines.append(
            f"sass global ldst delta = {(sass_delta.get('ld_global', 0) + sass_delta.get('st_global', 0)):+d}"
        )
    elif ptx_delta.get("ld_global", 0) or ptx_delta.get("st_global", 0):
        lines.append(
            f"ptx global ldst delta = {(ptx_delta.get('ld_global', 0) + ptx_delta.get('st_global', 0)):+d}"
        )
    if sass_delta.get("ld_shared", 0) or sass_delta.get("st_shared", 0):
        lines.append(
            f"sass shared ldst delta = {(sass_delta.get('ld_shared', 0) + sass_delta.get('st_shared', 0)):+d}"
        )
    elif ptx_delta.get("ld_shared", 0) or ptx_delta.get("st_shared", 0):
        lines.append(
            f"ptx shared ldst delta = {(ptx_delta.get('ld_shared', 0) + ptx_delta.get('st_shared', 0)):+d}"
        )
    if sass_delta.get("ld_local", 0) or sass_delta.get("st_local", 0):
        lines.append(
            f"sass local ldst delta = {(sass_delta.get('ld_local', 0) + sass_delta.get('st_local', 0)):+d}"
        )
    elif ptx_delta.get("ld_local", 0) or ptx_delta.get("st_local", 0):
        lines.append(
            f"ptx local ldst delta = {(ptx_delta.get('ld_local', 0) + ptx_delta.get('st_local', 0)):+d}"
        )
    if ptx_delta.get("cp_async", 0):
        lines.append(f"ptx cp.async delta = {ptx_delta['cp_async']:+d}")
    if signals:
        lines.append("signals = " + ", ".join(signals))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PTX/SASS dump diffs between two solutions.")
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--candidate-solution", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    manifest = load_json(Path(args.manifest_json).resolve())
    baseline_record = get_solution_record(manifest, args.baseline_solution)
    candidate_record = get_solution_record(manifest, args.candidate_solution)

    baseline = summarize_solution(baseline_record)
    candidate = summarize_solution(candidate_record)
    ptx_delta = diff_counts(baseline["ptx_counts"], candidate["ptx_counts"])
    sass_delta = diff_counts(baseline["sass_counts"], candidate["sass_counts"])
    signals = infer_signals(ptx_delta, sass_delta)

    payload = {
        "created_at": dt.datetime.now().isoformat(),
        "manifest_json": str(Path(args.manifest_json).resolve()),
        "baseline_solution": args.baseline_solution,
        "candidate_solution": args.candidate_solution,
        "baseline": baseline,
        "candidate": candidate,
        "ptx_delta": ptx_delta,
        "sass_delta": sass_delta,
        "signals": signals,
        "summary_lines": summary_lines(ptx_delta, sass_delta, signals),
    }
    write_json(Path(args.out_json).resolve(), payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
