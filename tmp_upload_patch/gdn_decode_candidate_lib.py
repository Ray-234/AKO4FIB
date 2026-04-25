#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any


SOLUTION_SUBDIR = Path("smoke_dataset/solutions/cuda_gdn")
ALLOWED_BASES = {"gdn_decode_cuda_warp4", "gdn_decode_cuda_warp8", "gdn_decode_cuda_warp16"}
EXECUTABLE_TRANSFORMS = {"fma_update", "launch_bounds", "fast_exp"}
DOCPACK_TRANSFORMS = {
    "d02_k_last_thread_mapping",
    "d03_gva_reuse",
    "d04_smem_swizzle_state_tile",
    "d05_vectorized_state_rw",
    "d06_prefetch_double_buffer",
    "d07_persistent_decode_scheduler",
    "d08_warp_specialization",
    "d09_output_accum_fusion",
    "d10_batch_regime_specialization",
    "d11_register_pressure_control",
}
ALLOWED_TRANSFORMS = EXECUTABLE_TRANSFORMS | DOCPACK_TRANSFORMS

SUPPORTED_STRATEGIES: dict[str, dict[str, Any]] = {
    "fma_launchbounds": {
        "transforms": ["fma_update", "launch_bounds"],
        "hypothesis": (
            "Preserve warp-row mapping, fold state remove/update into a single FMA-form update, "
            "and add launch bounds for the fixed 256-thread CTA."
        ),
        "requires_source_replacement": False,
    },
    "d02_k_last_thread_mapping": {
        "transforms": ["d02_k_last_thread_mapping"],
        "hypothesis": "Re-map decode threads around k-last contiguous state IO and coalesced state access.",
        "requires_source_replacement": True,
    },
    "d03_gva_reuse": {
        "transforms": ["d03_gva_reuse"],
        "hypothesis": "Reuse q/k loads across grouped value heads when GVA mapping permits it.",
        "requires_source_replacement": True,
    },
    "d04_smem_swizzle_state_tile": {
        "transforms": ["d04_smem_swizzle_state_tile"],
        "hypothesis": "Stage state tiles in shared memory with a swizzled layout to reduce bank conflicts.",
        "requires_source_replacement": True,
    },
    "d05_vectorized_state_rw": {
        "transforms": ["d05_vectorized_state_rw"],
        "hypothesis": "Use alignment-safe vectorized state load/store to reduce memory instruction overhead.",
        "requires_source_replacement": True,
    },
    "d06_prefetch_double_buffer": {
        "transforms": ["d06_prefetch_double_buffer"],
        "hypothesis": "Prefetch or double-buffer state tiles to hide memory latency.",
        "requires_source_replacement": True,
    },
    "d07_persistent_decode_scheduler": {
        "transforms": ["d07_persistent_decode_scheduler"],
        "hypothesis": "Use persistent scheduling to reduce small-batch launch/scheduler overhead.",
        "requires_source_replacement": True,
    },
    "d08_warp_specialization": {
        "transforms": ["d08_warp_specialization"],
        "hypothesis": "Specialize warps for load/compute/store stages when profile shows scheduler stalls.",
        "requires_source_replacement": True,
    },
    "d09_output_accum_fusion": {
        "transforms": ["d09_output_accum_fusion"],
        "hypothesis": "Fuse output accumulation with updated-state writeback and avoid rereading state.",
        "requires_source_replacement": True,
    },
    "d10_batch_regime_specialization": {
        "transforms": ["d10_batch_regime_specialization"],
        "hypothesis": "Specialize decode mapping for small/medium/large batch regimes without cross-regime regression.",
        "requires_source_replacement": True,
    },
    "d11_register_pressure_control": {
        "transforms": ["d11_register_pressure_control"],
        "hypothesis": "Tune rows per block, launch bounds, and live values to reduce register pressure and improve occupancy.",
        "requires_source_replacement": True,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def clone_json(payload: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(payload))


def infer_task_from_solution(payload: dict[str, Any]) -> str:
    task = str(payload.get("definition", "")).strip()
    if not task:
        raise ValueError("solution JSON missing definition/task name")
    return task


def solution_dir(workspace: Path) -> Path:
    return workspace / SOLUTION_SUBDIR


def solution_json_path(workspace: Path, solution_name: str) -> Path:
    return solution_dir(workspace) / f"{solution_name}.json"


def variant_suffix(baseline_solution: str) -> str:
    match = re.search(r"(warp\d+)$", baseline_solution)
    return match.group(1) if match else baseline_solution


def default_candidate_name(task: str, strategy: str, baseline_solution: str) -> str:
    prefix = task.replace("_qk4_v8_d128_k_last", "")
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_ako4allv2_{timestamp}_{strategy}_{variant_suffix(baseline_solution)}"


def transform_source(source: str, transforms: list[str]) -> str:
    out = source
    unsupported = sorted(set(transforms) - EXECUTABLE_TRANSFORMS)
    if unsupported:
        raise RuntimeError(
            "DocPack transforms require `source_replacement` because they are not safe regex rewrites: "
            + ", ".join(unsupported)
        )
    if "fma_update" in transforms:
        updated = re.sub(
            r"(?P<indent>\s*)const float state_remove = k_vals\[i\] \* old_v;\n"
            r"(?P=indent)const float state_update = k_vals\[i\] \* new_v;\n"
            r"(?P=indent)const float ns = old_states\[i\] - state_remove \+ state_update;",
            r"\g<indent>const float ns = fmaf(k_vals[i], new_v - old_v, old_states[i]);",
            out,
            count=1,
        )
        if updated == out:
            raise RuntimeError("fma_update transform target not found")
        out = updated
    if "launch_bounds" in transforms:
        updated = re.sub(
            r"__global__ void (gdn_decode_[a-zA-Z0-9_]+_kernel)\(",
            "__global__ void\n__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 2)\n\\1(",
            out,
            count=1,
        )
        if updated == out:
            raise RuntimeError("launch_bounds transform target not found")
        out = updated
    if "fast_exp" in transforms:
        updated = out.replace("expf(-expf(A_log[hv]) * softplus_stable(x))", "__expf(-__expf(A_log[hv]) * softplus_stable(x))")
        updated = updated.replace("expf(-x)", "__expf(-x)")
        if updated == out:
            raise RuntimeError("fast_exp transform target not found")
        out = updated
    return out


def normalize_source_replacement(source: str) -> str:
    clean = source.strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        clean = "\n".join(lines).strip()
    required_markers = [
        "#include <torch/extension.h>",
        "void run(",
        "PYBIND11_MODULE",
        "new_state",
        "output",
    ]
    missing = [marker for marker in required_markers if marker not in clean]
    if missing:
        raise ValueError("source_replacement missing required markers: " + ", ".join(missing))
    if len(clean) < 2000:
        raise ValueError("source_replacement is unexpectedly short")
    return clean + ("\n" if not clean.endswith("\n") else "")


def sanitize_variant(variant: dict[str, Any]) -> dict[str, Any]:
    base = str(variant.get("base", "")).strip()
    transforms = variant.get("transforms", [])
    if base not in ALLOWED_BASES:
        raise ValueError(f"unsupported base `{base}`")
    if not isinstance(transforms, list):
        raise ValueError("transforms must be a list")
    clean_transforms = [str(x).strip() for x in transforms if str(x).strip() in ALLOWED_TRANSFORMS]
    if not clean_transforms:
        raise ValueError("no allowed transforms found in variant")
    suffix = re.sub(r"[^a-zA-Z0-9_]+", "_", str(variant.get("name_suffix", "variant")))[:48]
    hypothesis = str(variant.get("hypothesis", "")).strip()[:600]
    clean: dict[str, Any] = {
        "name_suffix": suffix or "variant",
        "base": base,
        "transforms": clean_transforms,
        "hypothesis": hypothesis,
    }
    source_replacement = variant.get("source_replacement")
    if isinstance(source_replacement, str) and source_replacement.strip():
        clean["source_replacement"] = normalize_source_replacement(source_replacement)
    return clean


def validate_strategy(strategy: str) -> dict[str, Any]:
    if strategy not in SUPPORTED_STRATEGIES:
        supported = ", ".join(sorted(SUPPORTED_STRATEGIES))
        raise ValueError(f"unsupported strategy `{strategy}`, supported: {supported}")
    return SUPPORTED_STRATEGIES[strategy]


def create_candidate_payload(
    workspace: Path,
    *,
    baseline_solution: str,
    strategy: str,
    candidate_name: str | None = None,
    author: str = "ako4all-v2-mvp",
) -> tuple[dict[str, Any], dict[str, Any]]:
    strategy_meta = validate_strategy(strategy)
    if strategy_meta.get("requires_source_replacement"):
        raise ValueError(f"strategy `{strategy}` requires provider `source_replacement`; deterministic rewrite is not available")
    baseline_path = solution_json_path(workspace, baseline_solution)
    if not baseline_path.exists():
        raise FileNotFoundError(f"baseline solution not found: {baseline_path}")

    baseline_payload = load_json(baseline_path)
    task = infer_task_from_solution(baseline_payload)
    resolved_name = candidate_name or default_candidate_name(task, strategy, baseline_solution)
    payload = clone_json(baseline_payload)
    payload["name"] = resolved_name
    payload["author"] = author
    payload["description"] = (
        f"AKO4ALL-v2 MVP candidate. Base={baseline_solution}. Strategy={strategy}. "
        f"Transforms={strategy_meta['transforms']}. Hypothesis={strategy_meta['hypothesis']}"
    )
    payload["sources"][0]["content"] = transform_source(payload["sources"][0]["content"], strategy_meta["transforms"])
    out_path = solution_json_path(workspace, resolved_name)
    metadata = {
        "task": task,
        "baseline_solution": baseline_solution,
        "strategy": strategy,
        "candidate_name": resolved_name,
        "candidate_json": str(out_path),
        "transforms": strategy_meta["transforms"],
        "hypothesis": strategy_meta["hypothesis"],
        "expected_markers": {
            "fma_update": "fmaf(k_vals[i], new_v - old_v, old_states[i])",
            "launch_bounds": "__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 2)",
        },
    }
    return payload, metadata


def write_candidate_payload(
    workspace: Path,
    *,
    baseline_solution: str,
    strategy: str,
    candidate_name: str | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    payload, metadata = create_candidate_payload(
        workspace,
        baseline_solution=baseline_solution,
        strategy=strategy,
        candidate_name=candidate_name,
    )
    target_path = out_json.resolve() if out_json else Path(metadata["candidate_json"])
    write_json(target_path, payload)
    metadata["candidate_json"] = str(target_path)
    return metadata


def create_candidate_from_variant(
    workspace: Path,
    *,
    variant: dict[str, Any],
    candidate_name: str | None = None,
    author: str = "ako4all-v2-provider",
) -> tuple[dict[str, Any], dict[str, Any]]:
    clean_variant = sanitize_variant(variant)
    baseline_path = solution_json_path(workspace, clean_variant["base"])
    if not baseline_path.exists():
        raise FileNotFoundError(f"baseline solution not found: {baseline_path}")

    baseline_payload = load_json(baseline_path)
    task = infer_task_from_solution(baseline_payload)
    resolved_name = candidate_name or default_candidate_name(task, clean_variant["name_suffix"], clean_variant["base"])
    payload = clone_json(baseline_payload)
    payload["name"] = resolved_name
    payload["author"] = author
    payload["description"] = (
        f"AKO4ALL-v2 provider candidate. Base={clean_variant['base']}. "
        f"Transforms={clean_variant['transforms']}. Hypothesis={clean_variant['hypothesis']}"
    )
    if clean_variant.get("source_replacement"):
        payload["sources"][0]["content"] = clean_variant["source_replacement"]
    else:
        payload["sources"][0]["content"] = transform_source(payload["sources"][0]["content"], clean_variant["transforms"])
    out_path = solution_json_path(workspace, resolved_name)
    metadata = {
        "task": task,
        "baseline_solution": clean_variant["base"],
        "candidate_name": resolved_name,
        "candidate_json": str(out_path),
        "variant": clean_variant,
        "hypothesis": clean_variant["hypothesis"],
    }
    return payload, metadata


def write_variant_payload(
    workspace: Path,
    *,
    variant: dict[str, Any],
    candidate_name: str | None = None,
    out_json: Path | None = None,
    author: str = "ako4all-v2-provider",
) -> dict[str, Any]:
    payload, metadata = create_candidate_from_variant(
        workspace,
        variant=variant,
        candidate_name=candidate_name,
        author=author,
    )
    target_path = out_json.resolve() if out_json else Path(metadata["candidate_json"])
    write_json(target_path, payload)
    metadata["candidate_json"] = str(target_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic GDN decode candidate solution JSON.")
    parser.add_argument("--workspace", default="/root/mlsys_flashinfer_challenge")
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--candidate-name")
    parser.add_argument("--out-json")
    parser.add_argument("--meta-json")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    out_json = Path(args.out_json).resolve() if args.out_json else None
    metadata = write_candidate_payload(
        workspace,
        baseline_solution=args.baseline_solution,
        strategy=args.strategy,
        candidate_name=args.candidate_name,
        out_json=out_json,
    )
    text = json.dumps(metadata, indent=2, ensure_ascii=False)
    if args.meta_json:
        Path(args.meta_json).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
