#!/usr/bin/env python3
from __future__ import annotations

import json
import pathlib
import re
import textwrap
from typing import Any


ROOT_TASK = "gdn_decode_qk4_v8_d128_k_last"
SOLUTION_DIR = pathlib.Path("smoke_dataset/solutions/cuda_gdn")
ALLOWED_BASES = ["gdn_decode_cuda_warp4", "gdn_decode_cuda_warp8", "gdn_decode_cuda_warp16"]
ALLOWED_TRANSFORMS = ["fma_update", "launch_bounds", "fast_exp"]


def load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_text_if_exists(path: pathlib.Path, max_chars: int = 8000) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")[:max_chars]


def join_existing_texts(items: list[tuple[pathlib.Path, int]]) -> str:
    parts: list[str] = []
    for path, limit in items:
        text = read_text_if_exists(path, limit)
        if text:
            parts.append(f"[{path.as_posix()}]\n{text}")
    return "\n\n".join(parts)


def extract_response_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    chunks: list[str] = []
    for item in data.get("output", []) or []:
        for content in item.get("content", []) or []:
            text = content.get("text")
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks)


def json_from_text(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def sanitize_variants(variants: Any) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    if not isinstance(variants, list):
        return clean
    for idx, item in enumerate(variants):
        if not isinstance(item, dict):
            continue
        base = str(item.get("base", "")).strip()
        transforms = item.get("transforms", [])
        if base not in ALLOWED_BASES or not isinstance(transforms, list):
            continue
        transforms = [str(x).strip() for x in transforms if str(x).strip() in ALLOWED_TRANSFORMS]
        if not transforms:
            continue
        suffix = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("name_suffix", f"api_{idx}")))[:48]
        clean.append(
            {
                "name_suffix": suffix or f"api_{idx}",
                "base": base,
                "transforms": transforms,
                "hypothesis": str(item.get("hypothesis", ""))[:600],
            }
        )
    return clean[:5]


def variant_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["variants"],
        "properties": {
            "variants": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name_suffix", "base", "transforms", "hypothesis"],
                    "properties": {
                        "name_suffix": {"type": "string"},
                        "base": {"type": "string", "enum": ALLOWED_BASES},
                        "transforms": {
                            "type": "array",
                            "minItems": 1,
                            "items": {"type": "string", "enum": ALLOWED_TRANSFORMS},
                        },
                        "hypothesis": {"type": "string"},
                    },
                },
            }
        },
    }


def build_gdn_decode_prompt(
    workspace: pathlib.Path,
    framework_root: pathlib.Path,
    *,
    baseline_solution: str,
    strategy: str,
    hypothesis: str,
    branch_packet: dict[str, Any] | None = None,
    profile_hint: dict[str, Any] | None = None,
) -> str:
    source = load_json(workspace / SOLUTION_DIR / f"{baseline_solution}.json")["sources"][0]["content"]
    skills = join_existing_texts(
        [
            (framework_root / "skills/workflow/init_base_strategy_injection.md", 1800),
            (framework_root / "skills/workflow/ncu_guided_micro_tuning.md", 1800),
            (framework_root / "skills/search/doc_retrieval_and_self_reflection.md", 1800),
            (framework_root / "skills/operator/gdn_decode_memory_bound.md", 2200),
            (framework_root / "skills/operator/gdn_decode_warp_row_mapping.md", 2200),
            (framework_root / "skills/operator/cutlass_cute_kernel_design.md", 1800),
            (framework_root / "skills/hardware/sm100_tensor_core_and_tma.md", 1800),
            (framework_root / "skills/hardware/ncu_metric_thresholds_b200.md", 1600),
            (framework_root / "skills/hardware/b200_ncu_interpretation.md", 1600),
            (framework_root / "skills/search/profile_guided_iteration.md", 1600),
            (framework_root / "skills/debugging/flashinfer_bench_correctness_debug.md", 1800),
            (framework_root / "skills/flashinfer_bench/gdn_task_contract.md", 1600),
        ]
    )
    docs = join_existing_texts(
        [
            (framework_root / "docs/workflows/DUAL_WORKFLOW_INIT_AND_NCU_TUNING.md", 1800),
            (framework_root / "docs/hardware/blackwell/B200_SM100_OPTIMIZATION_NOTES.md", 1800),
            (framework_root / "docs/reference/cutlass/CUTLASS_CUTE_B200_NOTES.md", 1800),
            (framework_root / "docs/operators/gdn/GDN_B200_PLAYBOOK.md", 1800),
        ]
    )
    packet_excerpt = json.dumps(branch_packet or {}, ensure_ascii=False, indent=2)[:4000]
    profile_excerpt = json.dumps(profile_hint or {}, ensure_ascii=False, indent=2)[:2000]
    return textwrap.dedent(
        f"""
        You are choosing one safe candidate branch for FlashInfer-Bench GDN decode.
        Return JSON only.

        Task:
        - task: `{ROOT_TASK}`
        - current baseline/incumbent: `{baseline_solution}`
        - current strategy hint: `{strategy}`
        - current hypothesis: {hypothesis}
        - preserve official contract, dtypes, output/new_state semantics, and k-last state layout
        - prefer correctness-preserving candidates first

        Allowed bases:
        - gdn_decode_cuda_warp4
        - gdn_decode_cuda_warp8
        - gdn_decode_cuda_warp16

        Allowed transforms:
        - fma_update
        - launch_bounds
        - fast_exp

        Return exactly:
        {{
          "variants": [
            {{
              "name_suffix": "short_snake_case",
              "base": "gdn_decode_cuda_warp8",
              "transforms": ["fma_update"],
              "hypothesis": "short reason"
            }}
          ]
        }}

        Branch packet excerpt:
        {packet_excerpt}

        Profile hint:
        {profile_excerpt}

        Relevant skills:
        {skills}

        Relevant docs:
        {docs}

        Parent source excerpt:
        ```cuda
        {source[:9000]}
        ```
        """
    ).strip()
