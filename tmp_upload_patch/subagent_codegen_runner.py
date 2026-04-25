#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

from gdn_decode_candidate_lib import SUPPORTED_STRATEGIES, write_variant_payload
from providers import common
from providers.codex_runner import call_codex
from providers.deterministic_runner import generate_variant as generate_deterministic_variant
from providers.gpt54_runner import call_gpt54


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def select_variant(variants: list[dict[str, Any]], preferred_base: str, preferred_strategy: str | None = None) -> dict[str, Any]:
    if not variants:
        raise ValueError("no variants available")
    if preferred_strategy:
        for variant in variants:
            if variant.get("base") == preferred_base and preferred_strategy in variant.get("transforms", []):
                return variant
        for variant in variants:
            if preferred_strategy in variant.get("transforms", []):
                return variant
    for variant in variants:
        if variant.get("base") == preferred_base and "launch_bounds" in variant.get("transforms", []):
            return variant
    for variant in variants:
        if variant.get("base") == preferred_base:
            return variant
    return variants[0]


def run_provider(
    *,
    generator: str,
    prompt: str,
    out_dir: Path,
    framework_root: Path,
    baseline_solution: str,
    strategy: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if generator == "deterministic":
        variant = generate_deterministic_variant(strategy=strategy, baseline_solution=baseline_solution)
        record = {"provider": {"name": "deterministic"}, "attempted": True, "status": "ok", "variant_count": 1}
        return record, [variant]
    if generator == "gpt-5.4":
        return call_gpt54(prompt=prompt, out_dir=out_dir)
    if generator == "codex":
        return call_codex(prompt=prompt, out_dir=out_dir, cwd=framework_root)
    raise ValueError(f"unsupported generator `{generator}`")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate candidate JSON via deterministic/codex/gpt-5.4 provider.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--baseline-solution", required=True)
    parser.add_argument("--generator", default="deterministic")
    parser.add_argument("--fallback-generator", default="deterministic")
    parser.add_argument("--branch-packet")
    parser.add_argument("--profile-json")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--meta-json", required=True)
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    workspace = Path(args.workspace).resolve()
    branch_packet = load_json(Path(args.branch_packet).resolve()) if args.branch_packet else {}
    hypothesis = str(branch_packet.get("hypothesis") or "")
    profile_hint = load_json(Path(args.profile_json).resolve()) if args.profile_json else {}
    provider_dir = Path(args.meta_json).resolve().parent / "provider"
    prompt = common.build_gdn_decode_prompt(
        workspace,
        framework_root,
        baseline_solution=args.baseline_solution,
        strategy=args.strategy,
        hypothesis=hypothesis,
        branch_packet=branch_packet,
        profile_hint=profile_hint,
    )
    (provider_dir / "prompt.md").parent.mkdir(parents=True, exist_ok=True)
    (provider_dir / "prompt.md").write_text(prompt)

    primary_record, variants = run_provider(
        generator=args.generator,
        prompt=prompt,
        out_dir=provider_dir / args.generator,
        framework_root=framework_root,
        baseline_solution=args.baseline_solution,
        strategy=args.strategy,
    )
    fallback_used = False
    fallback_record: dict[str, Any] | None = None
    if not variants and args.fallback_generator and args.fallback_generator != args.generator:
        fallback_used = True
        fallback_record, variants = run_provider(
            generator=args.fallback_generator,
            prompt=prompt,
            out_dir=provider_dir / args.fallback_generator,
            framework_root=framework_root,
            baseline_solution=args.baseline_solution,
            strategy=args.strategy,
        )
    provider_record = fallback_record if fallback_record else primary_record
    if not variants:
        raise RuntimeError(f"provider `{args.generator}` returned no usable variants")

    selected = select_variant(variants, args.baseline_solution, args.strategy)
    strategy_meta = SUPPORTED_STRATEGIES.get(args.strategy, {})
    if strategy_meta.get("requires_source_replacement"):
        if args.strategy not in selected.get("transforms", []):
            raise RuntimeError(
                f"provider did not return the selected non-repeated strategy `{args.strategy}`; "
                f"got transforms {selected.get('transforms')}"
            )
        if not selected.get("source_replacement"):
            raise RuntimeError(f"provider selected `{args.strategy}` but did not include source_replacement")
    candidate_name = f"gdn_decode_{args.generator}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{selected['name_suffix']}"
    metadata = write_variant_payload(
        workspace,
        variant=selected,
        candidate_name=candidate_name,
        out_json=Path(args.out_json).resolve(),
        author=f"ako4all-v2-{args.generator}",
    )
    meta_payload = {
        **metadata,
        "task": args.task,
        "strategy": args.strategy,
        "generator": args.generator,
        "fallback_used": fallback_used,
        "provider_record": provider_record,
        "primary_provider_record": primary_record,
        "fallback_provider_record": fallback_record,
        "selected_variant": selected,
        "all_variants": variants,
        "branch_packet": str(Path(args.branch_packet).resolve()) if args.branch_packet else None,
        "profile_json": str(Path(args.profile_json).resolve()) if args.profile_json else None,
        "prompt_path": str((provider_dir / "prompt.md").resolve()),
    }
    write_json(Path(args.meta_json).resolve(), meta_payload)
    print(json.dumps(meta_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
