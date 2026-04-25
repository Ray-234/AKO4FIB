#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import retrieve_docs


STRATEGY_LIBRARY: dict[str, dict[str, Any]] = {
    "fma_launchbounds": {
        "mutation_id": "D01/D11",
        "title": "FMA state update plus launch bounds",
        "keywords": ["gdn", "decode", "fma", "launch bounds", "state update", "occupancy"],
        "signals": ["memory_bound", "low_occupancy"],
        "aliases": ["fma_update", "launch_bounds", "d01_one_kernel_full_step_fusion", "gdn_decode_memory_bound_state_fusion"],
        "requires_source_replacement": False,
        "risk": "low",
    },
    "d02_k_last_thread_mapping": {
        "mutation_id": "D02",
        "title": "K-last contiguous thread mapping",
        "keywords": ["gdn", "decode", "k-last", "coalesced", "state layout", "thread mapping"],
        "signals": ["memory_bound", "uncoalesced_io"],
        "aliases": ["k_last_thread_mapping", "warp_row_mapping"],
        "requires_source_replacement": True,
        "risk": "medium",
    },
    "d03_gva_reuse": {
        "mutation_id": "D03",
        "title": "GVA q/k reuse across value heads",
        "keywords": ["gdn", "decode", "gva", "q k reuse", "value heads", "load reuse"],
        "signals": ["memory_bound", "low_l2_reuse"],
        "aliases": ["d03_gva_reuse_qk_across_v_heads", "gva_reuse_qk_across_v_heads"],
        "requires_source_replacement": True,
        "risk": "medium",
    },
    "d04_smem_swizzle_state_tile": {
        "mutation_id": "D04",
        "title": "Shared-memory state tile staging and swizzle",
        "keywords": ["gdn", "decode", "shared memory", "swizzle", "bank conflict", "state tile"],
        "signals": ["memory_bound", "bank_conflict", "low_l2_reuse"],
        "aliases": ["d04_smem_swizzle", "smem_swizzle_state_tile"],
        "requires_source_replacement": True,
        "risk": "high",
    },
    "d05_vectorized_state_rw": {
        "mutation_id": "D05",
        "title": "Vectorized state load/store",
        "keywords": ["gdn", "decode", "vectorized", "state load", "state store", "coalesced"],
        "signals": ["memory_bound", "uncoalesced_io", "low_l2_reuse"],
        "aliases": ["d05_vectorized_state_load_store", "vectorized_state_load_store"],
        "requires_source_replacement": True,
        "risk": "medium",
    },
    "d06_prefetch_double_buffer": {
        "mutation_id": "D06",
        "title": "Prefetch or double-buffer next state tile",
        "keywords": ["gdn", "decode", "prefetch", "double buffer", "state tile", "latency hiding"],
        "signals": ["memory_bound", "latency_hiding"],
        "aliases": ["d06_prefetch_next_tile", "prefetch_next_tile"],
        "requires_source_replacement": True,
        "risk": "high",
    },
    "d07_persistent_decode_scheduler": {
        "mutation_id": "D07",
        "title": "Persistent decode scheduler",
        "keywords": ["gdn", "decode", "persistent kernel", "scheduler", "small batch", "launch overhead"],
        "signals": ["small_batch_latency", "launch_overhead"],
        "aliases": ["d07_persistent_scheduler", "persistent_kernel"],
        "requires_source_replacement": True,
        "risk": "high",
    },
    "d08_warp_specialization": {
        "mutation_id": "D08",
        "title": "Warp-specialized load/compute/store pipeline",
        "keywords": ["gdn", "decode", "warp specialization", "load compute store", "pipeline"],
        "signals": ["latency_hiding", "scheduler_stall"],
        "aliases": ["d08_warp_specialization_load_compute_store", "warp_specialization_load_compute_store"],
        "requires_source_replacement": True,
        "risk": "high",
    },
    "d09_output_accum_fusion": {
        "mutation_id": "D09",
        "title": "Output accumulation fused with state update",
        "keywords": ["gdn", "decode", "output accumulation", "updated state", "fusion", "state reread"],
        "signals": ["memory_bound", "redundant_io"],
        "aliases": ["d09_output_accumulate_during_update", "output_accumulate_during_update"],
        "requires_source_replacement": True,
        "risk": "low",
    },
    "d10_batch_regime_specialization": {
        "mutation_id": "D10",
        "title": "Batch-regime specialization",
        "keywords": ["gdn", "decode", "batch regime", "small batch", "large batch", "specialization"],
        "signals": ["small_batch_latency", "batch_regression"],
        "aliases": ["batch_regime_specialization"],
        "requires_source_replacement": True,
        "risk": "medium",
    },
    "d11_register_pressure_control": {
        "mutation_id": "D11",
        "title": "Register pressure and occupancy control",
        "keywords": ["gdn", "decode", "register pressure", "occupancy", "launch bounds", "spills"],
        "signals": ["low_occupancy", "register_pressure", "scheduler_stall"],
        "aliases": ["register_pressure_control", "launch_bounds_tuning"],
        "requires_source_replacement": True,
        "risk": "medium",
    },
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"raw": line})
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def normalize_id(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def expand_aliases(ids: set[str]) -> set[str]:
    expanded = set(ids)
    changed = True
    while changed:
        changed = False
        for strategy, meta in STRATEGY_LIBRARY.items():
            aliases = {normalize_id(strategy), *(normalize_id(x) for x in meta.get("aliases", []))}
            if expanded & aliases and not aliases <= expanded:
                expanded |= aliases
                changed = True
    return expanded


def collect_used_strategy_ids(
    *,
    framework_root: Path,
    task: str,
    manifest: dict[str, Any],
    history: list[dict[str, Any]],
    worker_attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    injected: set[str] = set()
    attempted: set[str] = set()
    committed: set[str] = set()

    for item in manifest.get("injected_strategies", []) or []:
        if isinstance(item, dict):
            injected.add(normalize_id(item.get("id")))
            injected.add(normalize_id(item.get("strategy")))
            injected.add(normalize_id(item.get("mutation_id")))
        else:
            injected.add(normalize_id(item))

    strategy_lock = framework_root / "tasks" / task / "init" / "strategy_lock.json"
    if strategy_lock.exists():
        try:
            lock = load_json(strategy_lock)
            for item in lock.get("locked_strategies", []) or []:
                injected.add(normalize_id(item.get("id") if isinstance(item, dict) else item))
        except Exception:  # noqa: BLE001
            pass

    for row in [*history, *worker_attempts]:
        attempted.add(normalize_id(row.get("strategy")))
        branch_packet = row.get("branch_packet")
        if branch_packet:
            try:
                packet = load_json(Path(str(branch_packet)))
                attempted.add(normalize_id(packet.get("strategy")))
                plan = packet.get("strategy_plan") or {}
                attempted.add(normalize_id(plan.get("selected_strategy")))
            except Exception:  # noqa: BLE001
                pass

    commits_dir = framework_root / "tasks" / task / "lineage" / "commits"
    if commits_dir.exists():
        for path in sorted(commits_dir.glob("*.json")):
            try:
                commit = load_json(path)
            except Exception:  # noqa: BLE001
                continue
            committed.add(normalize_id(commit.get("strategy")))
            packet_path = commit.get("branch_packet")
            if packet_path:
                try:
                    packet = load_json(Path(str(packet_path)))
                    committed.add(normalize_id(packet.get("strategy")))
                    plan = packet.get("strategy_plan") or {}
                    committed.add(normalize_id(plan.get("selected_strategy")))
                except Exception:  # noqa: BLE001
                    pass

    injected = {x for x in injected if x}
    attempted = {x for x in attempted if x}
    committed = {x for x in committed if x}
    used = expand_aliases(injected | attempted | committed)
    return {
        "injected_strategy_ids": sorted(expand_aliases(injected)),
        "attempted_strategy_ids": sorted(expand_aliases(attempted)),
        "committed_strategy_ids": sorted(expand_aliases(committed)),
        "used_strategy_ids": sorted(used),
    }


def normalize_metric_fraction(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number > 1.5:
        return number / 100.0
    return number


def profile_signals(latest_profile: dict[str, Any] | None, attempts: list[dict[str, Any]]) -> list[str]:
    if not latest_profile:
        return ["profile_missing", "memory_bound"]
    signals: set[str] = set()
    bottleneck = normalize_id(latest_profile.get("bottleneck"))
    metrics = latest_profile.get("metrics") or {}
    if "memory" in bottleneck:
        signals.add("memory_bound")
    if "latency" in bottleneck:
        signals.add("small_batch_latency")
    dram = normalize_metric_fraction(metrics.get("dram_throughput_pct"))
    if dram is not None and dram >= 0.70:
        signals.add("memory_bound")
    occupancy = normalize_metric_fraction(metrics.get("occupancy") or metrics.get("sm__warps_active.avg.pct_of_peak_sustained_active"))
    if occupancy is not None and occupancy <= 0.55:
        signals.add("low_occupancy")
    l2_hit = normalize_metric_fraction(metrics.get("l2_hit_rate") or metrics.get("lts__t_sector_hit_rate.pct"))
    if l2_hit is not None and l2_hit <= 0.65:
        signals.add("low_l2_reuse")
    eligible = metrics.get("eligible_warps_per_cycle") or metrics.get("smsp__warps_eligible.avg.per_cycle_active")
    try:
        if eligible is not None and float(eligible) <= 3.0:
            signals.add("scheduler_stall")
    except (TypeError, ValueError):
        pass
    registers = metrics.get("registers_per_thread") or metrics.get("launch__registers_per_thread")
    try:
        if registers is not None and float(registers) >= 96.0:
            signals.add("register_pressure")
    except (TypeError, ValueError):
        pass
    if attempts:
        recent_reasons = " ".join(str(item.get("reason", "")) for item in attempts[-3:]).lower()
        if "batch" in recent_reasons and "regression" in recent_reasons:
            signals.add("batch_regression")
        if "duplicate" in recent_reasons or "does not meet min accept" in recent_reasons:
            signals.add("diversify")
        last = attempts[-1]
        speedup = last.get("geomean_speedup")
        try:
            if speedup is not None and float(speedup) <= 1.0:
                signals.add("diversify")
        except (TypeError, ValueError):
            pass
    if not signals:
        signals.add("profile_unknown")
    return sorted(signals)


def retrieve_snippets(framework_root: Path, query: str, top_k: int = 6) -> list[dict[str, Any]]:
    roots = [framework_root / "docs", framework_root / "skills", framework_root / "prompts"]
    results: list[dict[str, Any]] = []
    for root in roots:
        if not root.exists():
            continue
        if shutil.which("rg"):
            results.extend(retrieve_docs.rg_search(root, query, top_k))
        else:
            results.extend(retrieve_docs.grep_fallback(root, query, top_k))
    results.sort(key=lambda x: (-int(x.get("score", 0)), str(x.get("path", "")), int(x.get("line", 0))))
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for item in results:
        key = (str(item.get("path")), int(item.get("line", 0)))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= top_k:
            break
    return deduped


def strategy_query(strategy_id: str, meta: dict[str, Any], signals: list[str], latest_profile: dict[str, Any] | None) -> str:
    recommendations = " ".join(str(x) for x in (latest_profile or {}).get("recommendations", [])[:3])
    return " ".join(
        [
            "gdn decode flashinfer",
            strategy_id,
            str(meta.get("mutation_id", "")),
            " ".join(str(x) for x in meta.get("keywords", [])),
            " ".join(signals),
            recommendations,
        ]
    )


def score_strategy(
    *,
    strategy_id: str,
    meta: dict[str, Any],
    signals: list[str],
    used_ids: set[str],
    doc_snippets: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[float, list[str], str | None]:
    normalized = normalize_id(strategy_id)
    aliases = {normalize_id(x) for x in meta.get("aliases", [])}
    blocked_by = sorted((used_ids & ({normalized} | aliases)))
    if blocked_by:
        return -999.0, [f"blocked: already injected/attempted/committed via {blocked_by[0]}"], "already_used"

    score = 0.0
    reasons: list[str] = []
    meta_signals = {normalize_id(x) for x in meta.get("signals", [])}
    signal_overlap = meta_signals & {normalize_id(x) for x in signals}
    if signal_overlap:
        delta = 3.0 * len(signal_overlap)
        score += delta
        reasons.append("profile signal match: " + ", ".join(sorted(signal_overlap)))
    if "memory_bound" in signals and normalize_id(manifest.get("bottleneck_model", {}).get("primary")) == "memory_bound_state_traffic":
        score += 1.0
        reasons.append("manifest primary bottleneck is memory-bound state traffic")
    if doc_snippets:
        score += min(2.0, sum(float(item.get("score", 0)) for item in doc_snippets) * 0.15)
        reasons.append(f"retrieved {len(doc_snippets)} supporting markdown/KB snippets")
    risk = str(meta.get("risk", "medium"))
    if risk == "low":
        score += 0.6
        reasons.append("low-risk mutation")
    elif risk == "high":
        score -= 0.5
        reasons.append("high-risk mutation; require stronger evidence")
    if "diversify" in signals:
        score += 0.8
        reasons.append("recent attempts plateaued, prefer a new strategy surface")
    return score, reasons, None


def plan_next_strategy(
    *,
    framework_root: Path,
    task: str,
    manifest: dict[str, Any],
    history: list[dict[str, Any]],
    worker_attempts: list[dict[str, Any]],
    latest_profile: dict[str, Any] | None = None,
    supervisor_hint: dict[str, Any] | None = None,
    top_k_docs: int = 6,
) -> dict[str, Any]:
    used = collect_used_strategy_ids(
        framework_root=framework_root,
        task=task,
        manifest=manifest,
        history=history,
        worker_attempts=worker_attempts,
    )
    used_ids = {normalize_id(x) for x in used["used_strategy_ids"]}
    signals = profile_signals(latest_profile, worker_attempts)
    hinted = {normalize_id(item.get("id")) for item in (supervisor_hint or {}).get("new_directions", []) if isinstance(item, dict)}

    candidates: list[dict[str, Any]] = []
    for strategy_id, meta in STRATEGY_LIBRARY.items():
        query = strategy_query(strategy_id, meta, signals, latest_profile)
        doc_snippets = retrieve_snippets(framework_root, query, top_k=top_k_docs)
        score, reasons, blocked_reason = score_strategy(
            strategy_id=strategy_id,
            meta=meta,
            signals=signals,
            used_ids=used_ids,
            doc_snippets=doc_snippets,
            manifest=manifest,
        )
        if normalize_id(strategy_id) in hinted or hinted & {normalize_id(x) for x in meta.get("aliases", [])}:
            score += 2.5
            reasons.append("supervisor hinted this direction")
        candidates.append(
            {
                "strategy": strategy_id,
                "mutation_id": meta.get("mutation_id"),
                "title": meta.get("title"),
                "requires_source_replacement": meta.get("requires_source_replacement", False),
                "risk": meta.get("risk"),
                "score": score,
                "blocked": blocked_reason is not None,
                "blocked_reason": blocked_reason,
                "reasons": reasons,
                "query": query,
                "doc_snippets": doc_snippets,
            }
        )

    candidates.sort(key=lambda item: (-float(item["score"]), str(item["strategy"])))
    available = [item for item in candidates if not item["blocked"]]
    selected = available[0] if available else candidates[0]
    return {
        "created_at": dt.datetime.now().isoformat(),
        "task": task,
        "phase": "profile_doc_strategy_selection",
        "latest_profile_source": (latest_profile or {}).get("source"),
        "profile_bottleneck": (latest_profile or {}).get("bottleneck"),
        "profile_signals": signals,
        **used,
        "supervisor_hint": supervisor_hint or {},
        "selected_strategy": selected["strategy"],
        "selected_mutation_id": selected.get("mutation_id"),
        "selected_query": selected.get("query"),
        "selected_doc_snippets": selected.get("doc_snippets", []),
        "selected_requires_source_replacement": selected.get("requires_source_replacement", False),
        "selection_rationale": selected.get("reasons", []),
        "exhausted_all_new_strategies": not bool(available),
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan the next non-repeated strategy from profile + docs + strategy memory.")
    parser.add_argument("--framework-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--task", required=True)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--history-jsonl")
    parser.add_argument("--attempts-jsonl")
    parser.add_argument("--profile-json")
    parser.add_argument("--supervisor-json")
    parser.add_argument("--out-json")
    args = parser.parse_args()

    framework_root = Path(args.framework_root).resolve()
    result = plan_next_strategy(
        framework_root=framework_root,
        task=args.task,
        manifest=load_json(Path(args.manifest_json).resolve()),
        history=load_jsonl(Path(args.history_jsonl).resolve()) if args.history_jsonl else [],
        worker_attempts=load_jsonl(Path(args.attempts_jsonl).resolve()) if args.attempts_jsonl else [],
        latest_profile=load_json(Path(args.profile_json).resolve()) if args.profile_json else None,
        supervisor_hint=load_json(Path(args.supervisor_json).resolve()) if args.supervisor_json else None,
    )
    if args.out_json:
        write_json(Path(args.out_json).resolve(), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
