#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from typing import Any


ROOT_TASK = "gdn_decode_qk4_v8_d128_k_last"
SOLUTION_DIR = pathlib.Path("smoke_dataset/solutions/cuda_gdn")
BASELINE_PARENT = "gdn_decode_cuda_warp8"


DEFAULT_VARIANTS = [
    {
        "name_suffix": "fma_warp8",
        "base": "gdn_decode_cuda_warp8",
        "transforms": ["fma_update"],
        "hypothesis": "Fold remove/update into fmaf(k, new_v-old_v, old_state) to reduce arithmetic instructions without changing memory traffic.",
    },
    {
        "name_suffix": "fma_launchbounds_warp8",
        "base": "gdn_decode_cuda_warp8",
        "transforms": ["fma_update", "launch_bounds"],
        "hypothesis": "Keep warp-row mapping and add launch bounds to help register/occupancy decisions on fixed 256-thread blocks.",
    },
    {
        "name_suffix": "fma_fastmath_warp8",
        "base": "gdn_decode_cuda_warp8",
        "transforms": ["fma_update", "fast_exp"],
        "hypothesis": "Use approximate device exponentials for gate computation while preserving FP32 state update.",
    },
    {
        "name_suffix": "fma_warp4",
        "base": "gdn_decode_cuda_warp4",
        "transforms": ["fma_update"],
        "hypothesis": "Apply the arithmetic simplification to the 4-row block mapping, which was competitive for small batches.",
    },
    {
        "name_suffix": "fma_warp16",
        "base": "gdn_decode_cuda_warp16",
        "transforms": ["fma_update"],
        "hypothesis": "Apply the arithmetic simplification to the 16-row block mapping, which was best among earlier large-batch variants.",
    },
]


def load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def read_text_if_exists(path: pathlib.Path, max_chars: int = 8000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(errors="ignore")
    return text[:max_chars]


def extract_response_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    chunks: list[str] = []
    for item in data.get("output", []) or []:
        for content in item.get("content", []) or []:
            text = content.get("text")
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks)


def json_from_text(text: str) -> dict | None:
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


def call_gpt54_api(prompt: str, out_dir: pathlib.Path, timeout: int = 240, max_output_tokens: int = 4096) -> tuple[dict, list[dict]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    provider = {
        "model_provider": "OpenAI",
        "base_url": "https://ccmaxshop.de5.net",
        "wire_api": "responses",
        "model": "gpt-5.4",
        "review_model": "gpt-5.4",
        "model_reasoning_effort": "xhigh",
        "disable_response_storage": True,
        "network_access": "enabled",
        "model_context_window": 1000000,
        "model_auto_compact_token_limit": 900000,
    }
    api_record: dict[str, Any] = {"provider": provider, "attempted": bool(api_key), "status": "not_attempted"}
    if not api_key:
        api_record["status"] = "missing_api_key"
        return api_record, []

    payload = {
        "model": "gpt-5.4",
        "input": prompt,
        "reasoning": {"effort": "xhigh"},
        "store": False,
        "max_output_tokens": max_output_tokens,
    }
    write_json(out_dir / "api_request_redacted.json", {**payload, "input": prompt[:12000]})
    req = urllib.request.Request(
        provider["base_url"] + "/v1/responses",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "User-Agent": "OpenAI/Python responses",
        },
        method="POST",
    )
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
        elapsed = time.time() - started
        data = json.loads(raw)
        text = extract_response_text(data)
        (out_dir / "api_response_text.md").write_text(text)
        write_json(
            out_dir / "api_response_meta.json",
            {"id": data.get("id"), "model": data.get("model"), "elapsed_seconds": elapsed, "usage": data.get("usage")},
        )
        parsed = json_from_text(text)
        variants = parsed.get("variants", []) if isinstance(parsed, dict) else []
        api_record.update({"status": "ok", "elapsed_seconds": elapsed, "variant_count": len(variants)})
        return api_record, sanitize_variants(variants)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")[:2000]
        api_record.update({"status": "http_error", "code": exc.code, "body": body, "elapsed_seconds": time.time() - started})
        write_json(out_dir / "api_error.json", api_record)
        return api_record, []
    except Exception as exc:  # noqa: BLE001
        api_record.update({"status": type(exc).__name__, "error": str(exc)[:2000], "elapsed_seconds": time.time() - started})
        write_json(out_dir / "api_error.json", api_record)
        return api_record, []


def sanitize_variants(variants: Any) -> list[dict]:
    allowed_bases = {"gdn_decode_cuda_warp4", "gdn_decode_cuda_warp8", "gdn_decode_cuda_warp16"}
    allowed_transforms = {"fma_update", "launch_bounds", "fast_exp"}
    clean: list[dict] = []
    if not isinstance(variants, list):
        return clean
    for idx, item in enumerate(variants):
        if not isinstance(item, dict):
            continue
        base = item.get("base")
        transforms = item.get("transforms", [])
        if base not in allowed_bases or not isinstance(transforms, list):
            continue
        transforms = [x for x in transforms if x in allowed_transforms]
        if not transforms:
            continue
        suffix = re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("name_suffix", f"api_{idx}")))[:48]
        clean.append(
            {
                "name_suffix": suffix,
                "base": base,
                "transforms": transforms,
                "hypothesis": str(item.get("hypothesis", ""))[:600],
            }
        )
    return clean[:5]


def make_prompt(workspace: pathlib.Path, framework_root: pathlib.Path) -> str:
    source = load_json(workspace / SOLUTION_DIR / f"{BASELINE_PARENT}.json")["sources"][0]["content"]
    previous = read_text_if_exists(workspace / "gdn_decode_variant_results.json", 12000)
    skills = "\n\n".join(
        [
            read_text_if_exists(framework_root / "skills/operator/gdn_decode_memory_bound.md", 3000),
            read_text_if_exists(framework_root / "skills/operator/gdn_decode_warp_row_mapping.md", 3000),
            read_text_if_exists(framework_root / "skills/debugging/flashinfer_bench_correctness_debug.md", 3000),
        ]
    )
    return textwrap.dedent(
        f"""
        You are a CUDA kernel optimization subagent for FlashInfer-Bench GDN decode.

        Required model config:
        - model: gpt-5.4
        - reasoning effort: xhigh
        - store: false

        Task:
        - Optimize `gdn_decode_qk4_v8_d128_k_last` on a 4090 practice server, with B200 migration in mind.
        - Preserve the FlashInfer-Bench destination-passing signature, tensor dtypes, output shape, and k-last state layout.
        - The parent kernel uses one warp per K=128 state row.

        You must return JSON only, no markdown:
        {{
          "variants": [
            {{
              "name_suffix": "short_snake_case",
              "base": "gdn_decode_cuda_warp8",
              "transforms": ["fma_update"],
              "hypothesis": "why this should help"
            }}
          ]
        }}

        Allowed bases:
        - gdn_decode_cuda_warp4
        - gdn_decode_cuda_warp8
        - gdn_decode_cuda_warp16

        Allowed transforms:
        - fma_update: replace old_state - k*old_v + k*new_v with fmaf(k, new_v-old_v, old_state)
        - launch_bounds: add CUDA launch bounds for the fixed block size
        - fast_exp: use approximate __expf for gate exponentials

        Current benchmark summary:
        {previous}

        Relevant skills:
        {skills}

        Parent source excerpt:
        ```cuda
        {source[:9000]}
        ```
        """
    ).strip()


def make_compact_prompt(workspace: pathlib.Path) -> str:
    previous = read_text_if_exists(workspace / "gdn_decode_variant_results.json", 9000)
    return textwrap.dedent(
        f"""
        You are choosing CUDA optimization branches for FlashInfer-Bench GDN decode.
        Return JSON only, no markdown.

        Model/runtime requirement:
        - model: gpt-5.4
        - reasoning effort: xhigh
        - store: false

        Task:
        - `gdn_decode_qk4_v8_d128_k_last`
        - Parent solution: `gdn_decode_cuda_warp8`
        - GPU now: RTX 4090 / sm_89
        - Future target: B200 / sm_100a
        - Bottleneck model: memory-bound state update, one warp per K=128 state row.
        - Preserve signature, dtypes, output/new_state semantics, and k-last state layout.

        Allowed bases:
        - gdn_decode_cuda_warp4
        - gdn_decode_cuda_warp8
        - gdn_decode_cuda_warp16

        Allowed transforms:
        - fma_update: replace old_state - k*old_v + k*new_v with fmaf(k, new_v-old_v, old_state)
        - launch_bounds: add CUDA launch bounds for fixed block size
        - fast_exp: use approximate __expf for gate exponentials

        Return exactly:
        {{
          "variants": [
            {{
              "name_suffix": "short_snake_case",
              "base": "gdn_decode_cuda_warp8",
              "transforms": ["fma_update", "launch_bounds"],
              "hypothesis": "short reason"
            }}
          ]
        }}

        Constraints:
        - Choose 3 variants.
        - Prefer correctness-preserving variants first.
        - Do not invent transforms outside the allowed list.
        - At least one variant should be conservative.

        Previous measured variants:
        {previous}
        """
    ).strip()


def make_micro_prompt() -> str:
    return textwrap.dedent(
        """
        Return JSON only.
        You are choosing 3 CUDA optimization branches for FlashInfer-Bench `gdn_decode_qk4_v8_d128_k_last`.
        Use model gpt-5.4 with xhigh reasoning. The kernel is memory-bound and uses one warp per K=128 state row.

        Allowed bases:
        - gdn_decode_cuda_warp4
        - gdn_decode_cuda_warp8
        - gdn_decode_cuda_warp16

        Allowed transforms:
        - fma_update
        - launch_bounds
        - fast_exp

        Prefer correctness-preserving branches. Do not invent new transform names.
        Return exactly:
        {"variants":[{"name_suffix":"short_snake_case","base":"gdn_decode_cuda_warp8","transforms":["fma_update"],"hypothesis":"short reason"}]}
        """
    ).strip()


def transform_source(source: str, transforms: list[str]) -> str:
    out = source
    if "fma_update" in transforms:
        old = textwrap.dedent(
            """
                const float state_remove = k_vals[i] * old_v;
                const float state_update = k_vals[i] * new_v;
                const float ns = old_states[i] - state_remove + state_update;
            """
        ).strip()
        new = "    const float ns = fmaf(k_vals[i], new_v - old_v, old_states[i]);"
        if old in out:
            out = out.replace(old, new)
    if "launch_bounds" in transforms:
        out = re.sub(
            r"__global__ void (gdn_decode_[a-zA-Z0-9_]+_kernel)\(",
            "__global__ void\n__launch_bounds__(ROWS_PER_BLOCK * WARP_SIZE, 2)\n\\1(",
            out,
            count=1,
        )
    if "fast_exp" in transforms:
        out = out.replace("expf(-expf(A_log[hv]) * softplus_stable(x))", "__expf(-__expf(A_log[hv]) * softplus_stable(x))")
        out = out.replace("expf(-x)", "__expf(-x)")
    return out


def create_candidate(workspace: pathlib.Path, variant: dict, prefix: str) -> dict:
    base_name = variant["base"]
    src_json_path = workspace / SOLUTION_DIR / f"{base_name}.json"
    payload = load_json(src_json_path)
    candidate_name = f"gdn_decode_{prefix}_{variant['name_suffix']}"
    payload["name"] = candidate_name
    payload["author"] = "codex-gpt54-framework"
    payload["description"] = (
        f"Generated by AKO4ALL-v2 experiment. Base={base_name}. "
        f"Transforms={variant['transforms']}. Hypothesis={variant.get('hypothesis', '')}"
    )
    payload["sources"][0]["content"] = transform_source(payload["sources"][0]["content"], variant["transforms"])
    out_path = workspace / SOLUTION_DIR / f"{candidate_name}.json"
    write_json(out_path, payload)
    return {"name": candidate_name, "path": str(out_path), **variant}


def allocate_decode_outputs(batch_size: int, device: str = "cuda:0"):
    import torch

    return [
        torch.empty((batch_size, 1, 8, 128), device=device, dtype=torch.bfloat16),
        torch.empty((batch_size, 8, 128, 128), device=device, dtype=torch.float32),
    ]


def make_inputs(batch_size: int, device: str = "cuda:0"):
    import torch

    torch.manual_seed(20260423 + batch_size)
    q = torch.randn((batch_size, 1, 4, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((batch_size, 1, 4, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn((batch_size, 1, 8, 128), device=device, dtype=torch.bfloat16)
    state = torch.randn((batch_size, 8, 128, 128), device=device, dtype=torch.float32)
    A_log = torch.randn((8,), device=device, dtype=torch.float32)
    a = torch.randn((batch_size, 1, 8), device=device, dtype=torch.bfloat16)
    dt_bias = torch.randn((8,), device=device, dtype=torch.float32)
    b = torch.randn((batch_size, 1, 8), device=device, dtype=torch.bfloat16)
    scale = 1.0 / (128.0 ** 0.5)
    return [q, k, v, state, A_log, a, dt_bias, b, scale]


def time_cuda(fn, warmup: int, iters: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


def max_abs_pair(a, b) -> float:
    return float((a.float() - b.float()).abs().max().item())


def benchmark_candidates(workspace: pathlib.Path, candidate_names: list[str], batch_sizes: list[int], warmup: int, iters: int) -> dict:
    import torch
    from flashinfer_bench.compile import BuilderRegistry
    from flashinfer_bench.data import TraceSet

    ts = TraceSet.from_path(str(workspace / "smoke_dataset"))
    defn = ts.definitions[ROOT_TASK]
    registry = BuilderRegistry.get_instance()
    names = [BASELINE_PARENT] + candidate_names
    build_records: dict[str, dict] = {}
    runners = {}
    for name in names:
        try:
            runners[name] = registry.build(defn, ts._solution_by_name[name])
            build_records[name] = {"built": True}
        except Exception as exc:  # noqa: BLE001
            build_records[name] = {"built": False, "error": str(exc)[-4000:]}

    rows = []
    for batch_size in batch_sizes:
        inputs = make_inputs(batch_size)
        outputs = {}
        timings = {}
        for name in names:
            if name not in runners:
                continue
            outs = allocate_decode_outputs(batch_size)

            def run_runner(runner=runners[name], outs=outs):
                runner.call_destination_passing(*inputs, *outs)

            try:
                run_runner()
                torch.cuda.synchronize()
                timings[name] = time_cuda(run_runner, warmup=warmup, iters=iters)
                outputs[name] = [x.detach().clone() for x in outs]
            except Exception as exc:  # noqa: BLE001
                timings[name] = None
                build_records[name] = {**build_records.get(name, {}), "runtime_error": str(exc)[-4000:]}

        baseline_time = timings.get(BASELINE_PARENT)
        for name in candidate_names:
            row = {
                "batch_size": batch_size,
                "solution": name,
                "baseline_ms": baseline_time,
                "candidate_ms": timings.get(name),
                "speedup_vs_baseline": (baseline_time / timings[name]) if baseline_time and timings.get(name) else None,
                "output_max_abs_vs_baseline": max_abs_pair(outputs[name][0], outputs[BASELINE_PARENT][0]) if name in outputs and BASELINE_PARENT in outputs else None,
                "state_max_abs_vs_baseline": max_abs_pair(outputs[name][1], outputs[BASELINE_PARENT][1]) if name in outputs and BASELINE_PARENT in outputs else None,
            }
            rows.append(row)
        print(f"B={batch_size:>3} baseline={baseline_time}", flush=True)
        for name in candidate_names:
            cand = timings.get(name)
            speed = (baseline_time / cand) if baseline_time and cand else None
            print(f"  {name}: {cand} ms speedup={speed}", flush=True)

    summary = summarize(rows, candidate_names)
    return {"build_records": build_records, "rows": rows, "summary": summary}


def summarize(rows: list[dict], candidate_names: list[str]) -> list[dict]:
    out = []
    for name in candidate_names:
        these = [r for r in rows if r["solution"] == name and r.get("speedup_vs_baseline")]
        if not these:
            out.append({"solution": name, "status": "no_valid_timings"})
            continue
        logs = [math.log(max(r["speedup_vs_baseline"], 1e-9)) for r in these]
        gm = math.exp(sum(logs) / len(logs))
        best = max(these, key=lambda r: r["speedup_vs_baseline"])
        worst = min(these, key=lambda r: r["speedup_vs_baseline"])
        max_out = max((r["output_max_abs_vs_baseline"] or 0.0) for r in these)
        max_state = max((r["state_max_abs_vs_baseline"] or 0.0) for r in these)
        out.append(
            {
                "solution": name,
                "geomean_speedup_vs_baseline": gm,
                "best_batch": best["batch_size"],
                "best_speedup": best["speedup_vs_baseline"],
                "worst_batch": worst["batch_size"],
                "worst_speedup": worst["speedup_vs_baseline"],
                "max_output_abs": max_out,
                "max_state_abs": max_state,
            }
        )
    out.sort(key=lambda x: x.get("geomean_speedup_vs_baseline", 0.0), reverse=True)
    return out


def render_report(payload: dict) -> str:
    lines = [
        "# GPT-5.4/Codex GDN Decode Optimization Experiment",
        "",
        f"- created_at: `{payload['created_at']}`",
        f"- task: `{ROOT_TASK}`",
        f"- parent: `{BASELINE_PARENT}`",
        f"- api_status: `{payload['api_record'].get('status')}`",
        f"- api_model: `gpt-5.4`",
        f"- api_reasoning_effort: `xhigh`",
        f"- response_storage: `disabled/store=false`",
        "",
        "## Candidate Trajectory",
        "",
    ]
    for idx, cand in enumerate(payload["candidates"], 1):
        lines.extend(
            [
                f"{idx}. `{cand['name']}`",
                f"   - base: `{cand['base']}`",
                f"   - transforms: `{cand['transforms']}`",
                f"   - hypothesis: {cand.get('hypothesis', '')}",
            ]
        )
    lines.extend(["", "## Benchmark Summary", ""])
    summary = payload["benchmark"].get("summary", [])
    if summary:
        lines.append("| solution | geomean speedup | best batch | best speedup | worst batch | worst speedup | max output abs | max state abs |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in summary:
            lines.append(
                "| {solution} | {gm:.4f} | {bb} | {bs:.4f} | {wb} | {ws:.4f} | {mo:.6g} | {ms:.6g} |".format(
                    solution=item["solution"],
                    gm=item.get("geomean_speedup_vs_baseline", 0.0),
                    bb=item.get("best_batch", ""),
                    bs=item.get("best_speedup", 0.0),
                    wb=item.get("worst_batch", ""),
                    ws=item.get("worst_speedup", 0.0),
                    mo=item.get("max_output_abs", 0.0),
                    ms=item.get("max_state_abs", 0.0),
                )
            )
    lines.extend(["", "## Build Records", ""])
    for name, record in payload["benchmark"].get("build_records", {}).items():
        lines.append(f"- `{name}`: `{record.get('built')}`")
        if record.get("error"):
            lines.append(f"  compile error tail: `{record['error'][:300]}`")
        if record.get("runtime_error"):
            lines.append(f"  runtime error tail: `{record['runtime_error'][:300]}`")
    lines.extend(["", "## Interpretation", ""])
    if payload["api_record"].get("status") != "ok":
        lines.append(
            "GPT-5.4 API was attempted with `reasoning.effort=xhigh`, but the provider endpoint did not return a usable response. "
            "The framework therefore used the Codex fallback transform set and recorded the API error separately."
        )
    if summary:
        best = summary[0]
        lines.append(
            f"Best observed candidate by geomean speedup is `{best['solution']}` with "
            f"`{best.get('geomean_speedup_vs_baseline', 0.0):.4f}x` versus `{BASELINE_PARENT}`."
        )
    lines.append(
        "This experiment is intentionally narrow: it validates the tree-search plumbing, candidate packaging, compile/test loop, "
        "and trajectory logging before spending larger API/search budgets."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a GPT-5.4/Codex GDN decode optimization experiment.")
    parser.add_argument("--workspace", default="/root/mlsys_flashinfer_challenge")
    parser.add_argument("--framework-root", default=str(pathlib.Path(__file__).resolve().parents[1]))
    parser.add_argument("--use-api", action="store_true")
    parser.add_argument("--micro-api-prompt", action="store_true")
    parser.add_argument("--compact-api-prompt", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128")
    args = parser.parse_args()

    workspace = pathlib.Path(args.workspace).resolve()
    framework_root = pathlib.Path(args.framework_root).resolve()
    created_at = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = framework_root / "reports" / f"gpt54_gdn_decode_exp_{created_at}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"gpt54_{created_at}"

    api_record: dict = {"attempted": False, "status": "disabled"}
    variants: list[dict] = []
    if args.use_api:
        if args.micro_api_prompt:
            prompt = make_micro_prompt()
        elif args.compact_api_prompt:
            prompt = make_compact_prompt(workspace)
        else:
            prompt = make_prompt(workspace, framework_root)
        (out_dir / "api_prompt.md").write_text(prompt)
        max_output_tokens = 512 if (args.micro_api_prompt or args.compact_api_prompt) else 4096
        api_record, variants = call_gpt54_api(prompt, out_dir, max_output_tokens=max_output_tokens)
    if not variants:
        variants = DEFAULT_VARIANTS
    variants = variants[: args.max_candidates]
    write_json(out_dir / "selected_variants.json", variants)

    candidates = [create_candidate(workspace, variant, prefix) for variant in variants]
    write_json(out_dir / "created_candidates.json", candidates)

    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    benchmark = benchmark_candidates(workspace, [c["name"] for c in candidates], batch_sizes, args.warmup, args.iters)
    payload = {
        "created_at": created_at,
        "workspace": str(workspace),
        "framework_root": str(framework_root),
        "api_record": api_record,
        "candidates": candidates,
        "benchmark": benchmark,
    }
    write_json(out_dir / "trajectory.json", payload)
    (out_dir / "TRAJECTORY_REPORT.md").write_text(render_report(payload))

    latest = framework_root / "reports" / "GPT54_GDN_DECODE_LATEST.md"
    latest.write_text(render_report(payload))
    print(json.dumps({"out_dir": str(out_dir), "latest": str(latest), "api_status": api_record.get("status")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
