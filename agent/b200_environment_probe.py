#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any


def run_text(cmd: list[str], *, timeout: int = 20) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return {"ok": proc.returncode == 0, "returncode": proc.returncode, "cmd": cmd, "output": proc.stdout[-12000:]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "returncode": None, "cmd": cmd, "error": str(exc)}


def first_existing(paths: list[str]) -> str | None:
    for item in paths:
        if item and Path(item).exists():
            return item
    return None


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None


def parse_nvidia_smi_query(text: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        rows.append(
            {
                "name": parts[0],
                "compute_cap": parts[1],
                "driver_version": parts[2],
                "vbios_version": parts[3],
                "power_limit_w": parts[4],
                "clocks_sm_mhz": parts[5],
            }
        )
    return rows


def detect_gpu() -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {"available": False, "reason": "nvidia-smi not found"}
    query = run_text(
        [
            nvidia_smi,
            "--query-gpu=name,compute_cap,driver_version,vbios_version,power.limit,clocks.sm",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = parse_nvidia_smi_query(query.get("output", "")) if query.get("ok") else []
    return {"available": bool(gpus), "nvidia_smi": nvidia_smi, "gpus": gpus, "query": query}


def detect_cuda() -> dict[str, Any]:
    nvcc = shutil.which("nvcc") or first_existing(["/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12.2/bin/nvcc"])
    ncu = shutil.which("ncu") or first_existing(
        [
            "/usr/local/cuda/bin/ncu",
            "/usr/local/cuda-12.2/bin/ncu",
            "/opt/nvidia/nsight-compute/2023.2.2/ncu",
        ]
    )
    return {
        "cuda_home": os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or str(Path(nvcc).parents[1]) if nvcc else None,
        "nvcc": nvcc,
        "nvcc_version": run_text([nvcc, "--version"]) if nvcc else None,
        "ncu": ncu,
        "ncu_version": run_text([ncu, "--version"]) if ncu else None,
    }


def detect_profiling_permissions() -> dict[str, Any]:
    params = read_text("/proc/driver/nvidia/params") or ""
    rm_match = re.search(r"RmProfilingAdminOnly:\s*(\S+)", params)
    capsh = run_text(["capsh", "--print"]) if shutil.which("capsh") else {"ok": False, "reason": "capsh not found"}
    cap_text = capsh.get("output", "") if capsh.get("ok") else ""
    missing_caps = []
    for cap in ["cap_sys_admin", "cap_perfmon"]:
        if cap not in cap_text or f"!{cap}" in cap_text:
            missing_caps.append(cap)
    return {
        "rm_profiling_admin_only": rm_match.group(1) if rm_match else None,
        "params_path": "/proc/driver/nvidia/params" if params else None,
        "missing_caps": missing_caps,
        "capsh": capsh,
        "ncu_counters_likely_available": (rm_match is None or rm_match.group(1) == "0") or not missing_caps,
    }


def classify_target(gpu_info: dict[str, Any]) -> dict[str, Any]:
    gpus = gpu_info.get("gpus") or []
    names = " ".join(str(gpu.get("name", "")) for gpu in gpus).lower()
    caps = {str(gpu.get("compute_cap", "")) for gpu in gpus}
    is_b200 = "b200" in names or "blackwell" in names or "10.0" in caps or "10.0a" in caps
    is_ada = "4090" in names or "8.9" in caps
    return {
        "is_b200_or_sm100": is_b200,
        "is_ada_4090": is_ada,
        "compute_caps": sorted(caps),
        "policy": "b200_sm100" if is_b200 else "ada_sm89" if is_ada else "unknown",
    }


def recommendation(payload: dict[str, Any]) -> list[str]:
    recs: list[str] = []
    target = payload.get("target", {})
    profiling = payload.get("profiling_permissions", {})
    cuda = payload.get("cuda", {})
    if target.get("is_b200_or_sm100"):
        recs.append("Use B200 policy: validate SM100 compile/profile smoke before long scheduler rounds.")
    else:
        recs.append("Not detected as B200/SM100; treat results as migration rehearsal, not final B200 evidence.")
    if not cuda.get("ncu"):
        recs.append("NCU missing; use proxy profile + microbench + disasm fallback.")
    elif profiling.get("rm_profiling_admin_only") == "1" and profiling.get("missing_caps"):
        recs.append("NCU counters likely blocked by driver/container capability; record ncu_permission_blocked and use fallback evidence.")
    else:
        recs.append("NCU appears usable; run true profile smoke for incumbent before accepting B200 strategy shifts.")
    return recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe GPU/CUDA/NCU environment for B200 long-run optimization readiness.")
    parser.add_argument("--out-json")
    args = parser.parse_args()

    payload: dict[str, Any] = {
        "created_at": dt.datetime.now().isoformat(),
        "cwd": str(Path.cwd()),
        "env": {
            "PATH": os.environ.get("PATH"),
            "CUDA_HOME": os.environ.get("CUDA_HOME"),
            "FIB_CACHE_PATH": os.environ.get("FIB_CACHE_PATH"),
        },
        "gpu": detect_gpu(),
        "cuda": detect_cuda(),
        "profiling_permissions": detect_profiling_permissions(),
    }
    payload["target"] = classify_target(payload["gpu"])
    payload["recommendations"] = recommendation(payload)

    if args.out_json:
        out = Path(args.out_json).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
