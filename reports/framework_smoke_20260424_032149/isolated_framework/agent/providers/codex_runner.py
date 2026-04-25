#!/usr/bin/env python3
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
from typing import Any

from providers import common


def call_codex(
    *,
    prompt: str,
    out_dir: pathlib.Path,
    cwd: pathlib.Path,
    model: str | None = None,
    timeout: int = 300,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    codex_bin = shutil.which("codex")
    record: dict[str, Any] = {
        "provider": {
            "name": "codex",
            "binary": codex_bin,
            "model": model,
        },
        "attempted": bool(codex_bin),
        "status": "not_attempted",
    }
    if not codex_bin:
        record["status"] = "codex_not_found"
        return record, []

    out_dir.mkdir(parents=True, exist_ok=True)
    schema_path = out_dir / "variant_schema.json"
    output_path = out_dir / "codex_response.json"
    stdout_path = out_dir / "codex_stdout.log"
    stderr_path = out_dir / "codex_stderr.log"
    schema_path.write_text(json.dumps(common.variant_schema(), indent=2, ensure_ascii=False))

    cmd = [
        codex_bin,
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "-C",
        str(cwd),
        "--output-schema",
        str(schema_path),
        "-o",
        str(output_path),
    ]
    if model:
        cmd.extend(["-m", model])
    cmd.append("-")
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        stdout_path.write_text(proc.stdout)
        stderr_path.write_text(proc.stderr)
        if proc.returncode != 0:
            record.update({"status": "codex_exec_failed", "returncode": proc.returncode, "stderr_tail": proc.stderr[-2000:]})
            return record, []
        if not output_path.exists():
            record.update({"status": "missing_output_file"})
            return record, []
        raw = output_path.read_text(encoding="utf-8")
        parsed = common.json_from_text(raw) or json.loads(raw)
        variants = parsed.get("variants", []) if isinstance(parsed, dict) else []
        clean = common.sanitize_variants(variants)
        record.update({"status": "ok", "variant_count": len(clean)})
        return record, clean
    except Exception as exc:  # noqa: BLE001
        record.update({"status": type(exc).__name__, "error": str(exc)[:2000]})
        return record, []
