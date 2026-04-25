#!/usr/bin/env python3
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import time
from typing import Any

from providers import common


def _read_log_tail(path: pathlib.Path, max_chars: int = 2000) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")[-max_chars:]


def _read_variants(output_path: pathlib.Path) -> list[dict[str, Any]]:
    raw = output_path.read_text(encoding="utf-8")
    parsed = common.json_from_text(raw) or json.loads(raw)
    variants = parsed.get("variants", []) if isinstance(parsed, dict) else []
    return common.sanitize_variants(variants)


def _stop_process(proc: subprocess.Popen[str]) -> str:
    if proc.poll() is not None:
        return "exited"
    proc.terminate()
    try:
        proc.wait(timeout=10)
        return "terminated"
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
        return "killed"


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
        started = time.monotonic()
        with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                text=True,
                stdin=subprocess.PIPE,
                stdout=stdout_file,
                stderr=stderr_file,
            )
            assert proc.stdin is not None
            proc.stdin.write(prompt)
            proc.stdin.close()

            clean: list[dict[str, Any]] = []
            output_ready = False
            deadline = started + timeout
            while time.monotonic() < deadline:
                if output_path.exists() and output_path.stat().st_size > 0:
                    try:
                        clean = _read_variants(output_path)
                        output_ready = bool(clean)
                    except Exception:
                        output_ready = False
                    if output_ready:
                        # Codex can leave the CLI process alive briefly after writing
                        # the requested output file. The framework only needs the
                        # structured variants, so do not let that tail block a worker.
                        time.sleep(2)
                        stop_status = _stop_process(proc)
                        record.update(
                            {
                                "status": "ok",
                                "variant_count": len(clean),
                                "elapsed_seconds": time.monotonic() - started,
                                "process_stop_status": stop_status,
                                "returncode": proc.returncode,
                                "output_ready_before_exit": True,
                            }
                        )
                        return record, clean

                if proc.poll() is not None:
                    break
                time.sleep(1)

            if proc.poll() is None:
                stop_status = _stop_process(proc)
                if output_path.exists() and output_path.stat().st_size > 0:
                    try:
                        clean = _read_variants(output_path)
                    except Exception:
                        clean = []
                    if clean:
                        record.update(
                            {
                                "status": "ok",
                                "variant_count": len(clean),
                                "elapsed_seconds": time.monotonic() - started,
                                "process_stop_status": stop_status,
                                "returncode": proc.returncode,
                                "output_ready_before_exit": True,
                            }
                        )
                        return record, clean
                record.update(
                    {
                        "status": "codex_timeout",
                        "elapsed_seconds": time.monotonic() - started,
                        "process_stop_status": stop_status,
                        "stderr_tail": _read_log_tail(stderr_path),
                    }
                )
                return record, []

            returncode = proc.returncode

        if returncode != 0:
            record.update({"status": "codex_exec_failed", "returncode": returncode, "stderr_tail": _read_log_tail(stderr_path)})
            return record, []
        if not output_path.exists():
            record.update({"status": "missing_output_file"})
            return record, []
        clean = _read_variants(output_path)
        record.update({"status": "ok", "variant_count": len(clean), "elapsed_seconds": time.monotonic() - started})
        return record, clean
    except Exception as exc:  # noqa: BLE001
        record.update({"status": type(exc).__name__, "error": str(exc)[:2000]})
        return record, []
