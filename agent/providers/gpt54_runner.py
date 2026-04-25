#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from typing import Any

from providers import common


def call_gpt54(
    *,
    prompt: str,
    out_dir: pathlib.Path,
    timeout: int = 240,
    max_output_tokens: int = 9000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    provider = {
        "model_provider": "OpenAI",
        "base_url": os.environ.get("OPENAI_BASE_URL", "https://ccmaxshop.de5.net"),
        "wire_api": "responses",
        "model": os.environ.get("OPENAI_MODEL", "gpt-5.4"),
        "review_model": os.environ.get("OPENAI_REVIEW_MODEL", "gpt-5.4"),
        "model_reasoning_effort": os.environ.get("OPENAI_REASONING_EFFORT", "xhigh"),
    }
    api_record: dict[str, Any] = {"provider": provider, "attempted": bool(api_key), "status": "not_attempted"}
    if not api_key:
        api_record["status"] = "missing_api_key"
        return api_record, []

    payload = {
        "model": provider["model"],
        "input": prompt,
        "reasoning": {"effort": provider["model_reasoning_effort"]},
        "store": False,
        "max_output_tokens": max_output_tokens,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "api_request_redacted.json").write_text(json.dumps({**payload, "input": prompt[:12000]}, indent=2, ensure_ascii=False))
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
        text = common.extract_response_text(data)
        (out_dir / "api_response_text.md").write_text(text)
        (out_dir / "api_response_meta.json").write_text(
            json.dumps(
                {"id": data.get("id"), "model": data.get("model"), "elapsed_seconds": elapsed, "usage": data.get("usage")},
                indent=2,
                ensure_ascii=False,
            )
        )
        parsed = common.json_from_text(text)
        variants = parsed.get("variants", []) if isinstance(parsed, dict) else []
        api_record.update({"status": "ok", "elapsed_seconds": elapsed, "variant_count": len(variants)})
        return api_record, common.sanitize_variants(variants)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")[:2000]
        api_record.update({"status": "http_error", "code": exc.code, "body": body, "elapsed_seconds": time.time() - started})
        (out_dir / "api_error.json").write_text(json.dumps(api_record, indent=2, ensure_ascii=False))
        return api_record, []
    except Exception as exc:  # noqa: BLE001
        api_record.update({"status": type(exc).__name__, "error": str(exc)[:2000], "elapsed_seconds": time.time() - started})
        (out_dir / "api_error.json").write_text(json.dumps(api_record, indent=2, ensure_ascii=False))
        return api_record, []
