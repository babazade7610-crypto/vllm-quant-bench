"""Async OpenAI-compatible SSE client with exact TTFT and TPOT measurement."""

from __future__ import annotations

import json
import time
from typing import Any, Literal

import httpx

from vllm_quant_bench.config import PromptItem, RequestMetric
from vllm_quant_bench.evals import evaluate_response


def parse_sse_data_line(line: str) -> dict[str, Any] | Literal["DONE"] | None:
    """Parse a single SSE line into a JSON dict, 'DONE' sentinel, or None."""
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return None
    payload = stripped[len("data:") :].strip()
    if not payload:
        return None
    if payload == "[DONE]":
        return "DONE"
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_delta_text(chunk: dict[str, Any]) -> str:
    """Return non-empty generated delta text (content or reasoning_content)."""
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if isinstance(content, str) and content:
        return content
    reasoning = delta.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        return reasoning
    return ""


def _build_payload(
    *,
    model: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    include_usage: bool,
) -> dict[str, Any]:
    """Build OpenAI-compatible chat completion streaming payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    return payload


async def send_streaming_request(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: PromptItem,
    max_tokens: int,
    temperature: float,
) -> RequestMetric:
    """Send a streaming chat completion request and measure TTFT, TPOT, and E2E."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    include_usage = True
    for attempt in range(2):
        payload = _build_payload(
            model=model,
            prompt_text=prompt.prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            include_usage=include_usage,
        )
        t_start = time.perf_counter()
        t_first_token: float | None = None
        chunk_tokens = 0
        usage_completion_tokens: int | None = None
        usage_prompt_tokens: int | None = None
        reply_parts: list[str] = []

        try:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code in (400, 422) and attempt == 0 and include_usage:
                    body_bytes = await response.aread()
                    body_text = body_bytes.decode("utf-8", errors="replace")
                    if "stream_options" in body_text:
                        include_usage = False
                        continue
                    t_end = time.perf_counter()
                    return RequestMetric(
                        prompt_id=prompt.id,
                        category=prompt.category,
                        ok=False,
                        status_code=response.status_code,
                        e2e_ms=(t_end - t_start) * 1000.0,
                        error=f"HTTP {response.status_code}: {body_text[:200]}",
                    )

                if response.status_code >= 400:
                    body_bytes = await response.aread()
                    body_text = body_bytes.decode("utf-8", errors="replace")
                    t_end = time.perf_counter()
                    return RequestMetric(
                        prompt_id=prompt.id,
                        category=prompt.category,
                        ok=False,
                        status_code=response.status_code,
                        e2e_ms=(t_end - t_start) * 1000.0,
                        error=f"HTTP {response.status_code}: {body_text[:200]}",
                    )

                async for line in response.aiter_lines():
                    parsed = parse_sse_data_line(line)
                    if parsed is None:
                        continue
                    if parsed == "DONE":
                        break

                    delta_text = _extract_delta_text(parsed)
                    if delta_text:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        chunk_tokens += 1
                        reply_parts.append(delta_text)

                    usage = parsed.get("usage")
                    if isinstance(usage, dict):
                        comp = usage.get("completion_tokens")
                        if isinstance(comp, int):
                            usage_completion_tokens = comp
                        prompt_tok = usage.get("prompt_tokens")
                        if isinstance(prompt_tok, int):
                            usage_prompt_tokens = prompt_tok

            t_end = time.perf_counter()
            if usage_completion_tokens is not None:
                output_tokens = usage_completion_tokens
                token_source: Literal["usage", "chunk_estimate", "none"] = "usage"
            elif chunk_tokens > 0:
                output_tokens = chunk_tokens
                token_source = "chunk_estimate"
            else:
                output_tokens = 0
                token_source = "none"

            ttft_ms = (
                (t_first_token - t_start) * 1000.0 if t_first_token is not None else None
            )
            tpot_ms = (
                ((t_end - t_first_token) * 1000.0) / (output_tokens - 1)
                if t_first_token is not None and output_tokens > 1
                else None
            )
            e2e_ms = (t_end - t_start) * 1000.0
            full_text = "".join(reply_parts)
            quality_passed, quality_note = evaluate_response(
                prompt.category,
                full_text,
                prompt.expected_keywords,
            )

            return RequestMetric(
                prompt_id=prompt.id,
                category=prompt.category,
                ok=True,
                status_code=response.status_code,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                e2e_ms=e2e_ms,
                output_tokens=output_tokens,
                prompt_tokens=usage_prompt_tokens,
                token_count_source=token_source,
                quality_passed=quality_passed,
                quality_note=quality_note,
                output_preview=full_text[:200],
            )

        except httpx.HTTPError as exc:
            t_end = time.perf_counter()
            return RequestMetric(
                prompt_id=prompt.id,
                category=prompt.category,
                ok=False,
                e2e_ms=(t_end - t_start) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )

    # Unreachable in normal execution, kept for type-checker completeness
    return RequestMetric(
        prompt_id=prompt.id,
        category=prompt.category,
        ok=False,
        e2e_ms=0.0,
        error="Exhausted retries",
    )
