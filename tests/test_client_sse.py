"""Async tests for the OpenAI-compatible SSE client using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from vllm_quant_bench.client import send_streaming_request
from vllm_quant_bench.config import PromptItem


def _make_prompt() -> PromptItem:
    return PromptItem(id="test-1", category="short_qa", prompt="Hello?")


@pytest.mark.asyncio
async def test_sse_ignores_empty_role_chunk_and_reads_usage() -> None:
    sse_body = "\n".join(
        [
            'data: {"id":"1","choices":[{"delta":{"role":"assistant"}}]}',
            "",
            'data: {"id":"1","choices":[{"delta":{"content":"Hello"}}]}',
            "",
            'data: {"id":"1","choices":[{"delta":{"content":" world"}}]}',
            "",
            'data: {"id":"1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4}}',
            "",
            "data: [DONE]",
            "",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse_body,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metric = await send_streaming_request(
            client,
            base_url="http://mock.local/v1",
            api_key="EMPTY",
            model="qwen-test",
            prompt=_make_prompt(),
            max_tokens=32,
            temperature=0.0,
        )

    assert metric.ok is True
    assert metric.ttft_ms is not None and metric.ttft_ms >= 0.0
    assert metric.tpot_ms is not None and metric.tpot_ms >= 0.0
    assert metric.output_tokens == 4
    assert metric.prompt_tokens == 10
    assert metric.token_count_source == "usage"


@pytest.mark.asyncio
async def test_sse_falls_back_to_chunk_estimate_without_usage() -> None:
    sse_body = "\n".join(
        [
            'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}',
            'data: {"choices":[{"delta":{"content":"One"}}]}',
            'data: {"choices":[{"delta":{"content":" two"}}]}',
            'data: {"choices":[{"delta":{"content":" three"}}]}',
            "data: [DONE]",
        ]
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse_body,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metric = await send_streaming_request(
            client,
            base_url="http://mock.local/v1",
            api_key="EMPTY",
            model="qwen-test",
            prompt=_make_prompt(),
            max_tokens=32,
            temperature=0.0,
        )

    assert metric.ok is True
    assert metric.output_tokens == 3
    assert metric.token_count_source == "chunk_estimate"
    assert metric.tpot_ms is not None


@pytest.mark.asyncio
async def test_sse_retries_without_stream_options_on_400() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen_payloads.append(payload)
        if "stream_options" in payload:
            return httpx.Response(
                400,
                json={"error": "Unsupported field: stream_options"},
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"choices":[{"delta":{"content":"OK"}}]}\ndata: [DONE]\n',
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metric = await send_streaming_request(
            client,
            base_url="http://mock.local/v1",
            api_key="EMPTY",
            model="llamacpp-test",
            prompt=_make_prompt(),
            max_tokens=32,
            temperature=0.0,
        )

    assert len(seen_payloads) == 2
    assert "stream_options" in seen_payloads[0]
    assert "stream_options" not in seen_payloads[1]
    assert metric.ok is True
    assert metric.output_tokens == 1
    assert metric.tpot_ms is None  # single token has no inter-token latency


@pytest.mark.asyncio
async def test_sse_returns_error_metric_on_http_500() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        metric = await send_streaming_request(
            client,
            base_url="http://mock.local/v1",
            api_key="EMPTY",
            model="qwen-test",
            prompt=_make_prompt(),
            max_tokens=32,
            temperature=0.0,
        )

    assert metric.ok is False
    assert metric.status_code == 500
    assert metric.error is not None and "HTTP 500" in metric.error
