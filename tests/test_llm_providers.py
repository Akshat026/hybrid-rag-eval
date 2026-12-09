"""Unit tests for Gemini, OpenAI, Ollama, and Mock LLM providers using mocked HTTP transports."""

import asyncio
import json

import httpx

from hybrid_rag.config import Settings
from hybrid_rag.generation.llm import (
    GeminiLLM,
    GroundedMockLLM,
    OllamaLLM,
    OpenAILLM,
    build_llm_provider,
)
from hybrid_rag.models import ChatTurn, Chunk, RetrievedChunk


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="k8s#c0",
                doc_id="k8s-pod-crashloop",
                title="Kubernetes Runbook",
                source="k8s.md",
                section="OOMKilled",
                chunk_index=0,
                text="Exit Code 137 means the Linux kernel OOM killer sent SIGKILL.",
            ),
            final_score=0.95,
        )
    ]


def _sample_history() -> list[ChatTurn]:
    return [
        ChatTurn(role="user", content="Why did my pod crash?"),
        ChatTurn(role="assistant", content="Check termination exit code [k8s#c0]."),
    ]


def test_gemini_llm_generate_and_stream():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        if "streamGenerateContent" in str(request.url):
            sse = (
                'data: {"candidates":[{"content":{"parts":[{"text":"Raise "}]}}]}\n\n'
                'data: {"candidates":[{"content":{"parts":[{"text":"limits.memory [k8s#c0]."}]}}]}\n\n'
            )
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Exit Code 137 is SIGKILL [k8s#c0]."}]}}],
                "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 12},
            },
        )

    llm = GeminiLLM(api_key="test-key", model="gemini-2.5-flash", transport=httpx.MockTransport(handler))
    gen = llm.generate("What is 137?", _sample_chunks(), history=_sample_history())
    assert gen.answer == "Exit Code 137 is SIGKILL [k8s#c0]."
    assert gen.prompt_tokens == 42
    assert gen.completion_tokens == 12
    assert seen_payloads[0]["contents"][1]["role"] == "model"

    streamed = "".join(llm.stream_generate("How do I fix it?", _sample_chunks(), history=_sample_history()))
    assert streamed == "Raise limits.memory [k8s#c0]."


def test_openai_llm_generate_and_stream():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        if seen_payloads[-1].get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Check "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"cgroup [k8s#c0]."}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "SIGKILL from OOM [k8s#c0]."}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 9},
            },
        )

    llm = OpenAILLM(api_key="sk-test", model="gpt-4o-mini", transport=httpx.MockTransport(handler))
    gen = llm.generate("What is 137?", _sample_chunks(), history=_sample_history())
    assert gen.answer == "SIGKILL from OOM [k8s#c0]."
    assert gen.prompt_tokens == 30
    assert seen_payloads[0]["messages"][0]["role"] == "system"
    assert seen_payloads[0]["messages"][1]["content"] == "Why did my pod crash?"

    streamed = "".join(llm.stream_generate("Fix?", _sample_chunks(), history=_sample_history()))
    assert streamed == "Check cgroup [k8s#c0]."


def test_ollama_llm_generate_and_stream():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            ndjson = (
                '{"message":{"content":"Increase "},"done":false}\n'
                '{"message":{"content":"memory [k8s#c0]."},"done":true}\n'
            )
            return httpx.Response(200, content=ndjson.encode("utf-8"))
        return httpx.Response(
            200,
            json={
                "message": {"content": "OOMKilled [k8s#c0]."},
                "prompt_eval_count": 25,
                "eval_count": 7,
            },
        )

    llm = OllamaLLM(base_url="http://localhost:11434", model="llama3.1:8b", transport=httpx.MockTransport(handler))
    gen = llm.generate("What is 137?", _sample_chunks(), history=_sample_history())
    assert gen.answer == "OOMKilled [k8s#c0]."
    assert gen.model_used == "ollama"
    assert gen.prompt_tokens == 25

    streamed = "".join(llm.stream_generate("Fix?", _sample_chunks(), history=_sample_history()))
    assert streamed == "Increase memory [k8s#c0]."


def test_mock_stream_and_provider_fallback():
    mock = GroundedMockLLM()
    chunks = _sample_chunks()
    streamed = "".join(mock.stream_generate("Exit Code 137", chunks, history=_sample_history()))
    assert "[k8s#c0]" in streamed

    # Missing API key falls back safely to GroundedMockLLM
    provider = build_llm_provider(Settings(llm_provider="gemini", gemini_api_key=None))
    assert isinstance(provider, GroundedMockLLM)


def test_async_llm_providers_and_streaming():
    async def run() -> None:
        async def openai_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = 'data: {"choices":[{"delta":{"content":"Async "}}]}\n\ndata: {"choices":[{"delta":{"content":"OpenAI [k8s#c0]."}}]}\n\ndata: [DONE]\n\n'
                return httpx.Response(200, content=sse.encode("utf-8"))
            return httpx.Response(200, json={"choices": [{"message": {"content": "Async OpenAI OK [k8s#c0]."}}]})

        async def gemini_handler(request: httpx.Request) -> httpx.Response:
            if "streamGenerateContent" in str(request.url):
                sse = 'data: {"candidates":[{"content":{"parts":[{"text":"Async Gemini [k8s#c0]."}]}}]}\n\n'
                return httpx.Response(200, content=sse.encode("utf-8"))
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Async Gemini OK [k8s#c0]."}]}}]})

        async def ollama_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                return httpx.Response(200, content=b'{"message":{"content":"Async Ollama [k8s#c0]."}}\n')
            return httpx.Response(200, json={"message": {"content": "Async Ollama OK [k8s#c0]."}})

        oai = OpenAILLM(api_key="k", async_transport=httpx.MockTransport(openai_handler))
        assert (await oai.agenerate("137?", _sample_chunks())).answer == "Async OpenAI OK [k8s#c0]."
        assert "".join([d async for d in oai.astream_generate("137?", _sample_chunks())]) == "Async OpenAI [k8s#c0]."

        gem = GeminiLLM(api_key="k", async_transport=httpx.MockTransport(gemini_handler))
        assert (await gem.agenerate("137?", _sample_chunks())).answer == "Async Gemini OK [k8s#c0]."
        assert "".join([d async for d in gem.astream_generate("137?", _sample_chunks())]) == "Async Gemini [k8s#c0]."

        oll = OllamaLLM(async_transport=httpx.MockTransport(ollama_handler))
        assert (await oll.agenerate("137?", _sample_chunks())).answer == "Async Ollama OK [k8s#c0]."
        assert "".join([d async for d in oll.astream_generate("137?", _sample_chunks())]) == "Async Ollama [k8s#c0]."

    asyncio.run(run())
