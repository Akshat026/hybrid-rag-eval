"""Pluggable LLM providers (GroundedMock, Gemini, OpenAI, Ollama) with citation enforcement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import re

import httpx

from hybrid_rag.config import Settings
from hybrid_rag.models import RetrievedChunk
from hybrid_rag.retrieval.sparse import tokenize_technical


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class LLMGeneration:
    """Output from an LLM provider."""

    answer: str
    model_used: str
    prompt_tokens: int
    completion_tokens: int


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


def _build_context_block(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for rc in chunks:
        c = rc.chunk
        parts.append(f"[{c.chunk_id}] ({c.title} — {c.section})\n{c.text}")
    return "\n\n---\n\n".join(parts)


SYSTEM_PROMPT = (
    "You are an expert Site Reliability & Platform Engineering assistant. "
    "Answer the user's question ONLY using the provided runbook context snippets. "
    "Cite every factual claim inline using exact chunk IDs in brackets like [doc_id#c0]. "
    "If the context does not contain enough information, state what is missing rather than guessing."
)


class LLMProvider(ABC):
    """Abstract base class for grounded RAG answer synthesis."""

    @abstractmethod
    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneration:
        """Synthesize a cited answer from retrieved chunks."""


class GroundedMockLLM(LLMProvider):
    """Deterministic extractive synthesizer for zero-key local runs and CI regression gates."""

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneration:
        if not chunks:
            return LLMGeneration(
                answer="No relevant runbook context was retrieved to answer this question.",
                model_used="mock",
                prompt_tokens=_estimate_tokens(query),
                completion_tokens=12,
            )

        q_tokens = set(tokenize_technical(query))
        scored_sentences: list[tuple[float, str, str]] = []

        for rank, rc in enumerate(chunks):
            cid = rc.chunk.chunk_id
            for raw_line in _SENTENCE_SPLIT_RE.split(rc.chunk.text):
                line = raw_line.strip().lstrip("-* ").strip()
                if line.startswith("|"):
                    line = " ".join(cell.strip("* ") for cell in line.strip("|").split("|") if cell.strip())
                if len(line) < 25 or line.startswith("```") or line.startswith("#") or line.startswith("**") or set(line) <= set("-:| "):
                    continue
                l_tokens = set(tokenize_technical(line))
                overlap = len(q_tokens & l_tokens) / max(len(q_tokens), 1)
                rank_bonus = 1.0 / (rank + 1.0)
                score = overlap * 2.5 + rank_bonus * 0.45
                scored_sentences.append((score, line, cid))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        selected: list[str] = []
        seen_lines: set[str] = set()
        for _, line, cid in scored_sentences:
            normalized = line.lower()
            if normalized in seen_lines:
                continue
            seen_lines.add(normalized)
            clean = line.rstrip(".")
            selected.append(f"{clean} [{cid}].")
            if len(selected) >= 3:
                break

        if not selected:
            top = chunks[0].chunk
            snippet = top.text.replace("\n", " ")[:240].strip()
            selected.append(f"{snippet} [{top.chunk_id}].")

        answer = " ".join(selected)
        prompt_text = f"{SYSTEM_PROMPT}\n\n{query}\n\n{_build_context_block(chunks)}"
        return LLMGeneration(
            answer=answer,
            model_used="mock",
            prompt_tokens=_estimate_tokens(prompt_text),
            completion_tokens=_estimate_tokens(answer),
        )


class GeminiLLM(LLMProvider):
    """Google Gemini REST API provider."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneration:
        context = _build_context_block(chunks)
        user_prompt = f"Question: {query}\n\nRunbook Context:\n{context}"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 600},
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, params={"key": self.api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates", [])
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
        usage = data.get("usageMetadata", {})
        return LLMGeneration(
            answer=text or "No answer generated.",
            model_used=self.model,
            prompt_tokens=int(usage.get("promptTokenCount") or _estimate_tokens(user_prompt)),
            completion_tokens=int(usage.get("candidatesTokenCount") or _estimate_tokens(text)),
        )


class OpenAILLM(LLMProvider):
    """OpenAI Chat Completions REST API provider."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneration:
        context = _build_context_block(chunks)
        user_prompt = f"Question: {query}\n\nRunbook Context:\n{context}"
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        return LLMGeneration(
            answer=text,
            model_used=self.model,
            prompt_tokens=int(usage.get("prompt_tokens") or _estimate_tokens(user_prompt)),
            completion_tokens=int(usage.get("completion_tokens") or _estimate_tokens(text)),
        )


class OllamaLLM(LLMProvider):
    """Local Ollama REST API provider."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1:8b") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> LLMGeneration:
        context = _build_context_block(chunks)
        user_prompt = f"Question: {query}\n\nRunbook Context:\n{context}"
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        text = data.get("message", {}).get("content", "").strip()
        return LLMGeneration(
            answer=text or "No answer generated.",
            model_used="ollama",
            prompt_tokens=int(data.get("prompt_eval_count") or _estimate_tokens(user_prompt)),
            completion_tokens=int(data.get("eval_count") or _estimate_tokens(text)),
        )


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider with safe fallback to mock if API key is absent."""
    if settings.llm_provider == "gemini" and settings.gemini_api_key:
        return GeminiLLM(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if settings.llm_provider == "openai" and settings.openai_api_key:
        return OpenAILLM(api_key=settings.openai_api_key, model=settings.openai_model)
    if settings.llm_provider == "ollama":
        return OllamaLLM(base_url=settings.ollama_base_url, model=settings.ollama_model)
    return GroundedMockLLM()
