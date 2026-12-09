"""Information retrieval and RAGAS-style generation quality metrics."""

from __future__ import annotations

import math
import re

import numpy as np

from hybrid_rag.models import RetrievedChunk
from hybrid_rag.retrieval.embeddings import Embedder
from hybrid_rag.retrieval.sparse import tokenize_technical

_CITATION_TAG_RE = re.compile(r"\[[a-zA-Z0-9_-]+#c\d+\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Fraction of expected relevant documents appearing in top-k unique retrieved docs."""
    if not expected_doc_ids:
        return 1.0
    top_docs = set(retrieved_doc_ids[:k])
    hits = len(top_docs & set(expected_doc_ids))
    return round(hits / len(set(expected_doc_ids)), 4)


def precision_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Fraction of top-k retrieved chunks belonging to expected documents."""
    top = retrieved_doc_ids[:k]
    if not top:
        return 0.0
    expected = set(expected_doc_ids)
    hits = sum(1 for doc_id in top if doc_id in expected)
    return round(hits / len(top), 4)


def mrr_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Mean Reciprocal Rank of the first relevant document in top-k."""
    expected = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain @ k (deduplicated by doc_id)."""
    expected = set(expected_doc_ids)
    if not expected:
        return 1.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected and doc_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(doc_id)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def compute_context_precision(
    chunks: list[RetrievedChunk],
    expected_doc_ids: list[str],
    expected_keywords: list[str],
) -> float:
    """Rank-weighted precision measuring whether relevant chunks appear near the top."""
    if not chunks:
        return 0.0
    expected_docs = set(expected_doc_ids)
    kw_set = {k.lower() for k in expected_keywords}

    relevant_flags: list[int] = []
    for rc in chunks:
        text_low = rc.chunk.text.lower()
        doc_match = rc.chunk.doc_id in expected_docs
        kw_match = any(kw in text_low for kw in kw_set) if kw_set else False
        relevant_flags.append(1 if (doc_match and (kw_match or not kw_set)) or kw_match else 0)

    cum_rel = 0
    prec_sum = 0.0
    for idx, rel in enumerate(relevant_flags, start=1):
        if rel:
            cum_rel += 1
            prec_sum += cum_rel / idx

    return round(prec_sum / cum_rel, 4) if cum_rel > 0 else 0.0


def compute_context_recall(chunks: list[RetrievedChunk], expected_keywords: list[str]) -> float:
    """Fraction of ground-truth keywords/concepts covered in retrieved chunks."""
    if not expected_keywords:
        return 1.0
    joined = " ".join(f"{c.chunk.title} {c.chunk.section} {c.chunk.text}" for c in chunks).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in joined)
    return round(hits / len(expected_keywords), 4)


def section_hit_at_k(chunks: list[RetrievedChunk], expected_sections: list[str], k: int) -> float | None:
    """Fraction of expected section titles matched (case-insensitive substring) in top-k chunks."""
    if not expected_sections:
        return None
    sections = [rc.chunk.section.lower() for rc in chunks[:k]]
    hits = sum(1 for exp in expected_sections if any(exp.lower() in sec for sec in sections))
    return round(hits / len(expected_sections), 4)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) using deterministic percentile bootstrap."""
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) == 1:
        val = round(mean, 4)
        return val, val, val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    low = float(np.percentile(boot_means, 100 * (alpha / 2)))
    high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return round(mean, 4), round(low, 4), round(high, 4)


def paired_bootstrap_diff(
    candidate_values: list[float],
    baseline_values: list[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Paired bootstrap test for (candidate - baseline): returns (mean_diff, ci_low, ci_high, p_value_regression)."""
    n = min(len(candidate_values), len(baseline_values))
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    diffs = np.asarray(candidate_values[:n], dtype=np.float64) - np.asarray(baseline_values[:n], dtype=np.float64)
    mean_diff = float(np.mean(diffs))
    if n == 1:
        p_val = 1.0 if mean_diff >= 0 else 0.0
        d = round(mean_diff, 4)
        return d, d, d, p_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diffs[idx].mean(axis=1)
    low = float(np.percentile(boot_diffs, 100 * (alpha / 2)))
    high = float(np.percentile(boot_diffs, 100 * (1 - alpha / 2)))
    # Fraction of bootstrap samples where candidate >= baseline (small => candidate significantly worse)
    p_non_negative = float(np.mean(boot_diffs >= 0.0))
    return round(mean_diff, 4), round(low, 4), round(high, 4), round(p_non_negative, 4)


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def compute_faithfulness(
    answer: str,
    chunks: list[RetrievedChunk],
    embedder: Embedder | None = None,
) -> float:
    """Claim-level grounding score: fraction of answer sentences supported by retrieved context."""
    cleaned = _CITATION_TAG_RE.sub("", answer).strip()
    if not cleaned or not chunks:
        return 0.0

    sentences = [s.strip() for s in _SENTENCE_RE.split(cleaned) if len(s.strip()) >= 15]
    if not sentences:
        sentences = [cleaned]

    context_text = " ".join(c.chunk.text for c in chunks)
    context_tokens = set(tokenize_technical(context_text))
    chunk_vecs = embedder.embed_documents([c.chunk.text for c in chunks]) if embedder else None

    supported = 0.0
    for sent in sentences:
        s_tokens = set(tokenize_technical(sent))
        lexical_overlap = len(s_tokens & context_tokens) / max(len(s_tokens), 1)
        semantic_sim = 0.0
        if embedder is not None and chunk_vecs:
            s_vec = embedder.embed_query(sent)
            semantic_sim = max(_cosine(s_vec, cv) for cv in chunk_vecs)

        # Sentence is grounded if strong lexical coverage or strong semantic alignment
        if lexical_overlap >= 0.55 or semantic_sim >= 0.68:
            supported += 1.0
        elif lexical_overlap >= 0.35 or semantic_sim >= 0.52:
            supported += 0.5

    return round(supported / len(sentences), 4)


def compute_answer_relevance(
    query: str,
    answer: str,
    reference_answer: str,
    embedder: Embedder | None = None,
) -> float:
    """Measures alignment of the generated answer with query intent and reference facts."""
    cleaned = _CITATION_TAG_RE.sub("", answer).strip()
    if not cleaned:
        return 0.0

    q_tokens = set(tokenize_technical(query))
    ref_tokens = set(tokenize_technical(reference_answer))
    ans_tokens = set(tokenize_technical(cleaned))

    q_cov = len(q_tokens & ans_tokens) / max(len(q_tokens), 1)
    ref_cov = len(ref_tokens & ans_tokens) / max(len(ref_tokens), 1)
    lexical_score = 0.4 * q_cov + 0.6 * ref_cov

    if embedder is not None:
        ans_sents = [s.strip() for s in _SENTENCE_RE.split(cleaned) if len(s.strip()) >= 12] or [cleaned]
        vecs = embedder.embed_documents([query, reference_answer, cleaned, *ans_sents])
        q_vec, ref_vec, full_vec, sent_vecs = vecs[0], vecs[1], vecs[2], vecs[3:]
        sem_q = max(0.0, _cosine(q_vec, full_vec), *(max(0.0, _cosine(q_vec, sv)) for sv in sent_vecs))
        sem_ref = max(0.0, _cosine(ref_vec, full_vec), *(max(0.0, _cosine(ref_vec, sv)) for sv in sent_vecs))
        semantic_score = 0.35 * sem_q + 0.65 * sem_ref
        return round(min(1.0, 0.50 * lexical_score + 0.50 * semantic_score), 4)

    return round(min(1.0, lexical_score), 4)
