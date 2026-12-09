"""Unit tests for public corpus fetching, scale corpus generation, cached vector search, and scale benchmarking."""

from __future__ import annotations

from pathlib import Path

import httpx

from hybrid_rag.config import PROJECT_ROOT, Settings
from hybrid_rag.evaluation.scale_benchmark import (
    get_process_rss_mb,
    render_scale_benchmark_markdown,
    run_scale_benchmark,
)
from hybrid_rag.ingestion import (
    chunk_documents,
    fetch_public_corpus,
    generate_scale_runbooks,
    load_or_build_scale_corpus,
)
from hybrid_rag.models import Chunk, Document
from hybrid_rag.retrieval.embeddings import FastHashEmbedder
from hybrid_rag.retrieval.sparse import BM25Retriever
from hybrid_rag.retrieval.vector_store import InMemoryVectorStore


def test_fetch_public_corpus_and_expand_scale_runbooks(tmp_path: Path):
    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "pods/_index.md" in url:
            body = "---\ntitle: \"Pods Guide\"\nweight: 10\n---\n{{< note >}}ignored{{< /note >}}\nPods run one or more containers with Exit Code 137 monitoring.\n"
            return httpx.Response(200, text=body)
        if "post-mortems" in url:
            return httpx.Response(200, text="# Post-mortems\nReal-world outage retrospectives and cascading failures.\n")
        return httpx.Response(404, text="not found")

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    pub_dir = tmp_path / "public"
    saved = fetch_public_corpus(out_dir=pub_dir, presets=("k8s", "postmortems"), client=client)
    client.close()

    assert len(saved) == 2
    pods_text = (pub_dir / "public_k8s-pods.md").read_text(encoding="utf-8")
    assert "# Pods Guide" in pods_text
    assert "{{< note >}}" not in pods_text
    assert "**Document ID:** `k8s-pods`" in pods_text

    # Scale expansion preserves seed docs and hits target chunk count deterministically
    seed = [Document(doc_id="seed-doc", title="Seed", source="seed.md", content="# S\nSeed runbook content for Kubernetes OOMKilled recovery.")]
    expanded = generate_scale_runbooks(seed_docs=seed, target_chunks=120, chunk_size=450, chunk_overlap=80)
    assert expanded[0].doc_id == "seed-doc"
    chunks = chunk_documents(expanded, chunk_size=450, chunk_overlap=80)
    assert len(chunks) >= 120

    merged = load_or_build_scale_corpus(
        seed_dir=PROJECT_ROOT / "data" / "corpus",
        target_chunks=200,
        public_dir=pub_dir,
    )
    doc_ids = {d.doc_id for d in merged}
    assert "k8s-pod-crashloop" in doc_ids
    assert "k8s-pods" in doc_ids


def test_in_memory_vector_cache_and_bm25_argpartition():
    embedder = FastHashEmbedder(n_features=64)
    chunks = [
        Chunk(
            chunk_id=f"d{i}#c0",
            doc_id=f"d{i}",
            title=f"Doc {i}",
            source=f"d{i}.md",
            section="Triage",
            chunk_index=0,
            text=f"Service runbook number {i} for Exit Code {130 + i} and Kubernetes pod troubleshooting.",
        )
        for i in range(40)
    ]
    vecs = embedder.embed_documents([c.text for c in chunks])
    store = InMemoryVectorStore()
    store.upsert(chunks, vecs)

    q_vec = embedder.embed_query("Exit Code 137 Kubernetes pod")
    hits1 = store.search(q_vec, top_k=5)
    assert len(hits1) == 5
    assert store._cached_matrix is not None

    # Second unfiltered call uses cached matrix and filtered search skips cache cleanly
    hits2 = store.search(q_vec, top_k=5)
    assert [c.chunk_id for c, _ in hits1] == [c.chunk_id for c, _ in hits2]
    filtered = store.search(q_vec, top_k=5, filters={"doc_id": "d7"})
    assert len(filtered) == 1 and filtered[0][0].doc_id == "d7"

    # Deletion invalidates cached matrix
    assert store.delete_by_doc_id("d7") == 1
    assert store._cached_matrix is None
    assert store.count() == 39

    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)
    bm_hits = bm25.search("Exit Code 137 Kubernetes", top_k=5)
    assert len(bm_hits) == 5
    assert bm_hits[0][0].doc_id == "d7"


def test_scale_benchmark_runner_and_rss(tmp_path: Path):
    rss = get_process_rss_mb()
    assert rss > 0.0

    settings = Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="memory",
        sparse_backend="bm25",
    )
    report = run_scale_benchmark(
        tiers=(150, 400),
        base_settings=settings,
        strategies=("dense_only", "hybrid_rrf_rerank"),
        num_queries=5,
        top_k=5,
        save_dir=tmp_path / "reports",
        notes=["Unit test scale verification run"],
    )
    assert len(report.tiers) == 2
    assert report.tiers[0].actual_chunks >= 150
    assert report.tiers[1].actual_chunks >= 400
    assert report.tiers[1].memory.estimated_vector_mb > 0
    assert len(report.tiers[1].strategies) == 2
    assert (tmp_path / "reports" / "scale_benchmark.json").exists()
    assert (tmp_path / "reports" / "scale_benchmark.md").exists()

    md = render_scale_benchmark_markdown(report)
    assert "Ingestion Throughput & Memory Scaling" in md
    assert "Query Latency (`p50`/`p95`/`p99`) & Quality Under Scale" in md
