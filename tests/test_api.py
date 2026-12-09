"""FastAPI integration tests using fast deterministic backends."""

from pathlib import Path

from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.config import PROJECT_ROOT, Settings


def _make_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="memory",
        llm_provider="mock",
        cache_db_path=str(tmp_path / "cache.db"),
        corpus_dir=str(PROJECT_ROOT / "data" / "corpus"),
        golden_dataset_path=str(PROJECT_ROOT / "data" / "eval" / "golden_dataset.json"),
        thresholds_path=str(PROJECT_ROOT / "config" / "eval_thresholds_fast.yaml"),
        reports_dir=str(tmp_path / "reports"),
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_api_end_to_end_query_cache_ingest_and_eval(tmp_path: Path):
    with _make_test_client(tmp_path) as client:
        # Dashboard & health
        r_dash = client.get("/")
        assert r_dash.status_code == 200
        assert "HybridRAG-Eval" in r_dash.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["indexed_chunks"] > 0

        # Corpus summary
        r_corpus = client.get("/api/corpus")
        assert r_corpus.status_code == 200
        assert r_corpus.json()["total_documents"] >= 8

        # First query -> cache miss
        q_payload = {
            "query": "How do you triage PostgreSQL SQLSTATE 40P01 deadlocks?",
            "strategy": "hybrid_rrf_rerank",
            "top_k": 4,
            "use_cache": True,
        }
        r_q1 = client.post("/api/query", json=q_payload)
        assert r_q1.status_code == 200
        d1 = r_q1.json()
        assert d1["cache_hit"] is False
        assert len(d1["retrieved_chunks"]) == 4
        assert "postgres-replication-deadlocks" in d1["retrieved_chunks"][0]["chunk"]["doc_id"]

        # Second identical query -> cache hit
        r_q2 = client.post("/api/query", json=q_payload)
        assert r_q2.status_code == 200
        d2 = r_q2.json()
        assert d2["cache_hit"] is True
        assert d2["cache_similarity"] >= 0.99

        # Filtered query must NOT collide with unfiltered cache and must respect metadata filter
        r_filtered = client.post(
            "/api/query",
            json={
                "query": "How do you triage PostgreSQL SQLSTATE 40P01 deadlocks?",
                "strategy": "hybrid_rrf_rerank",
                "top_k": 4,
                "use_cache": True,
                "filters": {"doc_id": "k8s-pod-crashloop"},
            },
        )
        assert r_filtered.status_code == 200
        d_filt = r_filtered.json()
        assert d_filt["cache_hit"] is False
        assert all(rc["chunk"]["doc_id"] == "k8s-pod-crashloop" for rc in d_filt["retrieved_chunks"])

        # High min_score triggers insufficient_context refusal
        r_refusal = client.post(
            "/api/query",
            json={
                "query": "How do you triage PostgreSQL SQLSTATE 40P01 deadlocks?",
                "strategy": "hybrid_rrf_rerank",
                "top_k": 4,
                "use_cache": False,
                "min_score": 999.0,
            },
        )
        assert r_refusal.status_code == 200
        assert r_refusal.json()["insufficient_context"] is True
        assert r_refusal.json()["citations"] == []

        # Live ingestion + re-ingestion cleanup + deletion
        r_ing = client.post(
            "/api/ingest",
            data={
                "title": "Kafka Consumer Lag Runbook",
                "raw_text": "# Kafka Consumer Lag Runbook\n" + ("Check consumer group offsets with kafka-consumer-groups.sh --describe. " * 20),
            },
        )
        assert r_ing.status_code == 200
        initial_chunks = r_ing.json()["chunks_added"]
        assert initial_chunks >= 2

        # Re-ingesting a shorter version of the same doc_id should replace old chunks cleanly
        r_reing = client.post(
            "/api/ingest",
            data={
                "title": "Kafka Consumer Lag Runbook",
                "raw_text": "# Kafka Consumer Lag Runbook\nShort updated note.",
            },
        )
        assert r_reing.status_code == 200
        assert r_reing.json()["chunks_added"] == 1
        corpus_docs = {d["doc_id"]: d for d in client.get("/api/corpus").json()["documents"]}
        assert corpus_docs["custom-kafka-consumer-lag-runbo"]["chunks"] == 1

        # Delete document endpoint
        r_del = client.delete("/api/corpus/custom-kafka-consumer-lag-runbo")
        assert r_del.status_code == 200
        assert r_del.json()["chunks_removed"] == 1
        assert client.delete("/api/corpus/custom-kafka-consumer-lag-runbo").status_code == 404

        # Eval endpoint
        r_eval = client.post("/api/eval/run?top_k=5")
        assert r_eval.status_code == 200
        eval_data = r_eval.json()
        assert len(eval_data["summaries"]) == 4
        assert eval_data["gate_check"]["passed"] is True

        r_latest = client.get("/api/eval/latest")
        assert r_latest.status_code == 200
