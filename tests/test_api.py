"""FastAPI integration tests using fast deterministic backends."""

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.config import PROJECT_ROOT, Settings


def _make_test_client(tmp_path: Path, **overrides) -> TestClient:
    settings = Settings(
        embedding_backend="tfidf",
        reranker_backend="lexical",
        vector_store_backend="memory",
        llm_provider="mock",
        cache_db_path=str(tmp_path / "cache.db"),
        sessions_db_path=str(tmp_path / "sessions.db"),
        rate_limit_db_path=str(tmp_path / "rate_limits.db"),
        corpus_dir=str(PROJECT_ROOT / "data" / "corpus"),
        golden_dataset_path=str(PROJECT_ROOT / "data" / "eval" / "golden_dataset.json"),
        thresholds_path=str(PROJECT_ROOT / "config" / "eval_thresholds_fast.yaml"),
        reports_dir=str(tmp_path / "reports"),
        **overrides,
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


def test_api_streaming_and_multiturn_session(tmp_path: Path):
    with _make_test_client(tmp_path) as client:
        # Turn 1 via SSE stream
        with client.stream(
            "POST",
            "/api/query/stream",
            json={
                "query": "What causes Exit Code 137 OOMKilled in Kubernetes pods?",
                "strategy": "hybrid_rrf_rerank",
                "top_k": 4,
                "session_id": "s-1",
            },
        ) as resp:
            assert resp.status_code == 200
            raw_sse = resp.read().decode("utf-8")

        events = []
        for block in raw_sse.strip().split("\n\n"):
            ev_name = ""
            ev_data = ""
            for line in block.splitlines():
                if line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    ev_data += line[5:].strip()
            if ev_name:
                events.append((ev_name, json.loads(ev_data)))

        names = [e[0] for e in events]
        assert names[0] == "metadata"
        assert "token" in names
        assert names[-1] == "done"
        done_payload = events[-1][1]
        assert done_payload["session_id"] == "s-1"
        assert len(done_payload["citations"]) >= 1

        # Turn 2 follow-up using stored session_id should condense and retrieve k8s-pod-crashloop
        r_followup = client.post(
            "/api/query",
            json={
                "query": "How do I fix that?",
                "strategy": "hybrid_rrf_rerank",
                "top_k": 4,
                "session_id": "s-1",
            },
        )
        assert r_followup.status_code == 200
        d_follow = r_followup.json()
        assert d_follow["condensed_query"] is not None
        assert "137" in d_follow["condensed_query"].lower()
        assert d_follow["retrieved_chunks"][0]["chunk"]["doc_id"] == "k8s-pod-crashloop"

        r_sess = client.get("/api/sessions/s-1")
        assert r_sess.status_code == 200
        assert len(r_sess.json()["turns"]) == 4

        r_del_sess = client.delete("/api/sessions/s-1")
        assert r_del_sess.status_code == 200
        assert r_del_sess.json()["cleared"] is True


def test_api_security_upload_limits_and_rate_limiting(tmp_path: Path):
    with _make_test_client(tmp_path, api_key="secret-key", max_upload_bytes=120, rate_limit_rpm=3) as client:
        # Health stays accessible without API key
        assert client.get("/health").status_code == 200

        # Protected endpoints require API key
        assert client.get("/api/corpus").status_code == 401
        assert client.get("/api/corpus", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/api/corpus", headers={"Authorization": "Bearer secret-key"}).status_code == 200

        headers = {"X-API-Key": "secret-key"}

        # Disallowed extension -> 400
        r_bad_ext = client.post(
            "/api/ingest",
            headers=headers,
            files={"file": ("malware.exe", b"mz", "application/octet-stream")},
        )
        assert r_bad_ext.status_code == 400

        # Oversized upload -> 413
        r_too_big = client.post(
            "/api/ingest",
            headers=headers,
            files={"file": ("big.md", b"x" * 200, "text/markdown")},
        )
        assert r_too_big.status_code == 413

        # Rate limit (3rd request within 60s succeeds -> 4th fails with 429; note 2 /api/ingest calls already counted!)
        r_ok = client.post("/api/query", headers=headers, json={"query": "Exit Code 137"})
        assert r_ok.status_code == 200
        r_429 = client.post("/api/query", headers=headers, json={"query": "Exit Code 137"})
        assert r_429.status_code == 429
        assert r_429.headers.get("Retry-After") == "60"


def test_api_metrics_batch_ingest_and_tuning(tmp_path: Path):
    with _make_test_client(tmp_path, json_logs=True) as client:
        r_q = client.post("/api/query", json={"query": "Exit Code 137 OOMKilled"})
        assert r_q.status_code == 200
        assert "X-Request-ID" in r_q.headers

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        body = r_metrics.text
        assert "hybrid_rag_http_requests_total" in body
        assert "hybrid_rag_stage_latency_ms_sum" in body
        assert "hybrid_rag_llm_tokens_total" in body

        # Batch ingestion (HTML + Markdown)
        r_batch = client.post(
            "/api/ingest/batch",
            files=[
                ("files", ("guide.html", b"<html><head><title>HTML SOP</title></head><body><h1>HTML SOP</h1><p>Check canary error rate.</p></body></html>", "text/html")),
                ("files", ("extra.md", b"# Extra Runbook\nCheck Redis maxmemory.", "text/markdown")),
            ],
        )
        assert r_batch.status_code == 200
        job_id = r_batch.json()["job_id"]

        for _ in range(20):
            r_job = client.get(f"/api/ingest/jobs/{job_id}")
            assert r_job.status_code == 200
            if r_job.json()["status"] == "completed":
                break
            time.sleep(0.05)
        assert r_job.json()["status"] == "completed"
        assert r_job.json()["chunks_added"] >= 2
        assert client.get("/api/ingest/jobs/missing-job").status_code == 404

        # Hyperparameter tuning endpoints
        r_tune = client.post("/api/eval/tune?max_cases=4")
        assert r_tune.status_code == 200
        assert len(r_tune.json()["trials"]) >= 2

        r_get_tune = client.get("/api/eval/tuning")
        assert r_get_tune.status_code == 200
        assert len(r_get_tune.json()["trials"]) >= 2
