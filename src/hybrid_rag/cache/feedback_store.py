"""SQLite-backed user feedback store turning failed queries into candidate golden cases."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hybrid_rag.models import GoldenCase


class FeedbackSubmission(BaseModel):
    """API payload submitted when a user marks an answer thumbs-up or thumbs-down."""

    query: str = Field(..., min_length=2)
    answer: str = ""
    strategy: str = "hybrid_rrf_rerank"
    rating: Literal["up", "down"]
    reason: str = ""
    citations: list[str] = Field(default_factory=list)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    reference_answer: str = ""


class FeedbackRecord(BaseModel):
    """Stored user feedback entry plus derived candidate GoldenCase when thumbs-down."""

    feedback_id: str
    query: str
    answer: str
    strategy: str
    rating: Literal["up", "down"]
    reason: str = ""
    citations: list[str] = Field(default_factory=list)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    candidate_case: GoldenCase | None = None
    promoted: bool = False
    created_at: float


class FeedbackStore:
    """Persists query ratings and extracts candidate GoldenCases from thumbs-down failures."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_feedback (
                feedback_id TEXT PRIMARY KEY,
                rating TEXT NOT NULL,
                record_json TEXT NOT NULL,
                promoted INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def record_feedback(self, sub: FeedbackSubmission) -> FeedbackRecord:
        fid = f"fb-{uuid.uuid4().hex[:8]}"
        candidate: GoldenCase | None = None
        if sub.rating == "down":
            doc_ids = list(dict.fromkeys(sub.expected_doc_ids or sub.retrieved_doc_ids[:2]))
            candidate = GoldenCase(
                case_id=fid,
                category="user_feedback",
                split="held_out",
                query=sub.query.strip(),
                expected_doc_ids=doc_ids,
                expected_keywords=sub.expected_keywords or [],
                reference_answer=(sub.reference_answer or sub.reason or sub.answer[:240] or "Needs review.").strip(),
                unanswerable=False,
            )

        rec = FeedbackRecord(
            feedback_id=fid,
            query=sub.query,
            answer=sub.answer,
            strategy=sub.strategy,
            rating=sub.rating,
            reason=sub.reason,
            citations=sub.citations,
            retrieved_doc_ids=sub.retrieved_doc_ids,
            candidate_case=candidate,
            promoted=False,
            created_at=time.time(),
        )
        with self._lock:
            self._conn.execute(
                "INSERT INTO query_feedback (feedback_id, rating, record_json, promoted, created_at) VALUES (?, ?, ?, 0, ?)",
                (fid, sub.rating, rec.model_dump_json(), rec.created_at),
            )
            self._conn.commit()
        return rec

    def list_feedback(self, rating: Literal["up", "down"] | None = None, limit: int = 100) -> list[FeedbackRecord]:
        with self._lock:
            if rating is not None:
                rows = self._conn.execute(
                    "SELECT record_json, promoted FROM query_feedback WHERE rating = ? ORDER BY created_at DESC LIMIT ?",
                    (rating, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT record_json, promoted FROM query_feedback ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out: list[FeedbackRecord] = []
        for raw_json, promoted in rows:
            rec = FeedbackRecord.model_validate_json(raw_json)
            rec.promoted = bool(promoted)
            out.append(rec)
        return out

    def promote_to_golden(self, feedback_id: str, golden_path: str | Path) -> GoldenCase | None:
        row = self._conn.execute(
            "SELECT record_json FROM query_feedback WHERE feedback_id = ?",
            (feedback_id,),
        ).fetchone()
        if not row:
            return None
        rec = FeedbackRecord.model_validate_json(row[0])
        if rec.candidate_case is None:
            return None

        target = Path(golden_path)
        existing = json.loads(target.read_text(encoding="utf-8")) if target.exists() else []
        existing_ids = {item.get("case_id") for item in existing}
        if rec.candidate_case.case_id not in existing_ids:
            existing.append(rec.candidate_case.model_dump())
            target.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

        self._conn.execute("UPDATE query_feedback SET promoted = 1 WHERE feedback_id = ?", (feedback_id,))
        self._conn.commit()
        return rec.candidate_case

    def summary(self) -> dict[str, int]:
        up = int(self._conn.execute("SELECT COUNT(*) FROM query_feedback WHERE rating = 'up'").fetchone()[0])
        down = int(self._conn.execute("SELECT COUNT(*) FROM query_feedback WHERE rating = 'down'").fetchone()[0])
        promoted = int(self._conn.execute("SELECT COUNT(*) FROM query_feedback WHERE promoted = 1").fetchone()[0])
        return {"thumbs_up": up, "thumbs_down": down, "promoted_candidates": promoted}

    def close(self) -> None:
        self._conn.close()
