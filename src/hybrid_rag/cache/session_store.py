"""SQLite-backed multi-turn session store and sliding-window rate limiter."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from hybrid_rag.models import ChatTurn


def _connect_sqlite(db_path: str | Path) -> sqlite3.Connection:
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, check_same_thread=False, timeout=30.0)
    if path_str != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL")
    return conn


class SessionStore:
    """Persistent SQLite store for multi-turn conversation histories."""

    def __init__(self, db_path: str | Path = ":memory:", max_history_turns: int = 6) -> None:
        self.db_path = str(db_path)
        self.max_history_turns = max_history_turns
        self._lock = threading.Lock()
        self._conn = _connect_sqlite(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_sessions_sid ON chat_sessions(session_id, id)"
            )
            self._conn.commit()

    def get_turns(self, session_id: str) -> list[ChatTurn]:
        limit = max(2, self.max_history_turns * 2)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content FROM chat_sessions
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
        return [ChatTurn(role=r, content=c) for r, c in rows]

    def append_turn_pair(self, session_id: str, user_query: str, assistant_answer: str) -> None:
        now = time.time()
        limit = max(2, self.max_history_turns * 2)
        with self._lock:
            self._conn.executemany(
                "INSERT INTO chat_sessions (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [
                    (session_id, "user", user_query, now),
                    (session_id, "assistant", assistant_answer, now + 1e-6),
                ],
            )
            self._conn.execute(
                """
                DELETE FROM chat_sessions
                WHERE session_id = ? AND id NOT IN (
                    SELECT id FROM chat_sessions WHERE session_id = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (session_id, session_id, limit),
            )
            self._conn.commit()

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return bool(cur.rowcount)

    def close(self) -> None:
        self._conn.close()


class RateLimiter:
    """SQLite-backed sliding-window per-client rate limiter safe across workers."""

    def __init__(self, db_path: str | Path = ":memory:", rpm: int = 0) -> None:
        self.db_path = str(db_path)
        self.rpm = rpm
        self._lock = threading.Lock()
        self._conn = _connect_sqlite(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rate_limits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_id TEXT NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rate_limits_client ON rate_limits(client_id, ts)"
            )
            self._conn.commit()

    def allow(self, client_id: str) -> bool:
        if self.rpm <= 0:
            return True
        now = time.time()
        cutoff = now - 60.0
        with self._lock:
            self._conn.execute("DELETE FROM rate_limits WHERE ts < ?", (cutoff,))
            row = self._conn.execute(
                "SELECT COUNT(*) FROM rate_limits WHERE client_id = ? AND ts >= ?",
                (client_id, cutoff),
            ).fetchone()
            count = int(row[0]) if row else 0
            if count >= self.rpm:
                self._conn.commit()
                return False
            self._conn.execute(
                "INSERT INTO rate_limits (client_id, ts) VALUES (?, ?)",
                (client_id, now),
            )
            self._conn.commit()
            return True

    def close(self) -> None:
        self._conn.close()
