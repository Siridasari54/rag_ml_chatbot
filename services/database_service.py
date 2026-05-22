import sqlite3
import json
import time
import logging
from typing import List, Dict, Any, Optional
from config.settings import DB_PATH

logger = logging.getLogger(__name__)


class DatabaseService:
    """
    Handles persistence of chat history, uploaded document metadata,
    evaluations, and token statistics using an SQLite database.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()
        self._ensure_extra_columns()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id            TEXT PRIMARY KEY,
                    filename      TEXT NOT NULL,
                    file_hash     TEXT UNIQUE NOT NULL,
                    summary       TEXT,
                    starter_questions TEXT,
                    num_chunks    INTEGER,
                    upload_time   REAL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id   TEXT PRIMARY KEY,
                    session_name TEXT NOT NULL,
                    created_at   REAL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id         TEXT NOT NULL,
                    role               TEXT CHECK(role IN ('user','assistant')) NOT NULL,
                    content            TEXT NOT NULL,
                    timestamp          REAL,
                    prompt_tokens      INTEGER DEFAULT 0,
                    completion_tokens  INTEGER DEFAULT 0,
                    total_tokens       INTEGER DEFAULT 0,
                    confidence_score   REAL DEFAULT 0.0,
                    retrieved_sources  TEXT,
                    rewritten_query    TEXT,
                    is_cache_hit       INTEGER DEFAULT 0,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id                TEXT NOT NULL,
                    query                     TEXT NOT NULL,
                    answer                    TEXT NOT NULL,
                    faithfulness              REAL,
                    answer_relevancy          REAL,
                    context_precision         REAL,
                    context_recall            REAL,
                    faithfulness_reason       TEXT,
                    answer_relevancy_reason   TEXT,
                    context_precision_reason  TEXT,
                    context_recall_reason     TEXT,
                    timestamp                 REAL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunk_quality (
                    chunk_id               TEXT PRIMARY KEY,
                    low_faithfulness_count INTEGER DEFAULT 0
                )
            """)
            conn.commit()

    def _ensure_extra_columns(self):
        """
        Safe migration: adds columns that may be missing in older DB files.
        Called on every startup so legacy databases are upgraded in place.
        """
        migrations = [
            ("chat_history",  "is_cache_hit INTEGER DEFAULT 0"),
            ("documents",     "starter_questions TEXT"),
        ]
        with self._get_connection() as conn:
            for table, col_def in migrations:
                col_name = col_def.split()[0]
                try:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")
                    conn.commit()
                    logger.info(f"Migration: added '{col_name}' to '{table}'")
                except sqlite3.OperationalError:
                    pass  # column already exists

    # ── Document metadata ─────────────────────────────────────────────────────

    def log_document(self, doc_id: str, filename: str, file_hash: str,
                     summary: str, num_chunks: int):
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO documents
                        (id, filename, file_hash, summary, num_chunks, upload_time)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (doc_id, filename, file_hash, summary, num_chunks, time.time()))
                conn.commit()
        except Exception as e:
            logger.error(f"log_document error: {e}")

    def update_document_summary(self, doc_id: str, summary: str):
        """Patches the summary field once the background LLM call finishes."""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "UPDATE documents SET summary = ? WHERE id = ?",
                    (summary, doc_id)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"update_document_summary error: {e}")

    def update_document_questions(self, doc_id: str, questions: List[str]):
        """
        Stores starter questions as a JSON list so the chat tab can read
        them on the next rerun without another LLM call.
        """
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "UPDATE documents SET starter_questions = ? WHERE id = ?",
                    (json.dumps(questions), doc_id)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"update_document_questions error: {e}")

    def get_all_starter_questions(self) -> List[str]:
        """Returns all stored starter questions across all documents."""
        try:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT starter_questions FROM documents WHERE starter_questions IS NOT NULL"
                ).fetchall()
            questions = []
            for row in rows:
                try:
                    questions.extend(json.loads(row["starter_questions"]))
                except Exception:
                    pass
            return questions[:6]   # cap at 6 to keep the UI clean
        except Exception as e:
            logger.error(f"get_all_starter_questions error: {e}")
            return []

    def get_all_documents(self) -> List[Dict[str, Any]]:
        try:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY upload_time DESC"
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"get_all_documents error: {e}")
            return []

    def clear_documents(self):
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM documents")
                conn.commit()
        except Exception as e:
            logger.error(f"clear_documents error: {e}")

    # ── Session management ────────────────────────────────────────────────────

    def create_session(self, session_id: str, session_name: str):
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR IGNORE INTO sessions (session_id, session_name, created_at)
                    VALUES (?, ?, ?)
                """, (session_id, session_name, time.time()))
                conn.commit()
        except Exception as e:
            logger.error(f"create_session error: {e}")

    def get_all_sessions(self) -> List[Dict[str, Any]]:
        try:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY created_at DESC"
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"get_all_sessions error: {e}")
            return []

    def rename_session(self, session_id: str, new_name: str):
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "UPDATE sessions SET session_name = ? WHERE session_id = ?",
                    (new_name, session_id)
                )
                conn.commit()
        except Exception as e:
            logger.error(f"rename_session error: {e}")

    def delete_session(self, session_id: str):
        try:
            with self._get_connection() as conn:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                conn.commit()
        except Exception as e:
            logger.error(f"delete_session error: {e}")

    # ── Chat history ──────────────────────────────────────────────────────────

    def add_chat_message(self, session_id: str, role: str, content: str,
                         prompt_tokens: int = 0, completion_tokens: int = 0,
                         total_tokens: int = 0, confidence_score: float = 0.0,
                         retrieved_sources: List[Dict[str, Any]] = None,
                         rewritten_query: str = "", is_cache_hit: int = 0):
        try:
            sources_json = json.dumps(retrieved_sources) if retrieved_sources else "[]"
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO chat_history
                        (session_id, role, content, timestamp,
                         prompt_tokens, completion_tokens, total_tokens,
                         confidence_score, retrieved_sources, rewritten_query, is_cache_hit)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (session_id, role, content, time.time(),
                      prompt_tokens, completion_tokens, total_tokens,
                      confidence_score, sources_json, rewritten_query, is_cache_hit))
                conn.commit()
        except Exception as e:
            logger.error(f"add_chat_message error: {e}")

    def get_chat_history(self, session_id: str) -> List[Dict[str, Any]]:
        try:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM chat_history WHERE session_id = ? ORDER BY timestamp ASC",
                    (session_id,)
                ).fetchall()
                history = []
                for row in rows:
                    item = dict(row)
                    item["retrieved_sources"] = json.loads(item["retrieved_sources"]) \
                        if item.get("retrieved_sources") else []
                    history.append(item)
                return history
        except Exception as e:
            logger.error(f"get_chat_history error: {e}")
            return []

    def clear_chat_history(self, session_id: str):
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM evaluations WHERE session_id = ?", (session_id,))
                conn.commit()
        except Exception as e:
            logger.error(f"clear_chat_history error: {e}")

    # ── Evaluations ───────────────────────────────────────────────────────────

    def log_evaluation(self, session_id: str, query: str, answer: str,
                       faithfulness: float, faithfulness_reason: str,
                       answer_relevancy: float, answer_relevancy_reason: str,
                       context_precision: float, context_precision_reason: str,
                       context_recall: float, context_recall_reason: str):
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO evaluations (
                        session_id, query, answer,
                        faithfulness, faithfulness_reason,
                        answer_relevancy, answer_relevancy_reason,
                        context_precision, context_precision_reason,
                        context_recall, context_recall_reason,
                        timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (session_id, query, answer,
                      faithfulness, faithfulness_reason,
                      answer_relevancy, answer_relevancy_reason,
                      context_precision, context_precision_reason,
                      context_recall, context_recall_reason,
                      time.time()))
                conn.commit()
        except Exception as e:
            logger.error(f"log_evaluation error: {e}")

    def get_evaluations(self, session_id: str) -> List[Dict[str, Any]]:
        try:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM evaluations WHERE session_id = ? ORDER BY timestamp DESC",
                    (session_id,)
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"get_evaluations error: {e}")
            return []

    # ── Token analytics ───────────────────────────────────────────────────────

    def get_session_token_usage(self, session_id: str) -> Dict[str, int]:
        try:
            with self._get_connection() as conn:
                row = conn.execute("""
                    SELECT SUM(prompt_tokens)     AS prompt,
                           SUM(completion_tokens) AS completion,
                           SUM(total_tokens)      AS total
                    FROM chat_history WHERE session_id = ?
                """, (session_id,)).fetchone()
                if row and row["total"]:
                    return {"prompt": row["prompt"], "completion": row["completion"], "total": row["total"]}
        except Exception as e:
            logger.error(f"get_session_token_usage error: {e}")
        return {"prompt": 0, "completion": 0, "total": 0}

    def get_all_time_token_usage(self) -> Dict[str, int]:
        try:
            with self._get_connection() as conn:
                row = conn.execute("""
                    SELECT SUM(prompt_tokens)     AS prompt,
                           SUM(completion_tokens) AS completion,
                           SUM(total_tokens)      AS total
                    FROM chat_history
                """).fetchone()
                if row and row["total"]:
                    return {"prompt": row["prompt"], "completion": row["completion"], "total": row["total"]}
        except Exception as e:
            logger.error(f"get_all_time_token_usage error: {e}")
        return {"prompt": 0, "completion": 0, "total": 0}

    # ── Chunk quality (faithfulness penalty loop) ─────────────────────────────

    def update_chunk_quality(self, chunk_id: str, faithfulness_score: float):
        if faithfulness_score >= 0.6:
            return
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO chunk_quality (chunk_id, low_faithfulness_count)
                    VALUES (?, 1)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        low_faithfulness_count = low_faithfulness_count + 1
                """, (chunk_id,))
                conn.commit()
        except Exception as e:
            logger.error(f"update_chunk_quality error: {e}")

    def get_chunk_penalties(self) -> Dict[str, int]:
        try:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT chunk_id, low_faithfulness_count FROM chunk_quality"
                ).fetchall()
                return {r["chunk_id"]: r["low_faithfulness_count"] for r in rows}
        except Exception as e:
            logger.error(f"get_chunk_penalties error: {e}")
            return {}

    def get_cache_stats(self) -> Dict[str, int]:
        """Public method for cache hit/miss analytics — avoids exposing _get_connection."""
        try:
            with self._get_connection() as conn:
                total = conn.execute(
                    "SELECT COUNT(*) FROM chat_history WHERE role = 'assistant'"
                ).fetchone()[0]
                hits = conn.execute(
                    "SELECT COUNT(*) FROM chat_history WHERE role = 'assistant' AND is_cache_hit = 1"
                ).fetchone()[0]
            return {"total": total, "hits": hits, "misses": total - hits}
        except Exception as e:
            logger.error(f"get_cache_stats error: {e}")
            return {"total": 0, "hits": 0, "misses": 0}