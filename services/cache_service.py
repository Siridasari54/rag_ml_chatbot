import sqlite3
import contextlib
import hashlib
import logging
import time
import json
import numpy as np
from typing import Optional, Dict, Any
from config.settings import DB_PATH

# FIX: single module-level logger — no more inline `import logging` scattered
# across every except block
logger = logging.getLogger(__name__)


class CacheService:
    """
    Persistent smart response cache for DeepLens queries.

    Features:
    - Two-layer lookup: semantic cosine similarity (>0.92) first,
      exact SHA-256 key fallback.
    - Time-to-Live (TTL) automatic expiration.
    - Least-Recently-Used (LRU) eviction when the table is full.
    - JSON-serialised response, sources, and query embeddings.
    """

    def __init__(
        self,
        db_path: str = DB_PATH,
        ttl_seconds: int = 86_400,
        max_entries: int = 100,
    ):
        self.db_path = db_path
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._init_cache_db()

    # ── DB helpers ────────────────────────────────────────────────────────────

    @contextlib.contextmanager
    def _get_conn(self):
        """Context-managed connection that always closes cleanly."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_cache_db(self):
        """Initialises the cache table and indexes."""
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key          TEXT PRIMARY KEY,
                    query              TEXT NOT NULL,
                    doc_hash_combined  TEXT NOT NULL,
                    response           TEXT NOT NULL,
                    sources            TEXT,
                    confidence_score   REAL,
                    prompt_tokens      INTEGER,
                    completion_tokens  INTEGER,
                    total_tokens       INTEGER,
                    created_at         REAL,
                    last_accessed      REAL,
                    query_embedding    TEXT
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_accessed "
                "ON response_cache(last_accessed)"
            )
            # FIX: check column existence before ALTER TABLE so the migration
            # doesn't generate a noisy OperationalError on every healthy startup
            existing_cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(response_cache)").fetchall()
            }
            if "query_embedding" not in existing_cols:
                conn.execute(
                    "ALTER TABLE response_cache ADD COLUMN query_embedding TEXT"
                )
            conn.commit()

    # ── Internal utilities ────────────────────────────────────────────────────

    def _compute_key(self, query: str, doc_hashes: str) -> str:
        payload = f"query:{query.strip().lower()}|docs:{doc_hashes}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def _get_embeddings(self, embeddings=None):
        if embeddings is not None:
            return embeddings
        from utils.model_manager import ModelManager
        return ModelManager.get_embeddings()

    def _touch(self, cache_key: str, conn: sqlite3.Connection):
        """Update last_accessed timestamp (LRU bookkeeping).
        
        Caller is responsible for passing an open connection and committing
        after this call if needed within a larger transaction.
        """
        conn.execute(
            "UPDATE response_cache SET last_accessed = ? WHERE cache_key = ?",
            (time.time(), cache_key),
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self, query: str, active_doc_hashes: str, embeddings=None) -> Optional[Dict[str, Any]]:
        now = time.time()

        # FIX: fetch rows FIRST — only embed if there are actually rows to compare against
        try:
            with self._get_conn() as conn:
                rows = conn.execute(
                    "SELECT * FROM response_cache WHERE doc_hash_combined = ?",
                    (active_doc_hashes,),
                ).fetchall()
        except Exception as exc:
            logger.error(f"Cache row fetch failed: {exc}")
            rows = []

        if rows:
            try:
                emb_svc = self._get_embeddings(embeddings)
                q_vec = np.array(emb_svc.embed_query(query))
                q_norm = np.linalg.norm(q_vec)

                best_sim, best_row = -1.0, None
                for row in rows:
                    entry = dict(row)
                    raw_emb = entry.get("query_embedding")
                    if not raw_emb:
                        continue
                    try:
                        c_vec = np.array(json.loads(raw_emb))
                        c_norm = np.linalg.norm(c_vec)
                        if q_norm > 0 and c_norm > 0:
                            sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
                            if sim > best_sim:
                                best_sim, best_row = sim, entry
                    except Exception as exc:
                        logger.debug(f"Embedding parse error in cache: {exc}")

                if best_sim > 0.92 and best_row is not None:
                    if now - best_row["created_at"] > self.ttl_seconds:
                        self.delete(best_row["cache_key"])
                        return None
                    # FIX: single connection for touch + commit — no second connection opened
                    with self._get_conn() as conn:
                        self._touch(best_row["cache_key"], conn)
                        conn.commit()
                    best_row["sources"] = (
                        json.loads(best_row["sources"]) if best_row.get("sources") else []
                    )
                    return best_row
            except Exception as exc:
                logger.error(f"Semantic cache lookup failed: {exc}")

        # ── Exact key fallback ────────────────────────────────────────────────
        cache_key = self._compute_key(query, active_doc_hashes)
        try:
            with self._get_conn() as conn:
                row = conn.execute(
                    "SELECT * FROM response_cache WHERE cache_key = ?", (cache_key,)
                ).fetchone()
                if row:
                    entry = dict(row)
                    if now - entry["created_at"] > self.ttl_seconds:
                        self.delete(cache_key)
                        return None
                    # FIX: _touch() no longer self-commits — caller commits here
                    self._touch(cache_key, conn)
                    conn.commit()
                    entry["sources"] = (
                        json.loads(entry["sources"]) if entry.get("sources") else []
                    )
                    return entry
        except Exception as exc:
            logger.error(f"Exact cache lookup failed: {exc}")

        return None

    def set(
        self,
        query: str,
        active_doc_hashes: str,
        response: str,
        sources: list,
        confidence_score: float,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        embeddings=None,
    ):
        """Saves a query-response pair to the persistent cache."""
        cache_key = self._compute_key(query, active_doc_hashes)
        now = time.time()
        sources_json = json.dumps(sources) if sources else "[]"

        query_embedding_json: Optional[str] = None
        try:
            emb_svc = self._get_embeddings(embeddings)
            query_embedding_json = json.dumps(emb_svc.embed_query(query))
        except Exception as exc:
            logger.warning(f"Could not generate embedding for cache entry: {exc}")

        try:
            with self._get_conn() as conn:
                # FIX: LRU eviction + INSERT wrapped in one transaction so a
                # crash between DELETE and INSERT can't leave the cache in an
                # inconsistent state
                with conn:
                    count = conn.execute(
                        "SELECT COUNT(*) FROM response_cache"
                    ).fetchone()[0]

                    if count >= self.max_entries:
                        lru = conn.execute(
                            "SELECT cache_key FROM response_cache "
                            "ORDER BY last_accessed ASC LIMIT 1"
                        ).fetchone()
                        if lru:
                            conn.execute(
                                "DELETE FROM response_cache WHERE cache_key = ?",
                                (lru[0],),
                            )

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO response_cache (
                            cache_key, query, doc_hash_combined, response, sources,
                            confidence_score, prompt_tokens, completion_tokens, total_tokens,
                            created_at, last_accessed, query_embedding
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cache_key, query, active_doc_hashes, response, sources_json,
                            confidence_score, prompt_tokens, completion_tokens, total_tokens,
                            now, now, query_embedding_json,
                        ),
                    )
        except Exception as exc:
            logger.error(f"Cache set failed: {exc}")

    def delete(self, cache_key: str):
        """Removes a specific cache entry."""
        try:
            with self._get_conn() as conn:
                conn.execute(
                    "DELETE FROM response_cache WHERE cache_key = ?", (cache_key,)
                )
                conn.commit()
        except Exception as exc:
            logger.error(f"Cache delete failed: {exc}")

    def clear(self):
        """Wipes the entire response cache."""
        try:
            with self._get_conn() as conn:
                conn.execute("DELETE FROM response_cache")
                conn.commit()
        except Exception as exc:
            logger.error(f"Cache clear failed: {exc}")