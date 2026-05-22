"""Repository layer for persistence using ChromaDB.

The repository follows the Repository design pattern and provides a single
entry‑point for storing and retrieving vectorised chunks. It is implemented as
a singleton so that the entire application shares one persistent client.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings

from .models import Chunk


class ChromaRepository:
    """Singleton repository for ChromaDB.

    Provides methods to upsert chunks and perform similarity search. The
    underlying client is created lazily on first use.
    """

    _instance = None
    _client = None
    _collection = None

    def __new__(cls, *args, **kwargs):  # pragma: no cover – singleton pattern
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, db_dir: Path | str | None = None):
        if self._client is not None:
            # Already initialised
            return
        db_dir = Path(db_dir) if db_dir else Path(__file__).resolve().parents[2] / "data" / "chroma"
        os.makedirs(db_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(db_dir))
        # Use a fixed collection name for the RAG system
        self._collection = self._client.get_or_create_collection(name="rag_chunks")

    # ---------------------------------------------------------------------
    # CRUD operations
    # ---------------------------------------------------------------------
    def upsert_chunks(self, chunks: Sequence[Chunk]):
        """Insert or update a batch of :class:`Chunk` objects.

        Parameters
        ----------
        chunks: Sequence[Chunk]
            The chunks to store. Their ``chunk_id`` is used as the document ID.
        """
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "start_idx": c.start_idx,
                "end_idx": c.end_idx,
            }
            for c in chunks
        ]
        # In a real implementation we would generate embeddings here; for the
        # skeleton we rely on the calling service to provide them via the
        # ``embeddings`` argument.
        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def search(self, query: str, top_k: int = 10) -> List[Chunk]:
        """Perform a similarity search against the stored chunks.

        Returns a list of :class:`Chunk` objects ordered by relevance.
        """
        results = self._collection.query(
            query_texts=[query],
            n_results=top_k,
        )
        chunks: List[Chunk] = []
        for chunk_id, doc, meta in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0]
        ):
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=meta.get("doc_id", ""),
                    text=doc,
                    start_idx=meta.get("start_idx", 0),
                    end_idx=meta.get("end_idx", 0),
                )
            )
        return chunks

    def count(self) -> int:
        """Return the total number of stored chunks."""
        return self._collection.count()

    def delete_all(self) -> None:
        """Delete the entire collection – useful for testing / re‑indexing."""
        self._client.delete_collection(name=self._collection.name)
        self._collection = self._client.get_or_create_collection(name="rag_chunks")

    # ---------------------------------------------------------------------
    # Helper – singleton accessor
    # ---------------------------------------------------------------------
    @classmethod
    def instance(cls) -> "ChromaRepository":
        """Convenient accessor for the singleton instance."""
        if cls._instance is None:
            cls()
        return cls._instance
