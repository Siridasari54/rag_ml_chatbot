"""Strategy definitions and implementations for the Hybrid RAG system."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

from .models import Chunk, RetrievalResult
from .repositories import ChromaRepository

try:
    from rank_bm25 import BM25Okapi
    import nltk
    nltk.download('punkt', quiet=True)
except Exception:
    BM25Okapi = None

logger = logging.getLogger(__name__)


class RetrieverStrategy(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10) -> List[Chunk]:
        ...


class HybridRetriever(RetrieverStrategy):

    def __init__(self, alpha: float = 0.5, top_k: int = 10):
        self.alpha = alpha
        self.top_k = top_k
        self.chroma_repo = ChromaRepository.instance()
        self._bm25 = None
        self._bm25_corpus = []
        self.chunks: list = []

    def save(self, prefix: str) -> None:
        import os, pickle
        os.makedirs("storage", exist_ok=True)
        path = os.path.join("storage", f"{prefix}_state.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)

    def load(self, prefix: str) -> bool:
        import os, pickle
        path = os.path.join("storage", f"{prefix}_state.pkl")
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        if isinstance(loaded, dict):
            self.__dict__.update(loaded)
        else:
            self.__dict__.update(loaded.__dict__)
        return True

    def build_indices(self, chunks):
        self.chroma_repo.upsert_chunks(chunks)
        self.chunks = list(chunks)

    def _ensure_bm25(self) -> None:
        if BM25Okapi is None:
            logger.warning("rank_bm25 not installed; falling back to semantic only.")
            return
        if self._bm25 is None:
            # FIX #10: Guard against requesting more results than documents stored.
            # ChromaDB raises InvalidArgumentError if n_results > collection size.
            total = self.chroma_repo.count()
            if total == 0:
                logger.warning("ChromaDB collection is empty; BM25 index not built.")
                return
            safe_k = min(1000, total)
            all_chunks = self.chroma_repo.search("", top_k=safe_k)
            self._bm25_corpus = [chunk.text.split() for chunk in all_chunks]
            if self._bm25_corpus:
                self._bm25 = BM25Okapi(self._bm25_corpus)
                self._bm25_chunks = all_chunks
            else:
                self._bm25 = None

    def retrieve(self, query: str, top_k: int | None = None) -> List[Chunk]:
        top_k = top_k or self.top_k
        semantic_chunks = self.chroma_repo.search(query, top_k=top_k)
        lexical_chunks: List[Chunk] = []
        if BM25Okapi is not None:
            self._ensure_bm25()
            if self._bm25:
                tokenized_query = query.split()
                scores = self._bm25.get_scores(tokenized_query)
                top_idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
                lexical_chunks = [self._bm25_chunks[i] for i in top_idxs]
        merged: List[Chunk] = []
        s_idx, l_idx = 0, 0
        while len(merged) < top_k:
            if s_idx < len(semantic_chunks) and (l_idx >= len(lexical_chunks) or self.alpha >= 0.5):
                merged.append(semantic_chunks[s_idx])
                s_idx += 1
            elif l_idx < len(lexical_chunks):
                merged.append(lexical_chunks[l_idx])
                l_idx += 1
            else:
                break
        return merged[:top_k]


class RerankerStrategy(ABC):
    @abstractmethod
    def rerank(self, query: str, chunks: List[Chunk]) -> RetrievalResult:
        ...


class CrossEncoderReranker(RerankerStrategy):

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, chunks: List[Chunk]) -> RetrievalResult:
        self._load_model()
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(pairs)
        sorted_pairs = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        sorted_chunks, sorted_scores = zip(*sorted_pairs) if sorted_pairs else ([], [])
        return RetrievalResult(
            query=query,
            chunks=list(sorted_chunks),
            scores=list(sorted_scores),
        )