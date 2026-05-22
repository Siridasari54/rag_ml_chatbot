import os
import re
import math
import pickle
import numpy as np
import logging
from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from config.settings import STORAGE_DIR, EMBEDDING_MODEL_NAME
from utils.model_manager import ModelManager

logger = logging.getLogger(__name__)

# ── Module-level NLTK singleton (built once per process, shared by all calls) ──
_NLTK_STOP_WORDS: set = set()
_NLTK_STEMMER = None
_NLTK_READY = False


def _ensure_nltk() -> None:
    global _NLTK_STOP_WORDS, _NLTK_STEMMER, _NLTK_READY
    if _NLTK_READY:
        return
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    for resource, kind in [("stopwords", "corpora"), ("punkt", "tokenizers")]:
        try:
            nltk.data.find(f"{kind}/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    _NLTK_STOP_WORDS = set(stopwords.words("english"))
    _NLTK_STEMMER = PorterStemmer()
    _NLTK_READY = True


# FIX: sigmoid defined once at module level — was re-defined inside a loop
# on every call to retrieve(), allocating a new function object each iteration.
def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class HybridRetriever:
    """
    Ensemble Hybrid Retriever combining FAISS (semantic dense search)
    and BM25 (keyword-based sparse search).
    """

    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL_NAME):
        self.embedding_model_name = embedding_model_name
        self.chunks: List[Document] = []
        self.vector_store: FAISS = None
        self.bm25: BM25Okapi = None
        self.cross_encoder = None

    @property
    def embeddings(self):
        return ModelManager.get_embeddings()

    def _tokenize(self, text: str) -> List[str]:
        """BM25 tokenizer using NLTK PorterStemmer and stopword removal."""
        _ensure_nltk()
        clean = "".join(
            c.lower() if c.isalnum() or c.isspace() else " " for c in text
        )
        return [
            _NLTK_STEMMER.stem(w)
            for w in clean.split()
            if w not in _NLTK_STOP_WORDS
        ]

    def _classify_query(self, query: str) -> float:
        """
        Classifies query to determine dynamic alpha.
        - alpha=0.15 → lean BM25 (factual / keyword-heavy queries)
        - alpha=0.85 → lean FAISS (conceptual / contextual queries)
        - alpha=0.5  → balanced fallback
        """
        words = query.strip().split()

        if len(words) < 3:
            return 0.15

        has_number_or_code = any(
            any(c.isdigit() for c in w) or re.search(r"[A-Za-z]+-\d+", w)
            for w in words
        )
        if has_number_or_code:
            return 0.15

        conceptual_keywords = {
            "how", "why", "explain", "relationship", "difference", "describe",
            "concept", "meaning", "summarize", "outline", "understand", "theory",
            "compare", "contrast", "analyze",
        }
        if any(w.lower() in conceptual_keywords for w in words):
            return 0.85

        return 0.5

    def _get_cross_encoder(self):
        if self.cross_encoder is None:
            self.cross_encoder = ModelManager.get_cross_encoder()
        return self.cross_encoder

    def build_indices(self, chunks: List[Document]):
        """Builds both FAISS vector store and BM25 search index from document chunks."""
        if not chunks:
            logger.warning("Empty chunk list provided. Indices will not be built.")
            return

        self.chunks = chunks

        logger.info(
            f"Generating embeddings for {len(chunks)} chunks and building FAISS store..."
        )
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)

        logger.info("Building BM25 sparse index...")
        tokenized_corpus = [self._tokenize(chunk.page_content) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        logger.info("Indices built successfully.")

    def retrieve(self, query: str, top_k: int = 5, alpha: float = 0.5) -> List[Tuple[Document, float]]:
        if not self.chunks or not self.vector_store or not self.bm25:
            logger.warning("Retriever indices not loaded or built.")
            return []

        actual_alpha = self._classify_query(query) if alpha == 0.5 else alpha
        logger.info(f"Using alpha={actual_alpha:.2f} for query: '{query[:60]}'")

        penalties: Dict[str, int] = {}
        try:
            import streamlit as st
            db = st.session_state.get("db")
            if db and hasattr(db, "get_chunk_penalties"):
                penalties = db.get_chunk_penalties()
        except Exception as exc:
            logger.debug(f"Penalty fetch skipped: {exc}")

        k_pool = max(60, top_k * 5)
        dense_results = self.vector_store.similarity_search_with_score(
            query, k=min(k_pool, len(self.chunks))
        )

        tokenized_query = self._tokenize(query)
        sparse_scores = self.bm25.get_scores(tokenized_query)
        top_sparse_indices = np.argsort(sparse_scores)[::-1][:k_pool]

        k_rrf = 60
        rrf_scores: Dict[str, list] = {}

        for rank, (doc, _) in enumerate(dense_results):
            cid = doc.metadata["chunk_id"]
            if cid not in rrf_scores:
                rrf_scores[cid] = [doc, 0.0]
            rrf_scores[cid][1] += actual_alpha * (1.0 / (k_rrf + rank + 1))

        for rank, idx in enumerate(top_sparse_indices):
            doc = self.chunks[idx]
            cid = doc.metadata["chunk_id"]
            if cid not in rrf_scores:
                rrf_scores[cid] = [doc, 0.0]
            rrf_scores[cid][1] += (1.0 - actual_alpha) * (1.0 / (k_rrf + rank + 1))

        combined: List[Tuple[Document, float]] = [
            (doc, score) for doc, score in rrf_scores.values()
        ]
        combined.sort(key=lambda x: x[1], reverse=True)

        seen: set = set()
        deduped: List[Tuple[Document, float]] = []
        for doc, score in combined:
            h = hash(doc.page_content)
            if h not in seen:
                seen.add(h)
                deduped.append((doc, score))

        candidate_pool = deduped[:max(20, top_k)]

        if not candidate_pool:
            return []

        try:
            ce = self._get_cross_encoder()
            pairs = [[query, doc.page_content] for doc, _ in candidate_pool]
            ce_scores = ce.predict(pairs)

            reranked = []
            for i, (doc, _) in enumerate(candidate_pool):
                cid = doc.metadata["chunk_id"]
                # FIX: _sigmoid is now a module-level function, not re-defined per iteration
                final_score = _sigmoid(float(ce_scores[i]))
                penalty_count = penalties.get(cid, 0)
                if penalty_count > 0:
                    final_score *= 0.8 ** penalty_count
                reranked.append((doc, final_score))

            reranked.sort(key=lambda x: x[1], reverse=True)
            return reranked[:top_k]

        except Exception as exc:
            logger.error(f"Cross-encoder re-ranking failed, using hybrid scores: {exc}")
            final_fallback = []
            for doc, score in candidate_pool[:top_k]:
                cid = doc.metadata["chunk_id"]
                p_count = penalties.get(cid, 0)
                if p_count > 0:
                    score *= 0.8 ** p_count
                final_fallback.append((doc, score))
            final_fallback.sort(key=lambda x: x[1], reverse=True)
            return final_fallback

    def save(self, filepath_prefix: str = "retriever_data"):
        """Saves vector index and state to storage directory."""
        os.makedirs(STORAGE_DIR, exist_ok=True)

        faiss_path = STORAGE_DIR / f"{filepath_prefix}_faiss"
        if self.vector_store:
            self.vector_store.save_local(str(faiss_path))

        state_path = STORAGE_DIR / f"{filepath_prefix}_state.pkl"
        with open(state_path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25}, f)

        logger.info(f"Retriever stored in {STORAGE_DIR}")

    def load(self, filepath_prefix: str = "retriever_data") -> bool:
        # FIX: entire method body was un-indented (at module level), causing
        # an IndentationError that prevented the module from importing at all.
        faiss_path = STORAGE_DIR / f"{filepath_prefix}_faiss"
        state_path = STORAGE_DIR / f"{filepath_prefix}_state.pkl"

        if not os.path.exists(state_path) or not os.path.exists(faiss_path):
            logger.warning(
                f"Retriever state not found at prefix '{filepath_prefix}'. "
                "Index will be empty until rebuild."
            )
            return False

        try:
            self.vector_store = FAISS.load_local(
                str(faiss_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            with open(state_path, "rb") as f:
                state = pickle.load(f)
            self.chunks = state["chunks"]
            self.bm25   = state["bm25"]
            logger.info(
                f"Retriever loaded: {len(self.chunks)} chunks from '{filepath_prefix}'."
            )
            return True
        except Exception as exc:
            logger.error(f"Error loading retriever state: {exc}")
            # Reset to clean state so a partial load doesn't leave
            # vector_store set but chunks empty (or vice versa)
            self.chunks       = []
            self.vector_store = None
            self.bm25         = None
            return False