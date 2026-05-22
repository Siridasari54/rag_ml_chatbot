import numpy as np
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

_NO_CONTEXT_PHRASE = "this topic isn't covered in the uploaded documents"


def calculate_confidence_score(
    retrieved_sources: List[Dict[str, Any]],
    response: str,
    embeddings=None,
) -> float:
    """
    Computes a heuristic RAG confidence score in [0.0, 1.0].

    Components:
    1. Normalised average retrieval score from the hybrid retriever (70%).
    2. Semantic cosine similarity between response and source chunks (30%).

    FIX: RRF scores are tiny (typically 0.008–0.016). Using them raw at 70%
    weight made the combined score near-zero regardless of quality. Scores
    are now min-max normalised to [0, 1] before combining.
    """
    if not retrieved_sources:
        return 0.0

    if _NO_CONTEXT_PHRASE in response.lower():
        return 0.0

    # 1. Normalised retrieval score
    raw_scores = [src.get("score", 0.0) for src in retrieved_sources]
    avg_retrieval_score = _normalise_scores(raw_scores)

    # 2. Semantic grounding via batched cosine similarity
    avg_semantic_similarity = _compute_semantic_similarity(
        response, retrieved_sources, embeddings
    )

    combined = 0.7 * avg_retrieval_score + 0.3 * avg_semantic_similarity
    return float(np.clip(combined, 0.0, 1.0))


def _normalise_scores(scores: List[float]) -> float:
    """
    Min-max normalises a list of scores to [0, 1] and returns the mean.
    Falls back to the raw mean if all scores are identical (avoids divide-by-zero).
    """
    if not scores:
        return 0.0
    arr = np.array(scores, dtype=float)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        # All scores identical — normalise to 1.0 if non-zero, else 0.0
        return 1.0 if mx > 0 else 0.0
    normalised = (arr - mn) / (mx - mn)
    return float(np.mean(normalised))


def _compute_semantic_similarity(
    response: str,
    retrieved_sources: List[Dict[str, Any]],
    embeddings=None,
) -> float:
    """Returns mean cosine similarity between response and each source chunk."""
    emb_service = _resolve_embeddings(embeddings)
    if emb_service is None:
        return 0.0

    try:
        contents = [src.get("content", "") for src in retrieved_sources if src.get("content")]
        if not contents:
            return 0.0

        # Batch all texts into a single embed_documents() call
        all_texts = [response] + contents
        vectors = np.array(emb_service.embed_documents(all_texts))

        r_vec = vectors[0]
        r_norm = np.linalg.norm(r_vec)
        if r_norm == 0:
            return 0.0

        source_vecs = vectors[1:]
        norms = np.linalg.norm(source_vecs, axis=1)

        valid_mask = norms > 0
        if not np.any(valid_mask):
            return 0.0

        # FIX: explicit nan guard — np.mean on empty array returns nan
        sims = (source_vecs[valid_mask] @ r_vec) / (norms[valid_mask] * r_norm)
        return float(np.mean(sims))

    except Exception as exc:
        logger.warning(f"Semantic similarity computation failed: {exc}")
        return 0.0


def _resolve_embeddings(embeddings=None):
    """Returns an embeddings service, always going through ModelManager singleton."""
    if embeddings is not None:
        return embeddings

    try:
        import streamlit as st
        retriever = st.session_state.get("retriever")
        if retriever and hasattr(retriever, "embeddings"):
            return retriever.embeddings
    except Exception:
        pass

    # FIX: was constructing HuggingFaceEmbeddings directly, bypassing the
    # ModelManager singleton and loading the model a second time into memory.
    # Always go through ModelManager so only one instance ever exists.
    try:
        from utils.model_manager import ModelManager
        return ModelManager.get_embeddings()
    except Exception as exc:
        logger.error(f"Could not resolve embeddings via ModelManager: {exc}")
        return None