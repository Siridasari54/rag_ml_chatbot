import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

class ModelManager:
    """
    Global singleton to manage large machine learning models and ensure they are
    only loaded into memory once across all sessions.
    """
    _embeddings_instance = None
    _cross_encoder_instance = None
    _lock = threading.Lock()

    @classmethod
    def get_embeddings(cls):
        """Returns the shared HuggingFaceEmbeddings instance."""
        if cls._embeddings_instance is None:
            with cls._lock:
                # Double-checked locking
                if cls._embeddings_instance is None:
                    from langchain_huggingface import HuggingFaceEmbeddings
                    from config.settings import EMBEDDING_MODEL_NAME
                    logger.info(f"Loading embedding model into memory: {EMBEDDING_MODEL_NAME}")
                    try:
                        cls._embeddings_instance = HuggingFaceEmbeddings(
                            model_name=EMBEDDING_MODEL_NAME
                        )
                    except Exception as e:
                        logger.error(f"Failed to load embeddings: {e}")
                        raise
        return cls._embeddings_instance

    @classmethod
    def get_cross_encoder(cls):
        """Returns the shared CrossEncoder instance."""
        if cls._cross_encoder_instance is None:
            with cls._lock:
                if cls._cross_encoder_instance is None:
                    from sentence_transformers import CrossEncoder
                    logger.info("Loading cross-encoder model into memory")
                    try:
                        cls._cross_encoder_instance = CrossEncoder(
                            "cross-encoder/ms-marco-MiniLM-L-6-v2"
                        )
                    except Exception as e:
                        logger.error(f"Failed to load cross-encoder: {e}")
                        raise
        return cls._cross_encoder_instance
