"""Configuration settings for the Hybrid RAG system.

All environment variables are loaded via ``python-dotenv`` in the main app.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    # Core paths
    PROJECT_ROOT: Path = Field(default=Path(__file__).resolve().parents[2])
    DATA_DIR: Path = Field(default=PROJECT_ROOT / "data")
    CHROMA_DB_DIR: Path = Field(default=DATA_DIR / "chroma")

    # Chunking parameters
    DEFAULT_CHUNK_SIZE: int = Field(default=1000, description="Chunk size in characters")
    DEFAULT_CHUNK_OVERLAP: int = Field(default=200, description="Overlap between chunks")

    # Retrieval parameters
    DEFAULT_TOP_K: int = Field(default=10, description="Number of top chunks to retrieve")
    DEFAULT_ALPHA: float = Field(default=0.5, description="Weight for hybrid retrieval (0=lexical,1=semantic)")

    # Model configuration (using Groq as placeholder)
    GROQ_API_KEY: str = Field(default=os.getenv("GROQ_API_KEY", ""))
    DEFAULT_MODEL: str = Field(default="mixtral-8x7b-32768")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# Export a singleton settings instance for the whole application
settings = Settings()
