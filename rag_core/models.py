from pydantic import BaseModel, Field
from typing import List, Optional

class Document(BaseModel):
    """Raw document metadata and content."""
    doc_id: str = Field(..., description="Unique identifier for the document")
    title: Optional[str] = Field(None, description="Document title if available")
    content: str = Field(..., description="Full raw text of the document")
    metadata: Optional[dict] = Field(default_factory=dict, description="Arbitrary additional metadata")

class Chunk(BaseModel):
    """A piece of a document produced by semantic chunking."""
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    doc_id: str = Field(..., description="Parent document identifier")
    text: str = Field(..., description="Chunk text content")
    start_idx: int = Field(..., description="Character offset where the chunk starts in the document")
    end_idx: int = Field(..., description="Character offset where the chunk ends in the document")
    metadata: Optional[dict] = Field(default_factory=dict, description="Additional metadata such as page number, headings, etc.")

class RetrievalResult(BaseModel):
    """Result of a retrieval query containing ranked chunks."""
    query: str = Field(..., description="Original user query")
    chunks: List[Chunk] = Field(..., description="Ordered list of retrieved chunks")
    scores: List[float] = Field(..., description="Corresponding relevance scores for each chunk")
    metadata: Optional[dict] = Field(default_factory=dict, description="Optional extra information such as latency, model used, etc.")
