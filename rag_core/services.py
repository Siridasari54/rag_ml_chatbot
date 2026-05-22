"""Service layer for the Hybrid RAG pipeline.

This module provides high‑level service classes that wrap the lower‑level
strategies and repository. They are thin facades that can be swapped or
extended while keeping the rest of the codebase decoupled.
"""

from __future__ import annotations

import logging
from typing import List

from .models import Document, Chunk, RetrievalResult
from .repositories import ChromaRepository
from .strategies import HybridRetriever, CrossEncoderReranker

logger = logging.getLogger(__name__)


class RewriteService:
    """Rewrite / chunking stage.

    For now this service simply forwards to the existing ``DocumentLoaders``
    utilities (imported lazily to avoid circular imports). In a full
    implementation it would handle cleaning, normalization, and semantic chunking.
    """

    def __init__(self):
        pass

    def split_document(self, doc: Document, chunk_size: int, chunk_overlap: int) -> List[Chunk]:
        # Lazy import to keep the core package independent of the UI layer.
        from loaders.document_loaders import DocumentLoaders

        pages = DocumentLoaders.load_any_document(doc.metadata.get("path", ""), doc.title)
        chunks = DocumentLoaders.split_documents(pages, chunk_size, chunk_overlap)
        # Convert to our ``Chunk`` model – assume each chunk has ``text`` attribute.
        result: List[Chunk] = []
        for i, c in enumerate(chunks):
            result.append(
                Chunk(
                    chunk_id=f"{doc.id}_c{i}",
                    doc_id=doc.id,
                    text=c.page_content,
                    start_idx=c.metadata.get("start", 0),
                    end_idx=c.metadata.get("end", 0),
                    metadata={},
                )
            )
        logger.info("Document %s split into %d chunks", doc.id, len(result))
        return result


class RetrieveService:
    """Retrieval stage using the configured ``HybridRetriever`` strategy."""

    def __init__(self, alpha: float = 0.5, top_k: int = 10):
        self.retriever = HybridRetriever(alpha=alpha, top_k=top_k)

    def retrieve(self, query: str, top_k: int | None = None) -> List[Chunk]:
        chunks = self.retriever.retrieve(query, top_k=top_k)
        logger.info("HybridRetriever returned %d chunks for query '%s'", len(chunks), query)
        return chunks


class RerankService:
    """Rerank retrieved chunks using a cross‑encoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.reranker = CrossEncoderReranker(model_name=model_name)

    def rerank(self, query: str, chunks: List[Chunk]) -> RetrievalResult:
        result = self.reranker.rerank(query, chunks)
        logger.info("Reranked %d chunks for query '%s'", len(chunks), query)
        return result


class RefineService:
    """Context refinement stage.

    In this simplified version we just pass the chunks through. Real
    implementations could perform prompt‑based expansion, duplicate removal, etc.
    """

    def __init__(self):
        pass

    def refine(self, retrieval_result: RetrievalResult) -> RetrievalResult:
        # No transformation – placeholder for future logic.
        logger.info("RefineService called – currently a passthrough.")
        return retrieval_result


class InsertService:
    """Persist refined chunks back to the vector store."""

    def __init__(self):
        self.repo = ChromaRepository.instance()

    def insert_chunks(self, chunks: List[Chunk]):
        self.repo.upsert_chunks(chunks)
        logger.info("Inserted %d chunks into ChromaDB", len(chunks))


class GenerateService:
    """Generation stage – calls the LLM provider.

    The existing project already ships a ``GroqService`` wrapper. We reuse it.
    """

    def __init__(self, groq_service):
        self.groq = groq_service

    def generate(self, query: str, context_chunks: List[Chunk]):
        # Assemble a simple prompt.
        context_text = "\n\n".join(c.text for c in context_chunks)
        prompt = f"Answer the following question using the provided context.\n\nContext:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"
        answer = self.groq.generate_text(prompt)
        logger.info("Generated answer for query '%s'", query)
        return answer


class RAGFacade:
    """Facade that runs the full six‑stage pipeline.

    ``process_query`` orchestrates the services and returns the final answer
    together with the used reference chunks.
    """

    def __init__(self, groq_service, alpha: float = 0.5, top_k: int = 10):
        self.rewrite = RewriteService()
        self.retrieve = RetrieveService(alpha=alpha, top_k=top_k)
        self.rerank = RerankService()
        self.refine = RefineService()
        self.insert = InsertService()
        self.generate = GenerateService(groq_service)
        self.groq_service = groq_service

    def prepare_rag_payload(self, query: str, chat_history=None, top_k: int = 5, alpha: float = 0.5, use_llm_rewrite: bool = True):
        """Prepare payload for RAG generation.

        Currently this method performs retrieval, reranking and refinement.
        It returns a tuple ``(rewritten_query, sources)`` where ``rewritten_query``
        is the (possibly rewritten) query string and ``sources`` is a list of
        ``Chunk`` objects to be used as context.
        """
        # Simplified: skip LLM rewrite for now
        rewritten_query = query
        # Retrieve chunks
        retrieved_chunks = self.retrieve.retrieve(query, top_k=top_k)
        # Rerank
        reranked = self.rerank.rerank(query, retrieved_chunks)
        # Refine (passthrough)
        refined = self.refine.refine(reranked)
        return rewritten_query, refined.chunks

    def process_query(self, query: str, rewritten_query: str = None, chunk_size: int = 1000, chunk_overlap: int = 200, document: Document = None):
        """Execute the RAG pipeline for a user query.

        ``rewritten_query`` can be supplied by ``prepare_rag_payload``; if omitted the
        original ``query`` is used.
        ``document`` is optional – if provided, the document will be chunked and
        inserted into the vector store before retrieval.
        """
        # Optional document ingestion (chunking + insert)
        if document is not None:
            chunks = self.rewrite.split_document(document, chunk_size, chunk_overlap)
            self.insert.insert_chunks(chunks)
        # Use rewritten query if available
        effective_query = rewritten_query if rewritten_query is not None else query
        # Retrieval
        retrieved_chunks = self.retrieve.retrieve(effective_query)
        # Rerank
        reranked = self.rerank.rerank(effective_query, retrieved_chunks)
        # Refine
        refined = self.refine.refine(reranked)
        # Generation
        answer = self.generate.generate(effective_query, refined.chunks)
        return answer, refined.chunks
