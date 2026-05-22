import re
import logging
from typing import Generator, List, Dict, Any, Tuple
from config.settings import RAG_SYSTEM_PROMPT, QUERY_REWRITE_PROMPT, ABBREVIATION_MAP
from services.groq_services import GroqService
from rag.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)


class RAGChain:
    """
    Conversational RAG Chain managing:
    - Pre-retrieval query rewriting & abbreviation expansion.
    - Context retrieval using the hybrid retriever.
    - Token tracking and strict anti-hallucination prompting.
    - Coreference resolution via LLM query rewriting.

    FIX — Citation bleed-through (Part B of two-part fix):
    ─────────────────────────────────────────────────────────────────────────
    Previously, context chunks were injected into the LLM prompt as:

        <document source="machine learning.pdf" page="12">…content…</document>

    The LLM read the source/page attributes and echoed them, producing
    unwanted phrases like:
        "According to the retrieved context from [Source: machine learning.pdf,
         Page: 12]…"

    FIX: Context is now formatted as anonymous numbered labels:

        [DOC_1]
        …content…

        [DOC_2]
        …content…

    The real filename + page mapping is preserved in `retrieved_sources`
    (returned to the caller and stored in the DB) so the UI citations panel
    still shows exact provenance — but the LLM never sees those details and
    therefore cannot leak them into its answer.

    Part A of the fix (system prompt wording) lives in config/settings.py.
    ─────────────────────────────────────────────────────────────────────────
    """

    def __init__(self, groq_service: GroqService, retriever: HybridRetriever):
        self.groq_service = groq_service
        self.retriever = retriever

    # ── Abbreviation expansion ────────────────────────────────────────────────

    def expand_abbreviations(self, query: str) -> str:
        """Expands typical ML abbreviations in the query text."""
        words = query.split()
        expanded = []
        for word in words:
            cleaned = re.sub(r"^\W+|\W+$", "", word).lower()
            if cleaned in ABBREVIATION_MAP:
                word = word.lower().replace(cleaned, ABBREVIATION_MAP[cleaned])
            expanded.append(word)
        return " ".join(expanded)

    # ── LLM-based query rewriting ─────────────────────────────────────────────

    def rewrite_query_with_llm(
        self, query: str, chat_history: List[Dict[str, Any]]
    ) -> str:
        """
        Uses LLM to resolve vague references (e.g. "How is *it* trained?")
        into self-contained search queries.
        """
        if not chat_history or not self.groq_service.is_ready():
            return query

        # Optimization: Only rewrite if query is very short or contains referential pronouns
        pronouns = {"it", "this", "that", "these", "those", "he", "she", "they"}
        words = set(query.lower().split())
        if not (words.intersection(pronouns) or len(words) < 4):
            return query

        history_snippet = ""
        for msg in chat_history[-4:]:  # last 2 turns only
            label = "User" if msg["role"] == "user" else "Assistant"
            history_snippet += f"{label}: {msg['content']}\n"

        prompt = QUERY_REWRITE_PROMPT.format(
            chat_history=history_snippet, query=query
        )
        try:
            rewritten = self.groq_service.generate_response(
                system_prompt="You are a query rewriting assistant.", prompt=prompt
            )
            if rewritten and rewritten.strip():
                return rewritten.strip()
        except Exception as exc:
            logger.error(f"Query rewriting error: {exc}")

        return query

    # ── History formatting ────────────────────────────────────────────────────

    def format_chat_history(self, chat_history: List[Dict[str, Any]]) -> str:
        """Formats the last 3 turns of chat history for LLM context."""
        formatted = []
        for msg in chat_history[-6:]:
            role = "User" if msg["role"] == "user" else "AI"
            formatted.append(f"{role}: {msg['content']}")
        return "\n".join(formatted)

    # ── Main RAG payload preparation ──────────────────────────────────────────

    def prepare_rag_payload(
        self,
        query: str,
        chat_history: List[Dict[str, Any]],
        top_k: int = 5,
        alpha: float = 0.5,
        use_llm_rewrite: bool = False,
    ) -> Tuple[str, List[Dict[str, Any]], str, str]:
        """
        Prepares retriever queries, fetches contexts, and formats prompts.

        Context format sent to LLM:
            [DOC_1]
            <chunk text>

            [DOC_2]
            <chunk text>
            …

        Filename + page details are stored ONLY in `retrieved_sources` for the
        UI citations panel — they are deliberately excluded from the LLM prompt
        to prevent citation bleed-through into the generated answer.

        Returns:
            rewritten_query, retrieved_sources, system_prompt, human_prompt
        """
        expanded_query = self.expand_abbreviations(query)

        rewritten_query = expanded_query
        if use_llm_rewrite:
            rewritten_query = self.rewrite_query_with_llm(expanded_query, chat_history)

        retrieved_results = self.retriever.retrieve(
            rewritten_query, top_k=top_k, alpha=alpha
        )

        # Build retrieved_sources (for UI / DB) and context_chunks (for LLM)
        # separately so the LLM never sees filenames or page numbers.
        context_chunks: List[str] = []
        retrieved_sources: List[Dict[str, Any]] = []

        for idx, (doc, score) in enumerate(retrieved_results, start=1):
            source_info = {
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", 1),
                "content": doc.page_content,
                "score": round(score, 4),
                "chunk_id": doc.metadata.get("chunk_id", ""),
            }
            retrieved_sources.append(source_info)

            # ── FIX: anonymous label only — no filename or page exposed ───────
            context_chunks.append(f"[DOC_{idx}]\n{doc.page_content}")

        context_text = "\n\n".join(context_chunks)
        history_text = self.format_chat_history(chat_history)

        system_prompt = RAG_SYSTEM_PROMPT.format(
            context=context_text, chat_history=history_text
        )
        human_prompt = f"User Question: {query}"

        return rewritten_query, retrieved_sources, system_prompt, human_prompt

    # ── Faithfulness gate ─────────────────────────────────────────────────────

    def run_faithfulness_gate(self, sources: List[Dict[str, Any]], response_text: str) -> Dict[str, Any]:
        if not response_text or not sources:
            return {"score": 1.0, "reason": "No response or sources to evaluate.", "warning": ""}

        context_text = "\n\n".join(src["content"] for src in sources)

        eval_service = None
        db = None
        try:
            import streamlit as st
            eval_service = st.session_state.get("eval_service")
            db = st.session_state.get("db")
        except Exception:
            pass

        if eval_service is None:
            from services.evaluation_service import EvaluationService
            eval_service = EvaluationService(self.groq_service)

        try:
            # FIX: was calling run_full_evaluation() which fired 4 LLM calls.
            # Only faithfulness is needed here — call it directly.
            result = eval_service.evaluate_faithfulness(context_text, response_text)
            faithfulness_score = result["score"]
            faithfulness_reason = result["reason"]
        except Exception as exc:
            logger.error(f"Faithfulness evaluation error: {exc}")
            return {"score": 1.0, "reason": f"Evaluation failed: {exc}", "warning": ""}

        if faithfulness_score < 0.6 and db is not None:
            for src in sources:
                chunk_id = src.get("chunk_id")
                if chunk_id:
                    try:
                        db.update_chunk_quality(chunk_id, faithfulness_score)
                    except Exception as exc:
                        logger.error(f"Failed to update chunk quality: {exc}")

        warning = ""
        if faithfulness_score < 0.5:
            warning = (
                f"⚠️ **Warning**: The evaluation judge detected that this response may "
                f"contain hallucinations or claims unsupported by the source documents "
                f"(Faithfulness Score: {faithfulness_score:.2f}). "
                "Please verify the details with the original documents."
            )

        return {"score": faithfulness_score, "reason": faithfulness_reason, "warning": warning}