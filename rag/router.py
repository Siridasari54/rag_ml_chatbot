import time
import logging
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)

class AgentRouter:
    """
    Classifies user queries into different execution routes:
    - 'rag': Context-based document retrieval.
    - 'web_search': Searching the internet for current events/recent info.
    - 'calculator': Mathematical calculations.
    - 'document_summary': Summarization requests of the uploaded files.
    - 'general_llm': General query matching without RAG context.
    """

    def __init__(self, groq_service):
        self.groq_service = groq_service

    def route(self, query: str, has_documents: bool = True) -> Tuple[str, float]:
        """
        Routes the user query.
        Returns a tuple: (selected_route, execution_time_ms)
        """
        t0 = time.perf_counter()
        
        # If no documents are uploaded, fallback immediately for document-specific routes
        if not has_documents:
            # We still want to let the router choose general_llm, calculator or web_search,
            # but if it chooses rag or document_summary, we override it to general_llm or web_search.
            pass

        router_prompt = f"""You are an intelligent query router.
Classify the user's query into exactly one of the following categories:
- 'rag': The query is about concepts, details, or questions that can be answered from the uploaded documents.
- 'web_search': The query asks about real-time, current events, recent news, or information that requires searching the internet (e.g., "today's OpenAI news", "weather today", "recent stock prices").
- 'calculator': The query is a mathematical calculation or expression (e.g., "100 * 25", "square root of 144", "compute 15% of 1500").
- 'document_summary': The query explicitly requests a summary of the uploaded document(s) (e.g., "Summarize the uploaded document", "give me a summary of the PDF", "what is this document about?").
- 'general_llm': The query is a general question, greeting, or conversational prompt that does not require document context or real-time web search (e.g., "hello", "write a python function to reverse a string", "who are you?").

User Query: {query}

Output ONLY the category name: 'rag', 'web_search', 'calculator', 'document_summary', or 'general_llm'. Do not output any explanation or extra text.
"""
        
        selected_route = "general_llm"
        try:
            if self.groq_service.is_ready():
                response = self.groq_service.generate_response(
                    system_prompt="You are a precise, single-word query routing assistant.",
                    prompt=router_prompt
                )
                cleaned = response.strip().lower()
                # Clean any punctuation
                cleaned = cleaned.replace("'", "").replace('"', "").strip()
                if cleaned in {"rag", "web_search", "calculator", "document_summary", "general_llm"}:
                    selected_route = cleaned
                else:
                    # Fallback checking if word is inside response
                    for option in ["rag", "web_search", "calculator", "document_summary", "general_llm"]:
                        if option in cleaned:
                            selected_route = option
                            break
            else:
                # If LLM service is not ready, do rule-based routing
                selected_route = self._rule_based_route(query)
        except Exception as e:
            logger.error(f"Router LLM classification failed, using rule-based fallback: {e}")
            selected_route = self._rule_based_route(query)

        # Overrides if no documents are uploaded
        if not has_documents and selected_route in {"rag", "document_summary"}:
            # Fallback to general_llm or web_search
            if "news" in query.lower() or "today" in query.lower() or "current" in query.lower():
                selected_route = "web_search"
            else:
                selected_route = "general_llm"

        duration_ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Routed query '{query[:40]}' to '{selected_route}' in {duration_ms:.1f}ms")
        return selected_route, duration_ms

    def _rule_based_route(self, query: str) -> str:
        """Rule-based routing fallback if LLM is unavailable."""
        q_lower = query.lower().strip()
        # Calculator
        if all(c in "0123456789+-*/().%^ " for c in q_lower) and any(c in "+-*/%" for c in q_lower):
            return "calculator"
        # Summary
        if "summar" in q_lower or q_lower.startswith("what is this doc") or q_lower.startswith("about this doc"):
            return "document_summary"
        # Web Search
        web_keywords = ["news", "today", "weather", "stock price", "latest", "recent", "current"]
        if any(wk in q_lower for wk in web_keywords):
            return "web_search"
        # Default
        return "rag"
