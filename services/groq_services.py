import os
import time
import json
import logging
from typing import Generator, List, Dict, Any, Optional
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger(__name__)


class GroqService:
    """
    Service wrapper for the Groq LLM API.
    Handles initialisation, streaming, retries, and utility tasks
    (summaries, suggested questions, follow-up questions, metric evaluation).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "llama-3.3-70b-versatile",
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model_name = model_name
        self._llm: Optional[ChatGroq] = None

        if self.api_key:
            self.initialize_llm()

    # ── LLM lifecycle ─────────────────────────────────────────────────────────

    def initialize_llm(self):
        """Creates a ChatGroq instance with sensible retry/timeout defaults."""
        try:
            self._llm = ChatGroq(
                groq_api_key=self.api_key,
                model_name=self.model_name,
                temperature=0.2,
                max_retries=3,
                timeout=30.0,
            )
        except Exception as exc:
            logger.error(f"Failed to initialise Groq LLM: {exc}")
            self._llm = None

    def set_model(self, model_name: str):
        """Switches the active model and re-initialises the client."""
        self.model_name = model_name
        if self.api_key:
            self.initialize_llm()

    def set_api_key(self, api_key: str):
        """Updates the API key and re-initialises the client."""
        self.api_key = api_key
        if self.api_key:
            self.initialize_llm()

    def get_llm(self) -> Optional[ChatGroq]:
        if not self._llm:
            self.initialize_llm()
        return self._llm

    def is_ready(self) -> bool:
        return bool(self.api_key and self._llm)

    # ── Retry wrapper ─────────────────────────────────────────────────────────

    def execute_with_retry(self, func, *args, **kwargs):
        """Retries on Groq rate-limit (429) errors with exponential back-off."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg:
                    if attempt == max_retries - 1:
                        raise
                    sleep_for = 2 ** (attempt + 1)
                    logger.warning(
                        f"Rate-limit hit; retrying in {sleep_for}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(sleep_for)
                else:
                    raise

    # ── Core generation methods ───────────────────────────────────────────────

    def generate_response(self, system_prompt: str, prompt: str) -> str:
        """Synchronous single-turn generation."""
        if not self.is_ready():
            return "Groq API key is not set or the LLM is not initialised."

        messages = [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
        try:
            return self.execute_with_retry(
                lambda: self._llm.invoke(messages).content
            )
        except Exception as exc:
            logger.error(f"generate_response error: {exc}")
            return f"Error contacting Groq API: {exc}"

    def generate_response_stream(
        self, system_prompt: str, prompt: str
    ) -> Generator[str, None, None]:
        """Streams response tokens from the Groq API."""
        if not self.is_ready():
            yield "Groq API key is not set or the LLM is not initialised."
            return

        messages = [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
        try:
            stream = self.execute_with_retry(lambda: self._llm.stream(messages))
            for chunk in stream:
                if chunk.content:
                    yield chunk.content
        except Exception as exc:
            logger.error(f"generate_response_stream error: {exc}")
            yield f"\n[Streaming error: {exc}]"

    # ── Utility methods ───────────────────────────────────────────────────────

    def summarize_text(self, text_sample: str) -> str:
        """Generates a single-line summary of the supplied text."""
        from config.settings import DOCUMENT_SUMMARY_PROMPT

        if not self.is_ready():
            return "No summary available (API key missing)."

        prompt = DOCUMENT_SUMMARY_PROMPT.format(text=text_sample[:4000])
        try:
            return self.generate_response(
                system_prompt="You are a precise summarising assistant.",
                prompt=prompt,
            ).strip().strip('"')
        except Exception as exc:
            logger.error(f"summarize_text error: {exc}")
            return "Failed to generate document summary."

    def generate_suggested_questions(self, text_sample: str) -> List[str]:
        """Returns up to 3 starting questions based on document content."""
        from config.settings import SUGGESTED_QUESTIONS_PROMPT

        if not self.is_ready():
            return []

        prompt = SUGGESTED_QUESTIONS_PROMPT.format(text=text_sample[:4000])
        try:
            response = self.generate_response(
                system_prompt="You are an academic researcher formulating study questions.",
                prompt=prompt,
            )
            return [
                q.strip().lstrip("-*123. ")
                for q in response.split("\n")
                if q.strip()
            ][:3]
        except Exception as exc:
            logger.error(f"generate_suggested_questions error: {exc}")
            return []

    def generate_follow_ups(self, last_response: str) -> List[str]:
        """Returns up to 3 logical follow-up questions for the last response."""
        from config.settings import FOLLOW_UP_QUESTIONS_PROMPT

        if not self.is_ready():
            return []

        prompt = FOLLOW_UP_QUESTIONS_PROMPT.format(response=last_response)
        try:
            response = self.generate_response(
                system_prompt="You are an assistant suggesting next questions in a conversation.",
                prompt=prompt,
            )
            return [
                q.strip().lstrip("-*123. ")
                for q in response.split("\n")
                if q.strip()
            ][:3]
        except Exception as exc:
            logger.error(f"generate_follow_ups error: {exc}")
            return []

    # ── LLM-as-a-Judge ────────────────────────────────────────────────────────

    def evaluate_metric(self, prompt: str) -> Dict[str, Any]:
        if not self.is_ready():
            return {"score": 0.0, "reason": "Evaluator LLM not ready (missing API key)"}

        eval_model = "llama-3.1-8b-instant"
        original_model = self.model_name

        # FIX: track whether we actually switched so finally doesn't re-init unnecessarily
        switched = self.model_name != eval_model
        if switched:
            self.set_model(eval_model)

        raw_response = None
        try:
            raw_response = self.generate_response(
                system_prompt="You are an objective AI quality-assurance judge. You output JSON strictly.",
                prompt=prompt,
            )
            clean = raw_response.strip()
            if "```json" in clean:
                clean = clean.split("```json")[1].split("```")[0].strip()
            elif "```" in clean:
                clean = clean.split("```")[1].split("```")[0].strip()

            data = json.loads(clean)
            data["score"] = float(data.get("score", 0.0))
            return data

        except json.JSONDecodeError as exc:
            logger.error(f"evaluate_metric JSON parse error: {exc}. Raw response: {raw_response!r}")
            return {"score": 0.0, "reason": f"JSON parse error: {exc}"}
        except Exception as exc:
            logger.error(f"evaluate_metric error: {exc}")
            return {"score": 0.0, "reason": f"Evaluation error: {exc}"}
        finally:
            # FIX: only restore if we actually switched — avoids pointless re-init
            if switched:
                self.set_model(original_model)