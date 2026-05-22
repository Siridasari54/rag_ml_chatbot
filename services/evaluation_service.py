import logging
from typing import Dict, Any, List
from config.settings import (
    FAITHFULNESS_PROMPT,
    ANSWER_RELEVANCY_PROMPT,
    CONTEXT_PRECISION_PROMPT,
    CONTEXT_RECALL_PROMPT
)
from services.groq_services import GroqService

logger = logging.getLogger(__name__)

class EvaluationService:
    """
    Implements LLM-as-a-Judge RAG evaluation metrics:
    - Faithfulness: Grounding of answer in retrieved context.
    - Answer Relevancy: Query matching and focus of the response.
    - Context Precision: Placement of relevant chunks at the top of the context list.
    - Context Recall: Inclusion of ground truth elements inside the context.
    """
    def __init__(self, groq_service: GroqService):
        self.groq_service = groq_service

    def evaluate_faithfulness(self, context_text: str, answer: str) -> Dict[str, Any]:
        """Judges if the AI answer is strictly supported by the retrieved context."""
        prompt = FAITHFULNESS_PROMPT.format(context=context_text, answer=answer)
        try:
            return self.groq_service.evaluate_metric(prompt)
        except Exception as e:
            logger.error(f"Faithfulness evaluation error: {str(e)}")
            return {"score": 0.0, "reason": f"Evaluator error: {str(e)}"}

    def evaluate_answer_relevancy(self, query: str, answer: str) -> Dict[str, Any]:
        """Judges how directly the answer responds to the query."""
        prompt = ANSWER_RELEVANCY_PROMPT.format(query=query, answer=answer)
        try:
            return self.groq_service.evaluate_metric(prompt)
        except Exception as e:
            logger.error(f"Relevancy evaluation error: {str(e)}")
            return {"score": 0.0, "reason": f"Evaluator error: {str(e)}"}

    def evaluate_context_precision(self, query: str, context_chunks: List[str]) -> Dict[str, Any]:
        """Judges whether relevant context is ordered properly (highest priority first)."""
        formatted_chunks = "\n\n".join([f"Chunk {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])
        prompt = CONTEXT_PRECISION_PROMPT.format(query=query, context=formatted_chunks)
        try:
            return self.groq_service.evaluate_metric(prompt)
        except Exception as e:
            logger.error(f"Precision evaluation error: {str(e)}")
            return {"score": 0.0, "reason": f"Evaluator error: {str(e)}"}

    def evaluate_context_recall(self, ground_truth: str, context_text: str) -> Dict[str, Any]:
        """Judges if the retrieved contexts cover the facts contained in the ground truth answer."""
        prompt = CONTEXT_RECALL_PROMPT.format(ground_truth=ground_truth, context=context_text)
        try:
            return self.groq_service.evaluate_metric(prompt)
        except Exception as e:
            logger.error(f"Recall evaluation error: {str(e)}")
            return {"score": 0.0, "reason": f"Evaluator error: {str(e)}"}

    def run_full_evaluation(self, query: str, context_chunks: List[str], answer: str, 
                            ground_truth: str = None,
                            precalculated_faithfulness: Dict[str, Any] = None) -> Dict[str, Dict[str, Any]]:
        """
        Executes all evaluation metrics.
        Note: Context Recall can only be calculated if a ground truth answer is provided.
        """
        context_text = "\n\n".join(context_chunks)
        results = {}

        # 1. Faithfulness
        if precalculated_faithfulness is not None:
            results["faithfulness"] = precalculated_faithfulness
        else:
            results["faithfulness"] = self.evaluate_faithfulness(context_text, answer)

        # 2. Answer Relevancy
        results["answer_relevancy"] = self.evaluate_answer_relevancy(query, answer)

        # 3. Context Precision
        results["context_precision"] = self.evaluate_context_precision(query, context_chunks)

        # 4. Context Recall
        if ground_truth and ground_truth.strip():
            results["context_recall"] = self.evaluate_context_recall(ground_truth, context_text)
        else:
            results["context_recall"] = {
                "score": 0.0, 
                "reason": "Not computed (No Ground Truth provided)"
            }

        return results
