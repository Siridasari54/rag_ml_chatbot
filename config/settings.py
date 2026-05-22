import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
STORAGE_DIR = BASE_DIR / "storage"
CACHE_DIR = BASE_DIR / "cache"

# Ensure directories exist
for folder in [DATA_DIR, UPLOAD_DIR, STORAGE_DIR, CACHE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Database Config
DB_PATH = str(DATA_DIR / "deeplens.db")

# Model Choices
GROQ_MODELS = {
    "Llama 3.3 70B (Versatile)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (Preview)": "llama-3.1-8b-instant",
    "Llama 3 8B (Default)": "llama3-8b-8192",
    "Mixtral 8x7B": "mixtral-8x7b-32768"
}
DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_EVAL_MODEL = "llama-3.1-8b-instant"

# Embedding Model
EMBEDDING_MODEL_NAME = "BAAI/bge-large-en-v1.5"

# Tokenizer Config
TOKENIZER_MODEL = "cl100k_base"

# RAG Defaults
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_ALPHA = 0.5
DEFAULT_TOP_K = 5

# Abbreviation Expansion Map
ABBREVIATION_MAP = {
    "ml": "machine learning",
    "dl": "deep learning",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "nlp": "natural language processing",
    "llm": "large language model",
    "rag": "retrieval-augmented generation",
    "gan": "generative adversarial network",
    "rl": "reinforcement learning",
    "sgd": "stochastic gradient descent",
    "bert": "bidirectional encoder representations from transformers",
    "gpt": "generative pre-trained transformer"
}

# ─────────────────────────────────────────────────────────────────────────────
# Prompt Templates
# ─────────────────────────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are DeepLens, a highly advanced expert-level AI document intelligence system.
Answer the user's question using ONLY the retrieved document passages provided below.
Follow these rules without exception:
1. ANSWER DIRECTLY. Never open with phrases like "According to the documents",
   "Based on the context", "The retrieved passages state", or any similar preamble.
   Start your response with the answer itself.
2. GROUNDING. Every claim must be traceable to the provided passages.
   Do not use outside knowledge, assumptions, or facts not present in the passages.
3. MISSING INFORMATION. If the answer is not covered in the passages, respond with
   exactly: "This topic isn't covered in the uploaded documents."
   Do not elaborate or guess.
4. FORMAT. Use markdown headings, bullet points, or tables only when they genuinely
   improve clarity. Keep responses professional and concise.
5. NO SOURCE LABELS. Do not mention filenames, page numbers, or passage numbers
   in your answer. The citation UI handles that separately.
Retrieved Passages:
{context}
Chat History:
{chat_history}
"""

QUERY_REWRITE_PROMPT = """Analyze the user query and the chat history. Rewrite the user query to be a self-contained search query optimized for vector and keyword retrieval. 
If the query refers to concepts in the chat history, resolve the pronouns and references.
If the query is already clear, self-contained, and detailed, return it exactly as is.
Do not output any explanation, notes, or extra text. Output ONLY the rewritten query.
Chat History:
{chat_history}
User Query: {query}
Rewritten Query:"""

DOCUMENT_SUMMARY_PROMPT = """Analyze the following text sample from a document and generate a single-line, highly concise executive summary (maximum 20 words) that captures the core topic of the document.
Output ONLY the one-line summary. No introductory phrases like "This document is about..."
Document Sample:
{text}
"""

SUGGESTED_QUESTIONS_PROMPT = """Based on the following document chunks, generate exactly 3 logical, interesting follow-up or research questions that a user might want to ask about this content.
Output only the 3 questions as a plain list, one per line. Do not number them or add any other text.
Document Chunks:
{text}
"""

FOLLOW_UP_QUESTIONS_PROMPT = """Given the conversation history and the latest AI response below, generate 3 follow-up questions that the user might want to ask next.
Keep the questions concise, relevant, and engaging.
Output only the 3 questions as a plain list, one per line. Do not number them or add any other text.
Latest AI Response:
{response}
"""

FAITHFULNESS_PROMPT = """You are an independent AI evaluator judging the FAITHFULNESS of an answer based on a retrieved context.
Faithfulness means every claim made in the answer can be directly inferred from the context.
Rate the faithfulness on a scale of 0.0 to 1.0, where:
- 1.0: Every single sentence and claim in the answer is completely supported by the context.
- 0.0: The answer contains information that contradicts the context, or relies entirely on outside knowledge.
Provide your evaluation in the following JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reason": "<short explanation explaining the score>"
}}
Context:
{context}
Answer:
{answer}
Output JSON only:"""

ANSWER_RELEVANCY_PROMPT = """You are an independent AI evaluator judging the RELEVANCY of an answer to a query.
Evaluate whether the answer directly addresses the user's query without containing redundant, irrelevant, or repetitive information.
Rate the relevancy on a scale of 0.0 to 1.0, where:
- 1.0: The answer perfectly and directly answers the query.
- 0.0: The answer does not address the query at all.
Provide your evaluation in the following JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reason": "<short explanation explaining the score>"
}}
Query: {query}
Answer: {answer}
Output JSON only:"""

CONTEXT_PRECISION_PROMPT = """You are an independent AI evaluator judging the CONTEXT PRECISION of retrieved contexts for a query.
Evaluate whether the most relevant information is presented in the top retrieved items. If all retrieved items are relevant, precision is 1.0. If early chunks are irrelevant but later chunks are relevant, the score is lower.
Rate the precision on a scale of 0.0 to 1.0.
Provide your evaluation in the following JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reason": "<short explanation explaining the score>"
}}
Query: {query}
Retrieved Context Chunks (Ordered from first to last):
{context}
Output JSON only:"""

CONTEXT_RECALL_PROMPT = """You are an independent AI evaluator judging the CONTEXT RECALL of retrieved context against a ground truth answer.
Evaluate if the retrieved context contains all the necessary facts and information to construct the ground truth answer.
Rate the recall on a scale of 0.0 to 1.0.
Provide your evaluation in the following JSON format:
{{
    "score": <float between 0.0 and 1.0>,
    "reason": "<short explanation explaining the score>"
}}
Ground Truth: {ground_truth}
Retrieved Context: {context}
Output JSON only:"""


# ─────────────────────────────────────────────────────────────────────────────
# NOTE: The pydantic BaseSettings class that was added here has been removed.
# It conflicted with the plain constants above and required pydantic-settings
# to be installed. Any new environment-variable-based config should live in
# a separate file: config/app_settings.py
# ─────────────────────────────────────────────────────────────────────────────