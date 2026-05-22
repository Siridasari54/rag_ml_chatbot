import logging
from config.settings import TOKENIZER_MODEL

logger = logging.getLogger(__name__)

# Supported tiktoken encodings; cl100k_base is used by GPT-4/GPT-3.5
_VALID_ENCODINGS = {"cl100k_base", "p50k_base", "p50k_edit", "r50k_base", "gpt2"}
_DEFAULT_ENCODING = "cl100k_base"

try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False
    logger.warning(
        "tiktoken not installed. Token counts will be estimated via word count. "
        "Install it with: pip install tiktoken"
    )


def _safe_encoding_name() -> str:
    """
    Returns TOKENIZER_MODEL if it is a valid tiktoken encoding name,
    otherwise falls back to cl100k_base.

    FIX: The original code passed TOKENIZER_MODEL directly to
    tiktoken.get_encoding() without validation.  If settings.py contains a
    model name such as 'gpt-4' instead of an encoding name like
    'cl100k_base', tiktoken raises an unhelpful ValueError at runtime.
    """
    name = TOKENIZER_MODEL if isinstance(TOKENIZER_MODEL, str) else _DEFAULT_ENCODING
    if name not in _VALID_ENCODINGS:
        logger.warning(
            f"TOKENIZER_MODEL='{name}' is not a recognised tiktoken encoding. "
            f"Falling back to '{_DEFAULT_ENCODING}'."
        )
        return _DEFAULT_ENCODING
    return name


def count_tokens(text: str) -> int:
    """
    Returns the token count for *text*.

    Uses tiktoken with cl100k_base (or the configured encoding) when available;
    falls back to a word-count heuristic (1 word ≈ 1.3 tokens) otherwise.
    """
    if not text:
        return 0

    if HAS_TIKTOKEN:
        try:
            enc = tiktoken.get_encoding(_safe_encoding_name())
            return len(enc.encode(text))
        except Exception as exc:
            logger.error(f"tiktoken encoding failed: {exc}. Falling back to estimate.")

    # Heuristic fallback: ~1.3 tokens per whitespace-delimited word
    return int(len(text.split()) * 1.3)


def count_messages_tokens(messages: list) -> int:
    """
    Estimates tokens for a list of message dicts (role/content pairs).
    Adds 4 tokens of overhead per message to approximate chat-format framing.
    """
    return sum(count_tokens(msg.get("content", "")) + 4 for msg in messages)