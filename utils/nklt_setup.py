"""
utils/nltk_setup.py

Call `ensure_nltk_data()` once at application startup (e.g. top of app.py).
It downloads the required NLTK corpora silently if they are missing, so the
app never crashes on a fresh install with "Resource 'stopwords' not found."
"""
import logging

logger = logging.getLogger(__name__)

_REQUIRED = [
    ("stopwords",  "corpora"),    # used by HybridRetriever._tokenize()
    ("punkt",      "tokenizers"), # used by NLTK sentence tokeniser
    ("punkt_tab",  "tokenizers"), # required by newer NLTK versions (>=3.9)
]


def ensure_nltk_data() -> None:
    """
    Downloads any missing NLTK resources.
    Safe to call multiple times — skips resources that are already present.
    """
    import nltk

    for resource, kind in _REQUIRED:
        try:
            nltk.data.find(f"{kind}/{resource}")
        except LookupError:
            logger.info(f"Downloading NLTK resource: {resource}")
            try:
                nltk.download(resource, quiet=True)
            except Exception as exc:
                logger.warning(
                    f"Could not download NLTK resource '{resource}': {exc}. "
                    "BM25 tokenisation may fall back to simple whitespace splitting."
                )