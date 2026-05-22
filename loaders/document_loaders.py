import hashlib
import logging
import os
import pickle
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class DocumentLoaders:
    """
    Utility class for loading, splitting, and hashing documents.
    Supports PDF (pypdf + pdfplumber), DOCX (docx2txt), and TXT.
    Docling has been removed — pypdf/pdfplumber is the primary PDF loader.
    """

    # ── File hash ─────────────────────────────────────────────────────────────

    @staticmethod
    def calculate_file_hash(file_bytes: bytes) -> str:
        """Returns a SHA-256 hex digest for the given file bytes."""
        return hashlib.sha256(file_bytes).hexdigest()

    # ── PDF loader ────────────────────────────────────────────────────────────

    @staticmethod
    def load_pdf(file_path: str) -> List[Document]:
        """
        Loads a PDF using pypdf with pdfplumber as a fallback for short pages.
        Each page becomes a separate Document with source + page metadata.
        """
        source = Path(file_path).name

        try:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            pages: List[Document] = []

            for i, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()

                # If pypdf gets very little text, try pdfplumber for that page
                if len(text) < 50:
                    try:
                        import pdfplumber
                        with pdfplumber.open(file_path) as pdf:
                            text = (pdf.pages[i].extract_text() or "").strip()
                    except Exception:
                        pass

                if text:
                    pages.append(
                        Document(
                            page_content=text,
                            metadata={"source": source, "page": i + 1},
                        )
                    )

            logger.info(f"pypdf loaded '{source}': {len(pages)} pages.")
            return pages

        except Exception as exc:
            logger.error(f"PDF load failed for '{source}': {exc}")
            return []

    # ── DOCX loader ───────────────────────────────────────────────────────────

    @staticmethod
    def load_docx(file_path: str) -> List[Document]:
        """Loads a DOCX file using docx2txt."""
        source = Path(file_path).name
        try:
            import docx2txt
            text = docx2txt.process(file_path) or ""
            if not text.strip():
                logger.warning(f"DOCX '{source}' produced no text.")
                return []
            return [
                Document(
                    page_content=text.strip(),
                    metadata={"source": source, "page": 1},
                )
            ]
        except Exception as exc:
            logger.error(f"DOCX load failed for '{source}': {exc}")
            return []

    # ── TXT loader ────────────────────────────────────────────────────────────

    @staticmethod
    def load_txt(file_path: str) -> List[Document]:
        """Loads a plain-text file."""
        source = Path(file_path).name
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read().strip()
        except Exception as exc:
            logger.error(f"TXT load error for '{source}': {exc}")
            return []

        if not text:
            return []

        return [
            Document(
                page_content=text,
                metadata={"source": source, "page": 1},
            )
        ]

    # ── Dispatcher ────────────────────────────────────────────────────────────

    @staticmethod
    def load_any_document(file_path: str, filename: str) -> List[Document]:
        """
        Dispatches to the correct loader based on file extension.
        Uses a file-hash cache to avoid re-parsing unchanged files.
        """
        from config.settings import CACHE_DIR

        # Compute hash for cache key
        file_hash = None
        try:
            with open(file_path, "rb") as f:
                file_bytes = f.read()
            file_hash = DocumentLoaders.calculate_file_hash(file_bytes)
        except Exception as exc:
            logger.error(f"Failed to read file for hashing: {exc}")

        if file_hash:
            cache_path = os.path.join(CACHE_DIR, f"{file_hash}_pages.pkl")
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, "rb") as f:
                        pages = pickle.load(f)
                    logger.info(f"Loaded '{filename}' from cache.")
                    return pages
                except Exception as exc:
                    logger.warning(f"Cache load failed for '{filename}': {exc}")

        ext = Path(filename).suffix.lower()

        if ext == ".pdf":
            pages = DocumentLoaders.load_pdf(file_path)
        elif ext == ".docx":
            pages = DocumentLoaders.load_docx(file_path)
        elif ext == ".txt":
            pages = DocumentLoaders.load_txt(file_path)
        else:
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported: .pdf, .docx, .txt"
            )

        # Save to cache
        if pages and file_hash:
            try:
                os.makedirs(CACHE_DIR, exist_ok=True)
                cache_path = os.path.join(CACHE_DIR, f"{file_hash}_pages.pkl")
                with open(cache_path, "wb") as f:
                    pickle.dump(pages, f)
                logger.info(f"Cached pages for '{filename}'.")
            except Exception as exc:
                logger.warning(f"Cache save failed for '{filename}': {exc}")

        return pages

    # ── Splitter ──────────────────────────────────────────────────────────────

    @staticmethod
    def split_documents(
        documents: List[Document],
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> List[Document]:
        """Splits documents into overlapping chunks."""
        if not documents:
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)

        for idx, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "doc")
            chunk.metadata["chunk_id"] = f"{source}_chunk_{idx}"

        logger.info(
            f"Split into {len(chunks)} chunks "
            f"(size={chunk_size}, overlap={chunk_overlap})"
        )
        return chunks