import os
import streamlit as st
from config.settings import CACHE_DIR, DB_PATH
from ui.components import UIComponents

def render_interviewer_tab():
    """Renders the Interviewer Audit & Mock Preparation tab."""
    st.markdown("### 🎤 Senior Architect Audit & Interview Prep")
    st.write(
        "This tab serves as your technical audit report and mock interview preparation utility, "
        "addressing RAG architecture bottlenecks and core system design concepts."
    )

    # ── Tab Sections ──────────────────────────────────────────────────────────
    sub_tab_audit, sub_tab_interview, sub_tab_diagnostics = st.tabs(
        ["🔍 Architectural Code Audit", "🧠 RAG Interview Coach", "📟 System Diagnostics"]
    )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 1: ARCHITECTURAL AUDIT
    # ──────────────────────────────────────────────────────────────────────────
    with sub_tab_audit:
        st.markdown("#### 🛠️ Code Review & Optimization Report")
        st.caption("A summary of system issues identified by the interviewer and corrected in this release:")

        audit_issues = [
            {
                "title": "🔴 Redundant Document Parsing Bottleneck",
                "severity": "CRITICAL / PERF",
                "finding": "Every index rebuild (including adding a new file) sequentially re-parsed ALL existing documents using Docling/PyPDF. This resulted in O(N) scaling of CPU-intensive file conversions, causing page load lag of minutes as corpus size grew.",
                "fix": "Implemented **Page-Level Serialization Caching**. Raw parsed pages are stored under `cache/{file_hash}_pages.pkl`. Subsequent rebuilds bypass Docling/PyPDF extraction completely, reducing document reload times from minutes to milliseconds.",
                "status": "Resolved (Verified)"
            },
            {
                "title": "🟡 File Upload Stream Corruption",
                "severity": "HIGH / BUG",
                "finding": "Calling `file.read()` directly on Streamlit's `UploadedFile` advanced the internal stream pointer without resetting. On subsequent page interactions, the pointer was at EOF, causing the system to read 0 bytes, calculate empty hashes, and overwrite disk storage with empty files.",
                "fix": "Replaced file stream reads with robust `.getvalue()` calls and implemented **Dynamic Key Rotation** (`uploader_{key}`) which resets the uploader widget upon successful processing, preventing double-parsing entirely.",
                "status": "Resolved (Verified)"
            },
            {
                "title": "🟢 Synchronous Model Loading Latency",
                "severity": "MEDIUM / PERF",
                "finding": "Loading the Sentence-Transformers embedding model and Cross-Encoder model occurred synchronously on the first user query, adding a 10-20 second initialization delay to the user's chat experience.",
                "fix": "Implemented **Asynchronous Model Pre-warming**. Models are loaded in a daemon background thread immediately upon server startup, making the first query response instantaneous.",
                "status": "Resolved (Verified)"
            }
        ]

        for issue in audit_issues:
            with st.container():
                st.markdown(f"##### {issue['title']}")
                c1, c2 = st.columns([1, 4])
                with c1:
                    st.markdown(f"**Severity:** `{issue['severity']}`")
                    st.markdown(f"**Status:** :green[{issue['status']}]")
                with c2:
                    st.markdown(f"**Finding:** {issue['finding']}")
                    st.markdown(f"**Optimization:** {issue['fix']}")
                st.markdown("---")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 2: INTERVIEW COACH
    # ──────────────────────────────────────────────────────────────────────────
    with sub_tab_interview:
        st.markdown("#### 🧠 RAG Systems Engineering Interview Practice")
        st.write(
            "Test your system design and engineering knowledge on Retrieval-Augmented Generation "
            "with these standard interview questions. Click to reveal reference answers."
        )

        questions = [
            {
                "id": "q1",
                "question": "1. What is the difference between Dense and Sparse retrieval in a Hybrid search, and how does alpha weight them?",
                "answer": (
                    "**Dense Retrieval (e.g. FAISS / Vector search)** captures conceptual and semantic relationships "
                    "by embedding passages into a high-dimensional vector space. It excels at answering conceptual questions "
                    "(e.g., 'explain how learning works').\n\n"
                    "**Sparse Retrieval (e.g. BM25 / Keyword search)** matches exact text tokens, term frequencies, and "
                    "document frequencies. It excels at matching unique IDs, numbers, codes, or specific names (e.g., 'version 2.94').\n\n"
                    "**Alpha (α)** weights the scores between dense and sparse in Reciprocal Rank Fusion (RRF):\n"
                    "- `α = 1.0` is pure dense search (vector similarity).\n"
                    "- `α = 0.0` is pure sparse search (keyword frequency).\n"
                    "- `α = 0.5` represents an even hybrid blend."
                )
            },
            {
                "id": "q2",
                "question": "2. Explain the mechanism of Reciprocal Rank Fusion (RRF) and why it is preferred over raw score addition.",
                "answer": (
                    "**RRF** is a technique that combines the ranked results from multiple search systems (like dense and sparse retrievers) "
                    "without needing to normalize their raw score scales. Raw scores from BM25 and cosine similarity are mathematically "
                    "incompatible (log-frequency weights vs angular distances).\n\n"
                    "RRF calculates a score based purely on the rank of a document in each search result:\n"
                    "$$\\text{RRF\\_Score}(d) = \\sum_{m \\in M} \\frac{1}{k + \\text{Rank}_m(d)}$$\n"
                    "where $M$ is the set of retrievers, $\\text{Rank}_m(d)$ is the rank index (1-based) of document $d$ in retriever $m$, and $k$ is a constant (typically 60) that prevents top-ranked items from overpowering the scores.\n\n"
                    "This ensures that documents ranking consistently well across both search strategies are surfaced at the top, regardless of scale differences."
                )
            },
            {
                "id": "q3",
                "question": "3. How does a Cross-Encoder Re-ranker work, and how does it differ from a Bi-Encoder?",
                "answer": (
                    "**Bi-Encoders (e.g. embedding models)** embed the query and the documents separately, producing independent vectors. "
                    "Retrieval is done via fast vector inner products (cosine/L2). While extremely fast, Bi-Encoders lose query-document "
                    "interaction details during embedding.\n\n"
                    "**Cross-Encoders** feed both the query and document *together* into the transformer model at the same time (e.g. `[CLS] Query [SEP] Document [SEP]`). "
                    "This allows full self-attention to calculate direct attention between query tokens and document tokens, resulting in highly "
                    "accurate similarity scores. However, Cross-Encoders are too computationally expensive to run on thousands of documents, "
                    "which is why they are used as a secondary 're-ranker' on a small candidate pool (e.g., top 15-20 chunks) retrieved by the Bi-Encoder."
                )
            },
            {
                "id": "q4",
                "question": "4. What is LLM-as-a-Judge, and what are key RAGAS metrics like Faithfulness and Answer Relevancy?",
                "answer": (
                    "**LLM-as-a-Judge** is the practice of using a powerful LLM (like Llama 3 70B) to evaluate output quality "
                    "by asking it structured evaluation questions and requesting JSON outputs containing scores and explanations.\n\n"
                    "Key RAGAS metrics include:\n"
                    "- **Faithfulness (Groundedness)**: Checks if every claim in the generated answer is directly supported by the retrieved context. "
                    "It prevents hallucinations by dividing the number of supported claims by the total claims in the answer.\n"
                    "- **Answer Relevancy**: Evaluates how well the generated answer directly addresses the query. It is calculated by generating "
                    "multiple potential questions from the generated answer and computing their average semantic similarity to the original query.\n"
                    "- **Context Recall**: Checks if the retrieved context contains all facts needed to construct the ground-truth answer."
                )
            }
        ]

        for q in questions:
            with st.expander(q["question"]):
                st.markdown(q["answer"])

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 3: SYSTEM DIAGNOSTICS
    # ──────────────────────────────────────────────────────────────────────────
    with sub_tab_diagnostics:
        st.markdown("#### 📟 System Diagnostics Console")
        
        # Calculate cache statistics
        try:
            cache_files = [f for f in os.listdir(CACHE_DIR) if f.endswith("_pages.pkl")]
            num_cached = len(cache_files)
            cache_size = sum(os.path.getsize(os.path.join(CACHE_DIR, f)) for f in cache_files) / (1024 * 1024)
        except Exception:
            num_cached = 0
            cache_size = 0.0

        # Calculate DB stats
        db = st.session_state.get("db")
        doc_count = 0
        session_count = 0
        if db:
            try:
                doc_count = len(db.get_all_documents())
                session_count = len(db.get_all_sessions())
            except Exception:
                pass

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                f'<div class="stat-card"><div class="stat-val">{num_cached}</div><div class="stat-lbl">Cached Documents</div></div>',
                unsafe_allow_html=True
            )
        with col2:
            st.markdown(
                f'<div class="stat-card"><div class="stat-val">{cache_size:.2f} MB</div><div class="stat-lbl">Cache File Size</div></div>',
                unsafe_allow_html=True
            )
        with col3:
            st.markdown(
                f'<div class="stat-card"><div class="stat-val">{doc_count}</div><div class="stat-lbl">Indexed Documents</div></div>',
                unsafe_allow_html=True
            )
        with col4:
            st.markdown(
                f'<div class="stat-card"><div class="stat-val">{session_count}</div><div class="stat-lbl">Active Chat Sessions</div></div>',
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### ⚙️ Memory & Model Pre-warming Status")
        
        from utils.model_manager import ModelManager
        embeddings_loaded = ModelManager._embeddings_instance is not None
        cross_encoder_loaded = ModelManager._cross_encoder_instance is not None

        c1, c2 = st.columns(2)
        with c1:
            st.write("**Embedding Model (BAAI/bge-large-en-v1.5):**")
            if embeddings_loaded:
                st.success("🟢 Loaded & Active in Memory")
            else:
                st.info("⏳ Loading / Standby (Async pre-warm running)")
        with c2:
            st.write("**Cross-Encoder Re-ranker (ms-marco-MiniLM-L-6-v2):**")
            if cross_encoder_loaded:
                st.success("🟢 Loaded & Active in Memory")
            else:
                st.info("⏳ Loading / Standby (Async pre-warm running)")
