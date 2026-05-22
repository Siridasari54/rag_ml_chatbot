import os
import uuid
import time
import shutil
import logging
import threading
from dotenv import load_dotenv
import streamlit as st
import nltk

if "retriever" not in st.session_state:
    st.session_state.retriever = None

for _r in ["stopwords", "punkt", "punkt_tab"]:
    try:
        nltk.download(_r, quiet=True)
    except Exception:
        pass

from config.settings import (
    DB_PATH, GROQ_MODELS, DEFAULT_MODEL,
    DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP,
    DEFAULT_ALPHA, DEFAULT_TOP_K, UPLOAD_DIR, CACHE_DIR,
)
from loaders.document_loaders import DocumentLoaders
from services.groq_services import GroqService
from services.database_service import DatabaseService
from services.cache_service import CacheService
from services.evaluation_service import EvaluationService
from rag.hybrid_retriever import HybridRetriever
from rag.rag_chain import RAGChain
from ui.style import inject_cyberpunk_styles
from ui.chat_tab import render_chat_tab
from ui.eval_tab import render_eval_tab
from ui.analytics_tab import render_analytics_tab
from ui.interviewer_tab import render_interviewer_tab

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Asynchronous Model Pre-warming ────────────────────────────────────────────
def _prewarm_models():
    try:
        from utils.model_manager import ModelManager
        logger.info("Background thread warming up embeddings model...")
        ModelManager.get_embeddings()
        logger.info("Background thread warming up cross-encoder model...")
        ModelManager.get_cross_encoder()
        logger.info("Pre-warming models completed successfully.")
    except Exception as e:
        logger.error(f"Pre-warming models failed: {e}")

threading.Thread(target=_prewarm_models, daemon=True).start()

st.set_page_config(
    page_title="DeepLens - AI Document Intelligence",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded"
)
inject_cyberpunk_styles()

# ── Background summarisation ──────────────────────────────────────────────────
def _bg_summarise(groq_service, db, doc_id: str, filename: str, pages):
    try:
        sample = "\n".join(p.page_content for p in pages[:3])
        summary = groq_service.summarize_text(sample)
        db.update_document_summary(doc_id, summary)
        starter = "\n".join(p.page_content for p in pages[:5])
        questions = groq_service.generate_suggested_questions(starter)
        if questions:
            db.update_document_questions(doc_id, questions)
        logger.info(f"Background summarise done for '{filename}'")
    except Exception as exc:
        logger.error(f"Background summarise failed for '{filename}': {exc}")

# ── Index rebuild ─────────────────────────────────────────────────────────────
def rebuild_index(chunk_size: int, chunk_overlap: int) -> int:
    docs = st.session_state.db.get_all_documents()
    if not docs:
        return 0
    upload_dir = str(UPLOAD_DIR)
    try:
        disk_map = {
            f.lower(): os.path.join(upload_dir, f)
            for f in os.listdir(upload_dir)
            if os.path.isfile(os.path.join(upload_dir, f))
        }
    except FileNotFoundError:
        disk_map = {}
    all_chunks = []
    for doc in docs:
        path = os.path.join(upload_dir, doc["filename"])
        if not os.path.exists(path):
            path = disk_map.get(doc["filename"].lower(), "")
        if not path or not os.path.exists(path):
            logger.warning(f"rebuild_index: '{doc['filename']}' not found on disk")
            continue
        try:
            pages = DocumentLoaders.load_any_document(path, doc["filename"])
            chunks = DocumentLoaders.split_documents(pages, chunk_size, chunk_overlap)
            all_chunks.extend(chunks)
        except Exception as exc:
            logger.error(f"rebuild_index error '{doc['filename']}': {exc}")
    if not all_chunks:
        return 0
    curr_id = st.session_state.current_session_id
    r = st.session_state.retrievers[curr_id]
    r.build_indices(all_chunks)
    r.save(f"retriever_data_{curr_id}")
    st.session_state.retrievers[curr_id] = r
    st.session_state.retriever = r
    if "rag_chain" in st.session_state:
        st.session_state.rag_chain.retriever = r
    return len(all_chunks)

# ── Core services ─────────────────────────────────────────────────────────────
if "db" not in st.session_state:
    st.session_state.db = DatabaseService(DB_PATH)
if "cache" not in st.session_state:
    st.session_state.cache = CacheService(max_entries=100)

# ── Session management ────────────────────────────────────────────────────────
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "current_session_id" not in st.session_state:
    sessions = st.session_state.db.get_all_sessions()
    if sessions:
        st.session_state.current_session_id = sessions[0]["session_id"]
    else:
        new_id = str(uuid.uuid4())
        st.session_state.db.create_session(new_id, "🔭 Default Intel Session")
        st.session_state.current_session_id = new_id

# ── Retriever ─────────────────────────────────────────────────────────────────
if "retrievers" not in st.session_state:
    st.session_state.retrievers = {}

current_session_id = st.session_state.current_session_id

if current_session_id not in st.session_state.retrievers:
    r = HybridRetriever()
    prefix = f"retriever_data_{current_session_id}"
    state_path = os.path.join("storage", f"{prefix}_state.pkl")
    loaded = False
    if os.path.exists(state_path):
        loaded = r.load(prefix)
    st.session_state.retrievers[current_session_id] = r
    if not loaded or not r.chunks:
        docs_in_db = st.session_state.db.get_all_documents() if "db" in st.session_state else []
        if docs_in_db:
            logger.info(f"Retriever empty for session '{current_session_id}' but DB has documents — triggering auto-rebuild.")
            _chunk_size    = st.session_state.get("chunk_size",    DEFAULT_CHUNK_SIZE)
            _chunk_overlap = st.session_state.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
            rebuild_index(_chunk_size, _chunk_overlap)

st.session_state.retriever = st.session_state.retrievers.get(current_session_id)

# ── LLM / RAG services ────────────────────────────────────────────────────────
if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = os.getenv("GROQ_API_KEY", "")
if "active_model" not in st.session_state:
    st.session_state.active_model = DEFAULT_MODEL
if "groq_service" not in st.session_state:
    st.session_state.groq_service = GroqService(
        api_key=st.session_state.groq_api_key,
        model_name=st.session_state.active_model,
    )
if "eval_service" not in st.session_state:
    st.session_state.eval_service = EvaluationService(st.session_state.groq_service)
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = RAGChain(
        st.session_state.groq_service, st.session_state.retriever
    )
else:
    st.session_state.rag_chain.retriever = st.session_state.retriever
if "input_query" not in st.session_state:
    st.session_state.input_query = ""
if "loaded_doc_hashes" not in st.session_state:
    docs = st.session_state.db.get_all_documents()
    st.session_state.loaded_doc_hashes = ",".join(
        sorted(d["file_hash"] for d in docs)
    )

if st.session_state.retriever and hasattr(st.session_state.retriever, "chunks") and st.session_state.retriever.chunks:
    live = len(st.session_state.retriever.chunks)
else:
    live = 0

# ══════════════════════════════════════════════════════════════════════════════
# UI RENDERING — THIS SECTION WAS MISSING (caused the blank screen)
# ══════════════════════════════════════════════════════════════════════════════

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="gradient-title" style="font-size:1.8rem;">🔭 DeepLens</div>', unsafe_allow_html=True)
    st.markdown('<div class="gradient-subtitle">AI Document Intelligence</div>', unsafe_allow_html=True)

    # ── Model selector ────────────────────────────────────────────────────────
    selected_model_label = st.selectbox(
        "LLM Model",
        list(GROQ_MODELS.keys()),
        index=list(GROQ_MODELS.values()).index(st.session_state.active_model)
        if st.session_state.active_model in GROQ_MODELS.values() else 0,
    )
    selected_model = GROQ_MODELS[selected_model_label]
    if selected_model != st.session_state.active_model:
        st.session_state.active_model = selected_model
        st.session_state.groq_service.set_model(selected_model)
        st.success(f"Model switched to {selected_model_label}.")

    st.markdown("---")

    # ── RAG parameters ────────────────────────────────────────────────────────
    st.markdown("### 🔧 RAG Parameters")
    st.session_state.top_k = st.slider("Top-K Chunks", 1, 15, st.session_state.get("top_k", DEFAULT_TOP_K))
    st.session_state.alpha = st.slider("Hybrid Alpha (Dense ↔ Sparse)", 0.0, 1.0, st.session_state.get("alpha", DEFAULT_ALPHA), 0.05)
    st.session_state.use_llm_rewrite = st.toggle("LLM Query Rewriting", value=st.session_state.get("use_llm_rewrite", True))

    with st.expander("⚙️ Chunking Settings"):
        st.session_state.chunk_size    = st.slider("Chunk Size",    100, 2000, st.session_state.get("chunk_size",    DEFAULT_CHUNK_SIZE))
        st.session_state.chunk_overlap = st.slider("Chunk Overlap",  0,  500, st.session_state.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP))

    st.markdown("---")

    # ── Document upload ───────────────────────────────────────────────────────
    st.markdown("### 📂 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if uploaded_files:
        if st.button("🚀 Process & Index Documents"):
            chunk_size    = st.session_state.get("chunk_size",    DEFAULT_CHUNK_SIZE)
            chunk_overlap = st.session_state.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
            all_new_chunks = []

            for uf in uploaded_files:
                file_bytes = uf.getvalue()
                file_hash  = DocumentLoaders.calculate_file_hash(file_bytes)

                existing = st.session_state.db.get_all_documents()
                if any(d["file_hash"] == file_hash for d in existing):
                    st.info(f"'{uf.name}' already indexed — skipping.")
                    continue

                save_path = os.path.join(str(UPLOAD_DIR), uf.name)
                with open(save_path, "wb") as f:
                    f.write(file_bytes)

                with st.spinner(f"Parsing '{uf.name}'…"):
                    try:
                        pages  = DocumentLoaders.load_any_document(save_path, uf.name)
                        chunks = DocumentLoaders.split_documents(pages, chunk_size, chunk_overlap)
                    except Exception as exc:
                        st.error(f"Failed to parse '{uf.name}': {exc}")
                        continue

                doc_id = str(uuid.uuid4())
                st.session_state.db.log_document(doc_id, uf.name, file_hash, "Generating summary…", len(chunks))
                all_new_chunks.extend(chunks)

                threading.Thread(
                    target=_bg_summarise,
                    args=(st.session_state.groq_service, st.session_state.db, doc_id, uf.name, pages),
                    daemon=True,
                ).start()

                st.success(f"✅ '{uf.name}' — {len(chunks)} chunks indexed.")

            if all_new_chunks:
                r = st.session_state.retrievers[current_session_id]
                r.build_indices(all_new_chunks)
                r.save(f"retriever_data_{current_session_id}")
                st.session_state.retriever = r
                st.session_state.rag_chain.retriever = r

                docs = st.session_state.db.get_all_documents()
                st.session_state.loaded_doc_hashes = ",".join(sorted(d["file_hash"] for d in docs))
                st.session_state.uploader_key += 1
                st.rerun()

    # ── Indexed documents list ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📚 Indexed Documents")
    all_docs = st.session_state.db.get_all_documents()
    if all_docs:
        for doc in all_docs:
            with st.expander(f"📄 {doc['filename']}", expanded=False):
                st.caption(f"Chunks: {doc['num_chunks']} | Uploaded: {time.strftime('%Y-%m-%d', time.localtime(doc['upload_time']))}")
                st.write(doc.get("summary", "Summary pending…"))
        if st.button("🗑️ Clear All Documents"):
            st.session_state.db.clear_documents()
            st.session_state.cache.clear()
            for f in os.listdir(str(UPLOAD_DIR)):
                try:
                    os.remove(os.path.join(str(UPLOAD_DIR), f))
                except Exception:
                    pass
            r = HybridRetriever()
            st.session_state.retrievers[current_session_id] = r
            st.session_state.retriever = r
            st.session_state.rag_chain.retriever = r
            st.rerun()
    else:
        st.info("No documents indexed yet.")

    # ── Session management ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 💬 Chat Sessions")
    all_sessions = st.session_state.db.get_all_sessions()
    session_names = {s["session_id"]: s["session_name"] for s in all_sessions}

    selected_session = st.selectbox(
        "Active Session",
        options=[s["session_id"] for s in all_sessions],
        format_func=lambda sid: session_names.get(sid, sid),
        index=0,
    )
    if selected_session != st.session_state.current_session_id:
        st.session_state.current_session_id = selected_session
        st.rerun()

    col_new, col_del = st.columns(2)
    with col_new:
        if st.button("➕ New Session"):
            new_id   = str(uuid.uuid4())
            count    = len(all_sessions) + 1
            new_name = f"🔭 Session {count}"
            st.session_state.db.create_session(new_id, new_name)
            st.session_state.current_session_id = new_id
            st.rerun()
    with col_del:
        if st.button("🗑️ Delete Session"):
            st.session_state.db.delete_session(current_session_id)
            remaining = st.session_state.db.get_all_sessions()
            if remaining:
                st.session_state.current_session_id = remaining[0]["session_id"]
            else:
                new_id = str(uuid.uuid4())
                st.session_state.db.create_session(new_id, "🔭 Default Intel Session")
                st.session_state.current_session_id = new_id
            st.rerun()

    st.markdown("---")
    st.markdown(
        f"**Live Chunks in Index:** `{live}`  \n"
        f"**Session:** `{current_session_id[:8]}…`"
    )

# ── Main content area ─────────────────────────────────────────────────────────
st.markdown('<div class="gradient-title">🔭 DeepLens</div>', unsafe_allow_html=True)
st.markdown('<div class="gradient-subtitle">Advanced AI Document Intelligence & RAG Analytics Platform</div>', unsafe_allow_html=True)

tab_chat, tab_eval, tab_analytics, tab_interviewer = st.tabs([
    "💬 Chat",
    "🧪 Evaluation",
    "📊 Analytics",
    "🎤 Interviewer",
])

with tab_chat:
    render_chat_tab()

with tab_eval:
    render_eval_tab()

with tab_analytics:
    render_analytics_tab()

with tab_interviewer:
    render_interviewer_tab()