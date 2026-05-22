import os
import time
import json
import math
import threading
import logging
import streamlit as st
from utils.token_counter import count_tokens
from utils.helpers import calculate_confidence_score
from ui.components import UIComponents
from config.settings import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def render_chat_tab():
    """Renders the DeepLens Chat Dashboard tab."""
    db                 = st.session_state.db
    current_session_id = st.session_state.current_session_id
    groq_service       = st.session_state.groq_service
    retriever          = st.session_state.retriever
    # FIX #1 & #6: Use rag_chain (always initialized in app.py) instead of
    # rag_facade (which was never added to session_state in app.py).
    rag_chain          = st.session_state.rag_chain
    cache              = st.session_state.cache
    eval_service       = st.session_state.eval_service

    top_k           = st.session_state.get("top_k", 5)
    alpha           = st.session_state.get("alpha", 0.5)
    use_llm_rewrite = st.session_state.get("use_llm_rewrite", True)

    if "input_query" not in st.session_state:
        st.session_state.input_query = ""

    history = db.get_chat_history(current_session_id)

    # ── Starter questions (empty session only) ────────────────────────────────
    if not history:
        questions = (
            st.session_state.get("suggested_starter_questions")
            or db.get_all_starter_questions()
        )
        if questions:
            st.markdown("#### 💡 Suggested Starter Questions")
            cols = st.columns(min(len(questions), 3))
            for idx, q in enumerate(questions[:3]):
                with cols[idx % 3]:
                    if st.button(q, key=f"starter_btn_{idx}"):
                        st.session_state.input_query = q
                        st.rerun()

    # ── Faithfulness warning map ──────────────────────────────────────────────
    evaluations = db.get_evaluations(current_session_id)
    faithfulness_map = {
        e["query"]: e["faithfulness"]
        for e in evaluations
        if e.get("faithfulness") is not None
    }

    # ── Render history ────────────────────────────────────────────────────────
    last_user_query = ""
    for msg in history:
        if msg["role"] == "user":
            last_user_query = msg["content"]
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and last_user_query:
                f_score = faithfulness_map.get(last_user_query, 1.0)
                if f_score < 0.5:
                    st.warning(
                        f"⚠️ **Warning**: Possible hallucination detected "
                        f"(Faithfulness: {f_score:.2f}). Verify with source documents."
                    )
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                is_hit = msg.get("is_cache_hit", 0) == 1
                UIComponents.render_badges(
                    is_cache_hit=is_hit,
                    is_query_rewritten=bool(msg.get("rewritten_query")),
                    total_tokens=msg.get("total_tokens", 0),
                )
                UIComponents.render_confidence_bar(msg.get("confidence_score", 0.0))
                try:
                    sources = msg.get("retrieved_sources") or []
                    if sources:
                        UIComponents.render_citations(sources)
                except Exception:
                    pass

    # ── Chat input ────────────────────────────────────────────────────────────
    user_query = st.chat_input("Ask DeepLens about your documents…")
    if st.session_state.input_query:
        user_query = st.session_state.input_query
        st.session_state.input_query = ""

    if user_query:
        if not groq_service.is_ready():
            st.error("Please configure a valid Groq API Key.")
            return

        if not retriever.chunks:
            docs_in_db = db.get_all_documents()
            if docs_in_db:
                st.warning(
                    "⚠️ Search index is empty. Your documents are recorded but the "
                    "in-memory index needs to be rebuilt (e.g. after a server restart)."
                )
                if st.button("🔄 Rebuild Index Now", key="chat_rebuild_btn"):
                    with st.spinner("Rebuilding index…"):
                        from app import rebuild_index
                        chunk_size    = st.session_state.get("chunk_size",    DEFAULT_CHUNK_SIZE)
                        chunk_overlap = st.session_state.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
                        n = rebuild_index(chunk_size, chunk_overlap)
                    if n:
                        st.success(f"✅ {n} chunks rebuilt — ready to chat!")
                        st.rerun()
                    else:
                        st.error("Rebuild failed. Check that uploaded files still exist on disk.")
            else:
                st.warning("No documents loaded. Please upload documents in the sidebar first.")
            return

        with st.chat_message("user"):
            st.markdown(user_query)
        db.add_chat_message(current_session_id, "user", user_query, is_cache_hit=0)

        active_hashes = st.session_state.get("loaded_doc_hashes", "")
        cached_res    = cache.get(user_query, active_hashes, embeddings=retriever.embeddings)

        with st.chat_message("assistant"):
            response_text   = ""
            sources         = []
            conf_score      = 0.0
            p_tokens        = 0
            c_tokens        = 0
            t_tokens        = 0
            rewritten_query = ""
            cache_hit       = False
            gate_res        = {"score": 1.0, "reason": "", "warning": ""}

            if cached_res:
                # ── Cache hit: simulate typing ────────────────────────────────
                cache_hit     = True
                response_text = cached_res["response"]
                sources       = cached_res.get("sources", [])
                conf_score    = cached_res.get("confidence_score", 0.0)
                p_tokens      = cached_res.get("prompt_tokens", 0)
                c_tokens      = cached_res.get("completion_tokens", 0)
                t_tokens      = cached_res.get("total_tokens", 0)
                placeholder = st.empty()
                typed = ""
                for word in response_text.split(" "):
                    typed += word + " "
                    placeholder.markdown(typed + "▌")
                    time.sleep(0.01)
                placeholder.markdown(response_text)

            else:
                # ── Fresh RAG run ─────────────────────────────────────────────
                # FIX #1, #2, #3: Use rag_chain (wired to the FAISS+BM25 index
                # built from uploaded documents) instead of rag_facade (which
                # uses a disconnected ChromaDB index that is always empty).
                # rag_chain.prepare_rag_payload() already returns List[Dict]
                # sources with the correct keys (source, page, content, score),
                # so no conversion is needed downstream.
                with st.spinner("Retrieving context…"):
                    rewritten_query, sources, system_prompt, human_prompt = (
                        rag_chain.prepare_rag_payload(
                            query=user_query,
                            chat_history=db.get_chat_history(current_session_id),
                            top_k=top_k,
                            alpha=alpha,
                            use_llm_rewrite=use_llm_rewrite,
                        )
                    )

                    # Stream the response token by token
                    placeholder = st.empty()
                    streamed = ""
                    for token in groq_service.generate_response_stream(
                        system_prompt, human_prompt
                    ):
                        streamed += token
                        placeholder.markdown(streamed + "▌")
                    placeholder.markdown(streamed)
                    response_text = streamed

                    p_tokens = count_tokens(human_prompt)
                    c_tokens = count_tokens(response_text)
                    t_tokens = p_tokens + c_tokens

                # FIX #9: sources is already List[Dict] from prepare_rag_payload,
                # no conversion needed. (Old rag_facade code returned List[Chunk]
                # pydantic objects which caused TypeError on src['source'] etc.)
                conf_score = calculate_confidence_score(
                    sources, response_text, embeddings=retriever.embeddings
                )

                gate_res = rag_chain.run_faithfulness_gate(sources, response_text)
                if gate_res.get("warning"):
                    st.warning(gate_res["warning"])

                cache.set(
                    query=user_query,
                    active_doc_hashes=active_hashes,
                    response=response_text,
                    sources=sources,
                    confidence_score=conf_score,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    total_tokens=t_tokens,
                    embeddings=retriever.embeddings,
                )

            # ── Render UI elements ────────────────────────────────────────────
            UIComponents.render_badges(
                cache_hit,
                bool(rewritten_query and rewritten_query != user_query),
                t_tokens,
            )
            UIComponents.render_confidence_bar(conf_score)
            UIComponents.render_citations(sources)

            # ── Persist assistant message ──────────────────────────────────────
            db.add_chat_message(
                session_id=current_session_id,
                role="assistant",
                content=response_text,
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=t_tokens,
                confidence_score=conf_score,
                retrieved_sources=sources,
                rewritten_query=rewritten_query,
                is_cache_hit=1 if cache_hit else 0,
            )

            # ── Background evaluation + follow-up generation ──────────────────
            if (
                not cache_hit
                and response_text
                and "This topic isn't covered" not in response_text
            ):
                context_chunks = [s["content"] for s in sources]
                precalc        = {"score": gate_res["score"], "reason": gate_res["reason"]}

                def _bg_eval(sess_id, u_query, res_text, c_chunks, p_calc):
                    try:
                        evals = eval_service.run_full_evaluation(
                            query=u_query,
                            context_chunks=c_chunks,
                            answer=res_text,
                            precalculated_faithfulness=p_calc,
                        )
                        db.log_evaluation(
                            session_id=sess_id,
                            query=u_query,
                            answer=res_text,
                            faithfulness=evals["faithfulness"]["score"],
                            faithfulness_reason=evals["faithfulness"]["reason"],
                            answer_relevancy=evals["answer_relevancy"]["score"],
                            answer_relevancy_reason=evals["answer_relevancy"]["reason"],
                            context_precision=evals["context_precision"]["score"],
                            context_precision_reason=evals["context_precision"]["reason"],
                            context_recall=0.0,
                            context_recall_reason="No ground truth provided",
                        )
                        follow_ups = groq_service.generate_follow_ups(res_text)
                        if follow_ups:
                            st.session_state.suggested_questions = follow_ups
                    except Exception as exc:
                        logger.error(f"Background eval/follow-up failed: {exc}")

                threading.Thread(
                    target=_bg_eval,
                    args=(current_session_id, user_query, response_text, context_chunks, precalc),
                    daemon=True,
                ).start()

    # ── Follow-up question buttons ────────────────────────────────────────────
    if st.session_state.get("suggested_questions"):
        st.markdown("<br>", unsafe_allow_html=True)
        st.caption("💡 Follow-up Questions:")
        cols = st.columns(3)
        for idx, q in enumerate(st.session_state.suggested_questions):
            with cols[idx % 3]:
                if st.button(q, key=f"follow_up_btn_{idx}"):
                    st.session_state.input_query = q
                    st.session_state.suggested_questions = []
                    st.rerun()

    # ── Export ────────────────────────────────────────────────────────────────
    if history:
        st.markdown("---")
        st.markdown("#### 📥 Export Conversation")
        txt_lines = []
        for msg in history:
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(msg["timestamp"]))
            txt_lines.append(f"[{msg['role'].upper()}] - {ts}")
            txt_lines.append(f"Content: {msg['content']}")
            if msg.get("confidence_score"):
                txt_lines.append(f"Confidence: {int(msg['confidence_score'] * 100)}%")
            txt_lines.append("=" * 50 + "\n")
        txt_content = "\n".join(txt_lines)
        st.download_button(
            label="Download as TXT",
            data=txt_content,
            file_name=f"deeplens_chat_{current_session_id}.txt",
            mime="text/plain",
        )

        html_rows = ""
        for msg in history:
            role_cls = "user" if msg["role"] == "user" else "assistant"
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(msg["timestamp"]))
            html_rows += (
                f"<p class='{role_cls}'>{msg['role'].upper()} "
                f"<span class='meta'>({ts})</span></p>"
                f"<blockquote>{msg['content']}</blockquote>"
            )
        html_content = f"""<html>
<head><title>DeepLens Chat Export</title>
<style>
  body {{font-family:Arial,sans-serif;padding:20px;line-height:1.6;}}
  .user {{color:#4facfe;font-weight:bold;}}
  .assistant {{color:#7f00ff;font-weight:bold;}}
  .meta {{font-size:.8rem;color:#888;}}
  blockquote {{background:#f9f9f9;border-left:5px solid #ccc;margin:1.5em 10px;padding:.5em 10px;}}
</style></head>
<body>
<h1>🔭 DeepLens Conversation Audit Log</h1>
<p>Session ID: {current_session_id}</p><hr>
{html_rows}
</body></html>"""
        st.download_button(
            label="Download as HTML (Print-to-PDF)",
            data=html_content,
            file_name=f"deeplens_chat_{current_session_id}.html",
            mime="text/html",
        )