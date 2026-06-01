import streamlit as st
import logging

logger = logging.getLogger(__name__)

def render_compare_tab():
    """Renders the Document Comparison tab."""
    st.markdown('<div class="section-title">📑 Document Comparison Mode</div>', unsafe_allow_html=True)
    st.markdown("Select two uploaded documents to compare their main topics, key concepts, technologies mentioned, similarities, and differences.")

    db = st.session_state.db
    groq_service = st.session_state.groq_service

    all_docs = db.get_all_documents()

    if len(all_docs) < 2:
        st.warning("⚠️ Please upload and index at least **two (2)** documents in the sidebar to enable Document Comparison Mode.")
        return

    doc_options = {d["id"]: d["filename"] for d in all_docs}
    doc_by_id = {d["id"]: d for d in all_docs}

    col1, col2 = st.columns(2)
    with col1:
        doc_a_id = st.selectbox(
            "Select Document A",
            options=list(doc_options.keys()),
            format_func=lambda did: doc_options[did],
            key="compare_doc_a"
        )
    with col2:
        # Filter out Doc A to prevent selecting the same document
        remaining_options = [did for did in doc_options.keys() if did != doc_a_id]
        doc_b_id = st.selectbox(
            "Select Document B",
            options=remaining_options,
            format_func=lambda did: doc_options[did],
            key="compare_doc_b"
        )

    # Use session state to cache comparison output to avoid loss on tab switch/rerun
    if "comparison_cache" not in st.session_state:
        st.session_state.comparison_cache = {}

    cache_key = f"{doc_a_id}_{doc_b_id}"

    if st.button("📊 Compare Documents", type="primary", use_container_width=True):
        if doc_a_id == doc_b_id:
            st.error("Please select two different documents to compare.")
            return

        doc_a = doc_by_id[doc_a_id]
        doc_b = doc_by_id[doc_b_id]

        doc_a_name = doc_a["filename"]
        doc_b_name = doc_b["filename"]

        doc_a_summary = doc_a.get("summary", "Summary pending...")
        doc_b_summary = doc_b.get("summary", "Summary pending...")

        # If summary is too short or placeholder, let's grab a few chunks from the index to enrich comparison context
        retriever = st.session_state.get("retriever")
        doc_a_chunks_text = ""
        doc_b_chunks_text = ""

        if retriever and hasattr(retriever, "chunks") and retriever.chunks:
            # Gather up to 3 chunks belonging to Doc A and Doc B
            a_chunks = [c.page_content for c in retriever.chunks if c.metadata.get("source") == doc_a_name][:3]
            b_chunks = [c.page_content for c in retriever.chunks if c.metadata.get("source") == doc_b_name][:3]
            doc_a_chunks_text = "\n\n".join(a_chunks)
            doc_b_chunks_text = "\n\n".join(b_chunks)

        compare_prompt = f"""You are a senior RAG analysis assistant.
Analyze and compare the following two documents.

Document 1:
Name: {doc_a_name}
Summary: {doc_a_summary}
Sample Content Chunks:
{doc_a_chunks_text}

Document 2:
Name: {doc_b_name}
Summary: {doc_b_summary}
Sample Content Chunks:
{doc_b_chunks_text}

Compare them across:
1. Main Topics (core subjects explored in the documents)
2. Key Concepts (important models, theories, terms, or frameworks)
3. Technologies Mentioned (software tools, programming libraries, algorithms)
4. Similarities (shared ideas, overlapping methods, or common objectives)
5. Differences (divergent arguments, distinct focus areas, or contrasting technologies)

Generate a structured comparison table in Markdown where the columns are:
| Aspect | {doc_a_name} | {doc_b_name} |

Follow the table with a 2-3 sentence executive summary contrasting these two documents.
"""

        with st.spinner(f"Comparing '{doc_a_name}' and '{doc_b_name}'..."):
            try:
                response = groq_service.generate_response(
                    system_prompt="You are a professional research analyst comparing technical documents.",
                    prompt=compare_prompt
                )
                st.session_state.comparison_cache[cache_key] = response
            except Exception as e:
                st.error(f"Failed to generate comparison: {e}")
                logger.error(f"Comparison error: {e}")

    if cache_key in st.session_state.comparison_cache:
        st.markdown("---")
        st.markdown(st.session_state.comparison_cache[cache_key])
