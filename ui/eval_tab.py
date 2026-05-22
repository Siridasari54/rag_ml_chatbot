import os
import json
import streamlit as st
from ui.components import UIComponents

def render_eval_tab():
    """Renders the DeepLens RAGAS Evaluation Benchmarks tab."""
    db = st.session_state.db
    current_session_id = st.session_state.current_session_id
    retriever = st.session_state.retriever
    rag_chain = st.session_state.rag_chain
    eval_service = st.session_state.eval_service
    groq_service = st.session_state.groq_service
    
    # Read parameters from session state
    top_k = st.session_state.get("top_k", 5)
    alpha = st.session_state.get("alpha", 0.5)

    st.markdown("### 🧪 LLM-as-a-Judge Evaluation Benchmarks")
    st.write("DeepLens allows testing your RAG retriever configuration against a preset validation dataset.")

    preset_dataset = []
    preset_path = os.path.join("data", "preset_qa.json")
    if os.path.exists(preset_path):
        with open(preset_path, "r") as f:
            preset_dataset = json.load(f)

    if not retriever.chunks:
        st.warning("Please upload documents in the sidebar first to index content and enable evaluation.")
    else:
        st.markdown(f"**Loaded Preset QA Dataset**: `{len(preset_dataset)}` test questions.")
        
        if st.button("🚀 Run Ground Truth Benchmarks", help="Executes prompt generation and evaluates all metrics."):
            progress_bar = st.progress(0.0)
            
            with st.spinner("Running evaluations across all queries..."):
                for idx, qa in enumerate(preset_dataset):
                    query = qa["query"]
                    ground_truth = qa["ground_truth"]
                    
                    # 1. Retrieve context chunks
                    retrieved_results = retriever.retrieve(query, top_k=top_k, alpha=alpha)
                    context_chunks = [doc.page_content for doc, _ in retrieved_results]
                    
                    # 2. Generate response
                    rewritten_query, sources, system_prompt, human_prompt = rag_chain.prepare_rag_payload(
                        query=query,
                        chat_history=[],
                        top_k=top_k,
                        alpha=alpha,
                        use_llm_rewrite=False
                    )
                    
                    response_text = groq_service.generate_response(system_prompt, human_prompt)
                    
                    # 3. Evaluate metrics
                    evals = eval_service.run_full_evaluation(
                        query=query,
                        context_chunks=context_chunks,
                        answer=response_text,
                        ground_truth=ground_truth
                    )
                    
                    # 4. Log evaluation results to SQLite
                    db.log_evaluation(
                        session_id=current_session_id,
                        query=query,
                        answer=response_text,
                        faithfulness=evals["faithfulness"]["score"],
                        faithfulness_reason=evals["faithfulness"]["reason"],
                        answer_relevancy=evals["answer_relevancy"]["score"],
                        answer_relevancy_reason=evals["answer_relevancy"]["reason"],
                        context_precision=evals["context_precision"]["score"],
                        context_precision_reason=evals["context_precision"]["reason"],
                        context_recall=evals["context_recall"]["score"],
                        context_recall_reason=evals["context_recall"]["reason"]
                    )
                    
                    progress_bar.progress((idx + 1) / len(preset_dataset))
            
            st.success("Benchmarks completed successfully!")
            st.rerun()

    # Display logged evaluations for current session
    logged_evals = db.get_evaluations(current_session_id)
    if logged_evals:
        # Calculate Average scores
        avg_faith = sum(e["faithfulness"] for e in logged_evals) / len(logged_evals)
        avg_rel = sum(e["answer_relevancy"] for e in logged_evals) / len(logged_evals)
        avg_prec = sum(e["context_precision"] for e in logged_evals) / len(logged_evals)
        avg_rec = sum(e["context_recall"] for e in logged_evals) / len(logged_evals)
        
        st.markdown("#### 📊 Session Average Benchmark Scores")
        score_col1, score_col2, score_col3, score_col4 = st.columns(4)
        with score_col1:
            UIComponents.render_stat_card(f"{avg_faith:.2f}", "Faithfulness")
        with score_col2:
            UIComponents.render_stat_card(f"{avg_rel:.2f}", "Answer Relevancy")
        with score_col3:
            UIComponents.render_stat_card(f"{avg_prec:.2f}", "Context Precision")
        with score_col4:
            UIComponents.render_stat_card(f"{avg_rec:.2f}", "Context Recall")
            
        st.markdown("---")
        st.markdown("#### 📜 Test Run Details")
        for idx, ev in enumerate(logged_evals):
            with st.expander(f"Q: {ev['query']}", expanded=(idx==0)):
                st.markdown(f"**Generated Response:**\n{ev['answer']}")
                
                det_col1, det_col2 = st.columns(2)
                with det_col1:
                    st.markdown(f"**🟢 Faithfulness: {ev['faithfulness']:.2f}**")
                    st.caption(f"Reason: {ev['faithfulness_reason']}")
                    st.markdown(f"**🔵 Answer Relevancy: {ev['answer_relevancy']:.2f}**")
                    st.caption(f"Reason: {ev['answer_relevancy_reason']}")
                with det_col2:
                    st.markdown(f"**🟡 Context Precision: {ev['context_precision']:.2f}**")
                    st.caption(f"Reason: {ev['context_precision_reason']}")
                    st.markdown(f"**🔴 Context Recall: {ev['context_recall']:.2f}**")
                    st.caption(f"Reason: {ev['context_recall_reason']}")
    else:
        st.info("No evaluations run yet. Run the benchmarks above to view performance diagnostics.")
