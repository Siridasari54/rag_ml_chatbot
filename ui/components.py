import streamlit as st
from typing import List, Dict, Any

class UIComponents:
    """
    Renders custom UI elements for DeepLens, including stats cards,
    badges, dynamic confidence bars, and source citations.
    """
    
    @staticmethod
    def render_stat_card(value: str, label: str):
        """Renders a cyberpunk styled statistic card."""
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-val">{value}</div>
                <div class="stat-lbl">{label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    @staticmethod
    def render_badges(is_cache_hit: bool, is_query_rewritten: bool, total_tokens: int):
        """Displays badges indicating current processing status of the response."""
        badge_html = ""
        if is_cache_hit:
            badge_html += '<span class="badge badge-cache">⚡ Cache Hit</span>'
        else:
            badge_html += '<span class="badge badge-cache" style="opacity: 0.5;">🔄 Fresh Run</span>'
            
        if is_query_rewritten:
            badge_html += '<span class="badge badge-rewrite">🧠 Query Rewritten</span>'
            
        badge_html += f'<span class="badge badge-token">🎟️ {total_tokens} Tokens</span>'
        
        st.markdown(f'<div style="margin-bottom: 15px;">{badge_html}</div>', unsafe_allow_html=True)

    @staticmethod
    def render_confidence_bar(score: float):
        """
        Renders a glowing horizontal confidence bar.
        Dynamic color shifting:
        - score < 0.4: red
        - 0.4 <= score < 0.7: orange/yellow
        - score >= 0.7: green
        """
        percent = int(score * 100)
        
        # Determine bar colors
        if score < 0.4:
            color = "linear-gradient(90deg, #ff416c 0%, #ff4b2b 100%)"
            shadow = "rgba(255, 75, 43, 0.4)"
        elif score < 0.7:
            color = "linear-gradient(90deg, #f857a6 0%, #ff5858 100%)" # Coral
            color = "linear-gradient(90deg, #f7b733 0%, #fc4a1a 100%)" # Orange-Yellow
            shadow = "rgba(252, 74, 26, 0.4)"
        else:
            color = "linear-gradient(90deg, #00f2fe 0%, #4facfe 100%)" # Cyan / Blue
            shadow = "rgba(0, 242, 254, 0.4)"

        st.markdown(
            f"""
            <div style="margin-top: 10px; margin-bottom: 10px;">
                <div style="display: flex; justify-content: space-between; font-size: 0.85rem; font-weight: 600; color: #8b949e;">
                    <span>Retrieval Confidence</span>
                    <span style="color: #ffffff; font-family: 'Orbitron', sans-serif;">{percent}%</span>
                </div>
                <div class="progress-container">
                    <div class="progress-bar" style="width: {percent}%; background: {color}; box-shadow: 0 0 10px {shadow};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    @staticmethod
    def render_citations(sources: List[Dict[str, Any]]):
        """Displays expanders containing snippets of documents referenced to formulate answers."""
        if not sources:
            return
            
        with st.expander("🔬 View Grounding Sources & Citations", expanded=False):
            for i, src in enumerate(sources):
                score_pct = int(src.get("score", 0.0) * 100)
                st.markdown(
                    f"""
                    <div class="citation-box">
                        <div class="citation-meta">
                            <span>📄 Source {i+1}: {src['source']} (Page {src['page']})</span>
                            <span style="color: #00f2fe;">Relevance: {score_pct}%</span>
                        </div>
                        <div class="citation-content">
                            "{src['content'].strip()}"
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
