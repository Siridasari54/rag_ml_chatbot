import streamlit as st
from ui.components import UIComponents


def render_analytics_tab():
    """Renders the DeepLens Token Consumption & Cache Analytics tab."""
    db = st.session_state.db
    current_session_id = st.session_state.current_session_id

    st.markdown("### 📊 Token Consumption & Cache Analytics")

    sess_usage = db.get_session_token_usage(current_session_id)
    all_usage  = db.get_all_time_token_usage()

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Current Session Usage")
        s1, s2 = st.columns(2)
        with s1:
            UIComponents.render_stat_card(f"{sess_usage['prompt']:,}", "Prompt Tokens")
        with s2:
            UIComponents.render_stat_card(f"{sess_usage['completion']:,}", "Completion Tokens")
        st.markdown("<br>", unsafe_allow_html=True)
        UIComponents.render_stat_card(f"{sess_usage['total']:,}", "Total Session Tokens")

    with col_right:
        st.markdown("#### All-Time Usage")
        a1, a2 = st.columns(2)
        with a1:
            UIComponents.render_stat_card(f"{all_usage['prompt']:,}", "Prompt Tokens")
        with a2:
            UIComponents.render_stat_card(f"{all_usage['completion']:,}", "Completion Tokens")
        st.markdown("<br>", unsafe_allow_html=True)
        UIComponents.render_stat_card(f"{all_usage['total']:,}", "Total All-Time Tokens")

    st.markdown("---")
    st.markdown("#### 🧠 Smart Cache Optimisation Statistics")

    # FIX #5: Removed the duplicate raw-SQL block that used db._get_connection()
    # directly and rendered st.columns(3) with stale values. Now we use only the
    # public db.get_cache_stats() service-layer method and render once cleanly.
    try:
        stats        = db.get_cache_stats()
        total_answers = stats["total"]
        cache_hits    = stats["hits"]
        cache_misses  = stats["misses"]
        hit_rate      = (cache_hits / total_answers * 100) if total_answers > 0 else 0.0

        st.markdown(f"**Total Queries Answered**: `{total_answers}`")

        c1, c2, c3 = st.columns(3)
        with c1:
            UIComponents.render_stat_card(str(cache_hits), "Cache Hits")
        with c2:
            UIComponents.render_stat_card(str(cache_misses), "Cache Misses")
        with c3:
            UIComponents.render_stat_card(f"{hit_rate:.1f}%", "Cache Hit Rate")

    except Exception as exc:
        st.error(f"Error reading cache metrics: {exc}")