import streamlit as st

def inject_cyberpunk_styles():
    """Injects premium cyberpunk UI styling using gradients, glassmorphism, and subtle animations."""
    st.markdown(
        """
        <style>
        /* Import premium fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Orbitron:wght@500;700&display=swap');

        /* Full‑screen neon gradient background with slow animation */
        .stApp {
            background: linear-gradient(135deg, #0d1117, #1a1f2b, #24292e);
            background-size: 400% 400%;
            animation: gradientShift 20s ease infinite;
            color: #e1e4e8;
            font-family: 'Inter', sans-serif;
        }
        @keyframes gradientShift {
            0% {background-position: 0% 50%;}
            50% {background-position: 100% 50%;}
            100% {background-position: 0% 50%;}
        }

        /* Header styling – neon glow */
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Orbitron', sans-serif;
            color: #ffffff;
        }

        /* Cyberpunk Gradient Heading */
        .gradient-title {
            background: linear-gradient(90deg, #00f2fe 0%, #4facfe 50%, #7f00ff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
            text-shadow: 0 0 30px rgba(0, 242, 254, 0.2);
        }

        .gradient-subtitle {
            color: #8b949e;
            font-size: 1.1rem;
            margin-bottom: 2rem;
            border-bottom: 1px solid #21262d;
            padding-bottom: 1rem;
        }

        /* Custom Sidebar Styles */
        section[data-testid="stSidebar"] {
            background-color: #0b0e14 !important;
            border-right: 1px solid #30363d;
        }

        /* Stat Card Widgets */
        .stat-card {
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 15px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: all 0.3s ease;
        }
        
        .stat-card:hover {
            border-color: #00f2fe;
            box-shadow: 0 0 15px rgba(0, 242, 254, 0.25);
            transform: translateY(-2px);
        }

        .stat-val {
            font-size: 1.8rem;
            font-weight: 700;
            color: #00f2fe;
            font-family: 'Orbitron', sans-serif;
            margin-bottom: 5px;
        }

        .stat-lbl {
            font-size: 0.8rem;
            color: #8b949e;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        /* Badge Components */
        .badge {
            display: inline-block;
            padding: 4px 10px;
            font-size: 0.75rem;
            font-weight: 600;
            border-radius: 20px;
            margin-right: 6px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            box-shadow: 0 0 10px rgba(0, 0, 0, 0.3);
        }

        .badge-cache {
            background-color: rgba(0, 242, 254, 0.15);
            color: #00f2fe;
            border: 1px solid #00f2fe;
        }

        .badge-rewrite {
            background-color: rgba(127, 0, 255, 0.15);
            color: #b380ff;
            border: 1px solid #7f00ff;
        }

        .badge-token {
            background-color: rgba(255, 0, 127, 0.15);
            color: #ff007f;
            border: 1px solid #ff007f;
        }

        .badge-doc {
            background-color: rgba(0, 230, 118, 0.15);
            color: #00e676;
            border: 1px solid #00e676;
        }

        /* Glowing Progress Bar */
        .progress-container {
            width: 100%;
            background-color: #21262d;
            border-radius: 5px;
            height: 10px;
            margin: 10px 0;
            overflow: hidden;
            border: 1px solid #30363d;
        }

        .progress-bar {
            height: 100%;
            border-radius: 5px;
            transition: width 0.5s ease-in-out;
        }

        /* Custom Citation Panel */
        .citation-box {
            background-color: #0b0e14;
            border-left: 3px solid #00f2fe;
            padding: 12px 15px;
            border-radius: 0 8px 8px 0;
            margin-bottom: 12px;
            border-top: 1px solid #21262d;
            border-bottom: 1px solid #21262d;
            border-right: 1px solid #21262d;
        }

        .citation-meta {
            font-size: 0.75rem;
            color: #8b949e;
            font-weight: 600;
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
        }

        .citation-content {
            font-size: 0.85rem;
            color: #c9d1d9;
            line-height: 1.5;
            font-style: italic;
        }

        /* Suggested Question Button styling overrides */
        div.stButton > button {
            background-color: #161b22 !important;
            color: #c9d1d9 !important;
            border: 1px solid #30363d !important;
            border-radius: 8px !important;
            transition: all 0.3s ease !important;
            font-size: 0.9rem !important;
            width: 100% !important;
            text-align: left !important;
            padding: 10px 15px !important;
        }

        div.stButton > button:hover {
            border-color: #00f2fe !important;
            color: #ffffff !important;
            box-shadow: 0 0 10px rgba(0, 242, 254, 0.2) !important;
            background-color: #1c212b !important;
        }

        /* Custom Scrollbar for modern look */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: #0d1117;
        }
        ::-webkit-scrollbar-thumb {
            background: #21262d;
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #30363d;
        }

    box-shadow: 0 4px 30px rgba(0,0,0,0.5) !important;
}

/* Make sidebar sections translucent */
section[data-testid="stSidebar"] > div {
    background: rgba(10,14,20,0.65) !important;
    backdrop-filter: blur(10px) !important;
    border-right: 1px solid #30363d !important;
    padding: 15px !important;
}

/* Enhance button hover with neon glow */
div.stButton > button:hover {
    border-color: #7f00ff !important;
    box-shadow: 0 0 12px rgba(127,0,255,0.6) !important;
    background: linear-gradient(135deg, #2a0d3b, #4d0b8c) !important;
}

/* Add subtle animation to stat cards */
.stat-card {
    animation: pulse 4s infinite;
}
@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.02); }
    100% { transform: scale(1); }
}
        /* Tab styling – neon underline for active tab */
        .stTabs > .stTabsBar > button {
            color: #c9d1d9;
            background: transparent;
            border: none;
            font-weight: 600;
            padding: 0.25rem 1rem;
            transition: color 0.3s ease, border-bottom 0.3s ease;
        }
        .stTabs > .stTabsBar > button[data-selected="true"] {
            color: #00f2fe;
            border-bottom: 2px solid #00f2fe;
        }
        .stTabs > .stTabsBar > button:hover {
            color: #7f00ff;
        }
        /* Glassmorphism for content blocks */
        .stVerticalBlock, .stHorizontalBlock {
            background: rgba(24, 28, 34, 0.65) !important;
            border-radius: 12px;
            backdrop-filter: blur(10px) saturate(150%);
            padding: 15px;
            margin: 10px 0;
            box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        }
        </style>
        """,
        unsafe_allow_html=True
    )
