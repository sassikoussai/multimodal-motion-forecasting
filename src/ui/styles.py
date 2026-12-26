"""
src/ui/styles.py
----------------
Design tokens et CSS personnalisés générés à partir du fichier Figma
`MotionForecast Multimodal UI` (collection `MotionForecast Tokens`).
"""

import streamlit as st

TOKENS = {
    "bg_canvas": "#0b1120",
    "bg_surface": "#111827",
    "bg_inset": "#0f172a",
    "border_subtle": "#1e293b",
    "border_input": "#334155",
    "accent_sky": "#38bdf8",
    "accent_indigo": "#818cf8",
    "status_success": "#22c55e",
    "status_warning": "#f59e0b",
    "status_danger": "#ef4444",
    "text_primary": "#f8fafc",
    "text_muted": "#94a3b8",
}


def inject_figma_css():
    """Injecte la feuille de style SaaS inspirée de Linear/Stripe et fidèle au design Figma."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        .stApp {{
            background-color: {TOKENS["bg_canvas"]};
            color: {TOKENS["text_primary"]};
        }}

        /* Masquer le header Streamlit par défaut pour un rendu SaaS épuré */
        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        /* Sidebar fidèle au panneau Figma (360px, #111827, bordure #1e293b) */
        section[data-testid="stSidebar"] {{
            background-color: {TOKENS["bg_surface"]};
            border-right: 1px solid {TOKENS["border_subtle"]};
        }}

        section[data-testid="stSidebar"] .stRadio > div {{
            gap: 6px;
        }}

        section[data-testid="stSidebar"] .stRadio label {{
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 8px;
            padding: 10px 14px;
            transition: all 0.15s ease;
        }}

        section[data-testid="stSidebar"] .stRadio label:hover {{
            background-color: rgba(56, 189, 248, 0.08);
            border-color: rgba(56, 189, 248, 0.25);
        }}

        /* Bouton principal fidèle au CTA Figma (#38bdf8) */
        .stButton > button[kind="primary"] {{
            background-color: {TOKENS["accent_sky"]};
            color: {TOKENS["bg_inset"]};
            font-weight: 700;
            border-radius: 8px;
            border: none;
            padding: 0.65rem 1rem;
            transition: transform 0.1s ease, opacity 0.15s ease;
        }}
        .stButton > button[kind="primary"]:hover {{
            opacity: 0.92;
            transform: translateY(-1px);
        }}

        /* Cartes SaaS (12px radius, bordure #1e293b, ombre portée Figma) */
        .mf-card {{
            background-color: {TOKENS["bg_surface"]};
            border: 1px solid {TOKENS["border_subtle"]};
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
            margin-bottom: 14px;
        }}

        .mf-kpi-label {{
            color: {TOKENS["text_muted"]};
            font-size: 12px;
            font-weight: 500;
            margin-bottom: 6px;
        }}

        .mf-kpi-value {{
            font-size: 20px;
            font-weight: 700;
            line-height: 1.2;
        }}

        /* Badges pilules Figma */
        .mf-badge {{
            display: inline-flex;
            align-items: center;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
        }}

        .mf-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid {TOKENS["border_subtle"]};
        }}

        .mf-title {{
            font-size: 24px;
            font-weight: 700;
            color: {TOKENS["text_primary"]};
            margin: 0;
        }}

        .mf-subtitle {{
            font-size: 13px;
            color: {TOKENS["text_muted"]};
            margin-top: 4px;
        }}

        /* Barres de progression XAI */
        .mf-bar-row {{
            margin-bottom: 12px;
        }}
        .mf-bar-head {{
            display: flex;
            justify-content: space-between;
            font-size: 12px;
            font-weight: 500;
            color: {TOKENS["text_primary"]};
            margin-bottom: 5px;
        }}
        .mf-bar-track {{
            width: 100%;
            height: 10px;
            background-color: {TOKENS["bg_inset"]};
            border-radius: 6px;
            overflow: hidden;
        }}
        .mf-bar-fill {{
            height: 100%;
            border-radius: 6px;
        }}

        /* Tables propres */
        [data-testid="stDataFrame"] {{
            border: 1px solid {TOKENS["border_subtle"]};
            border-radius: 10px;
            overflow: hidden;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
