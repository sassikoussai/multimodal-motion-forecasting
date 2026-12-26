"""
src/ui/components.py
--------------------
Composants réutilisables reproduisant les composants Figma :
  - Header avec badges d'état
  - Cartes KPI
  - Barres d'importance XAI
"""

import streamlit as st
from src.ui.styles import TOKENS


def badge_html(text: str, hex_color: str) -> str:
    return (
        f'<span class="mf-badge" style="background:{hex_color}24; '
        f'border:1px solid {hex_color}66; color:{hex_color};">{text}</span>'
    )


def render_header(api_ok: bool, model_version: str, latency_ms: float):
    status_badge = (
        badge_html("API: /health OK", TOKENS["status_success"])
        if api_ok
        else badge_html("API: Hors ligne", TOKENS["status_danger"])
    )
    ver_badge = badge_html(f"Model: {model_version}", TOKENS["accent_sky"])
    lat_badge = badge_html(f"Latency p50: {latency_ms:.1f} ms", TOKENS["status_warning"])

    st.markdown(
        f"""
        <div class="mf-header">
            <div>
                <div class="mf-title">Multimodal Motion Forecasting — NuScenes Demo</div>
                <div class="mf-subtitle">FastAPI + TorchScript (Cross-Attention) + MLflow Registry + XAI</div>
            </div>
            <div style="display:flex; gap:10px; flex-wrap:wrap;">
                {status_badge}
                {ver_badge}
                {lat_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, color: str = TOKENS["text_primary"]):
    st.markdown(
        f"""
        <div class="mf-card" style="padding:16px;">
            <div class="mf-kpi-label">{label}</div>
            <div class="mf-kpi-value" style="color:{color};">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_xai_bars(importances: dict):
    """Affiche les barres d'attribution IG exactement comme la carte XAI du design Figma."""
    if not importances:
        st.info("Aucune attribution disponible.")
        return

    max_val = max(importances.values()) if max(importances.values()) > 0 else 1.0
    sorted_items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    palette = [
        TOKENS["accent_sky"],
        TOKENS["accent_sky"],
        TOKENS["status_success"],
        TOKENS["status_success"],
        TOKENS["status_warning"],
        TOKENS["accent_indigo"],
        TOKENS["text_muted"],
    ]

    html_parts = []
    for idx, (col, val) in enumerate(sorted_items):
        pct = min(100.0, max(2.0, (val / max_val) * 100.0)) if val > 0 else 0.0
        color = palette[idx % len(palette)]
        html_parts.append(
            f"""
            <div class="mf-bar-row">
                <div class="mf-bar-head">
                    <span>{col}</span>
                    <span style="color:{TOKENS['text_muted']};">{val:.3f}</span>
                </div>
                <div class="mf-bar-track">
                    <div class="mf-bar-fill" style="width:{pct:.1f}%; background:{color};"></div>
                </div>
            </div>
            """
        )
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_styled_table(df):
    """Affiche un DataFrame en tableau HTML SaaS (sans dépendance pyarrow)."""
    headers = "".join(
        f'<th style="text-align:left; padding:10px 14px; font-size:12px; font-weight:600; '
        f'color:{TOKENS["text_muted"]}; border-bottom:1px solid {TOKENS["border_subtle"]};">{col}</th>'
        for col in df.columns
    )
    rows_html = []
    for _, row in df.iterrows():
        cells = "".join(
            f'<td style="padding:10px 14px; font-size:13px; color:{TOKENS["text_primary"]}; '
            f'border-bottom:1px solid {TOKENS["border_subtle"]};">{val}</td>'
            for val in row.tolist()
        )
        rows_html.append(f"<tr>{cells}</tr>")

    st.markdown(
        f"""
        <div class="mf-card" style="padding:0; overflow-x:auto;">
            <table style="width:100%; border-collapse:collapse; background:{TOKENS['bg_surface']};">
                <thead><tr style="background:{TOKENS['bg_inset']};">{headers}</tr></thead>
                <tbody>{"".join(rows_html)}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
