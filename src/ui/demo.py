"""
src/ui/demo.py
--------------
Tâche 6 — Interface Streamlit SaaS haute-fidélité traduite depuis Figma
(`MotionForecast Multimodal UI`).

Pages :
  1. Live Inference & XAI
  2. Benchmarks & Optuna
  3. Drift & Monitoring
  4. Model Card & System

Lancement :
  streamlit run src/ui/demo.py --server.port 8501
"""

import os
import sys
from pathlib import Path

# Ajouter la racine du projet au PYTHONPATH pour `streamlit run src/ui/demo.py`
ROOT_DIR = str(Path(__file__).resolve().parents[2])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.api_client import API_URL, call_api, load_json_report, load_text_file
from src.ui.components import render_header, render_kpi_card, render_styled_table, render_xai_bars
from src.ui.styles import TOKENS, inject_figma_css

st.set_page_config(
    page_title="MotionForecast — Multimodal AI Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_figma_css()


def _plotly_dark_layout(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=TOKENS["text_primary"], size=14)),
        paper_bgcolor=TOKENS["bg_surface"],
        plot_bgcolor=TOKENS["bg_inset"],
        font=dict(color=TOKENS["text_muted"], family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=42, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TOKENS["text_primary"])),
        xaxis=dict(gridcolor=TOKENS["border_subtle"], zerolinecolor=TOKENS["border_subtle"]),
        yaxis=dict(gridcolor=TOKENS["border_subtle"], zerolinecolor=TOKENS["border_subtle"]),
    )
    return fig


# ---------------------------------------------------------------------------
# Vérification API & Header global
# ---------------------------------------------------------------------------
api_ok = False
model_version = "@champion"
ref_latency = 10.3
model_info = {}

try:
    health = call_api("GET", "/health")
    api_ok = health.get("status") == "ok"
    model_version = health.get("model_version", "@champion")
    model_info = call_api("GET", "/model-info")
    ref_latency = model_info.get("reference_metrics", {}).get("latency_p50_ms", 1.34)
except Exception:
    pass

render_header(api_ok, model_version, ref_latency)

# ---------------------------------------------------------------------------
# Sidebar Navigation (fidèle au composant Figma `Sidebar Navigation`)
# ---------------------------------------------------------------------------
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Navigation",
    [
        "Live Inference & XAI",
        "Benchmarks & Optuna",
        "Drift & Monitoring",
        "Model Card & System",
    ],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")


# ===========================================================================
# PAGE 1 : LIVE INFERENCE & XAI
# ===========================================================================
if page == "Live Inference & XAI":
    st.sidebar.markdown("#### 1. Entrées & Modalités")
    st.sidebar.caption(
        "Sélectionnez une fenêtre NuScenes et activez/désactivez les modalités pour tester la robustesse."
    )

    sens_path = "data/processed/sens.npy"
    fut_path = "data/processed/fut.npy"
    if os.path.exists(sens_path) and os.path.exists(fut_path):
        sens_all = np.load(sens_path).astype(np.float32)
        fut_all = np.load(fut_path).astype(np.float32)
        idx = st.sidebar.slider("Échantillon NuScenes", 0, len(sens_all) - 1, 0)
        raw_sensor = sens_all[idx]
        raw_traj = sens_all[idx, :, :2]
        y_true = fut_all[idx]
    else:
        st.sidebar.warning("Mode synthétique (data/processed absent)")
        idx = 0
        raw_sensor = np.random.randn(20, 7).astype(np.float32)
        raw_traj = raw_sensor[:, :2]
        y_true = None

    use_sensor = st.sidebar.toggle("Modalité Sensor (20x7 CAN-bus)", value=True)
    use_traj = st.sidebar.toggle("Modalité Trajectory (20x2 XY)", value=True)

    if not api_ok:
        st.error(f"API FastAPI inaccessible sur `{API_URL}`. Lancez `uvicorn src.api.app:app --port 8000`.")
        st.stop()

    if not use_sensor and not use_traj:
        st.warning("Activez au moins une modalité dans la barre latérale.")
        st.stop()

    payload = {
        "sensor": raw_sensor.tolist() if use_sensor else None,
        "trajectory": raw_traj.tolist() if use_traj else None,
    }

    st.sidebar.button("Lancer POST /predict & /explain", type="primary", use_container_width=True)

    pred_res = call_api("POST", "/predict", payload)

    # 4 KPI Cards (identiques au layout Figma)
    k1, k2, k3, k4 = st.columns(4)
    conf = pred_res["confidence"]
    conf_color = TOKENS["status_success"] if conf >= 0.85 else TOKENS["status_warning"]
    with k1:
        render_kpi_card("Confiance", f"{conf:.2f} ({'Multimodal' if len(pred_res['modalities_used'])==2 else 'Dégradé'})", conf_color)
    with k2:
        render_kpi_card("Modalités utilisées", ", ".join(pred_res["modalities_used"]), TOKENS["accent_sky"])
    with k3:
        render_kpi_card("Latence API", f"{pred_res['latency_ms']:.2f} ms", TOKENS["status_warning"])
    with k4:
        render_kpi_card("Version", pred_res["model_version"].split(":")[-1], TOKENS["text_primary"])

    # 2 Graphiques côte à côte (Trajectory Chart Card + XAI Card)
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="mf-card">', unsafe_allow_html=True)
        pred_arr = np.array(pred_res["prediction"])
        fig = go.Figure()
        if use_traj:
            fig.add_trace(go.Scatter(
                x=raw_traj[:, 0], y=raw_traj[:, 1],
                mode="lines+markers", name="Historique (2 s)",
                line=dict(color=TOKENS["text_muted"], dash="dash"),
                marker=dict(size=5),
            ))
        if y_true is not None:
            fig.add_trace(go.Scatter(
                x=y_true[:, 0], y=y_true[:, 1],
                mode="lines+markers", name="Réel (3 s)",
                line=dict(color=TOKENS["status_success"], width=3),
                marker=dict(size=5),
            ))
        fig.add_trace(go.Scatter(
            x=pred_arr[:, 0], y=pred_arr[:, 1],
            mode="lines+markers", name="Prédit (Cross-Attention)",
            line=dict(color=TOKENS["accent_sky"], width=3),
            marker=dict(size=6, symbol="diamond"),
        ))
        _plotly_dark_layout(fig, f"2. Trajectoire prédite (3 s / 30 pas) — Fenêtre #{idx}")
        fig.update_xaxes(title_text="x (m)")
        fig.update_yaxes(title_text="y (m)", scaleanchor="x", scaleratio=1)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="mf-card">', unsafe_allow_html=True)
        st.markdown("#### 3. Explicabilité XAI (POST /explain)")
        st.caption("Contribution Shapley des modalités & Integrated Gradients par capteur")
        try:
            exp_res = call_api("POST", "/explain", payload)
            shap = exp_res["modality_shapley"]
            sc1, sc2 = st.columns(2)
            sc1.metric("Shapley Sensor", f"{shap.get('sensor', 0.0):.3f}")
            sc2.metric("Shapley Trajectory", f"{shap.get('trajectory', 0.0):.3f}")
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            render_xai_bars(exp_res["sensor_channel_importance"])
        except Exception as exc:
            st.warning(f"Explication indisponible : {exc}")
        st.markdown("</div>", unsafe_allow_html=True)


# ===========================================================================
# PAGE 2 : BENCHMARKS & OPTUNA
# ===========================================================================
elif page == "Benchmarks & Optuna":
    rigorous = load_json_report("reports/eval_rigorous.json")
    optuna_res = load_json_report("reports/optuna_results.json")
    ablation = load_json_report("reports/ablation_results.json")

    if rigorous and optuna_res:
        rows = []
        for m_name in ["unimodal_sensor", "unimodal_traj", "concat", "fusion"]:
            bef = rigorous["summary"][m_name]
            aft = optuna_res["models"][m_name]["test_eval"]
            ci = aft["ade_ci95"]
            rows.append({
                "Modèle": m_name,
                "ADE Avant Optuna (m)": round(bef["ade"]["mean"], 4),
                "ADE Après Optuna (m)": round(aft["ade_mean"], 4),
                "Écart-type": round(aft["ade_std"], 4),
                "IC 95 % Bootstrap": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                "FDE Après (m)": round(aft["fde_mean"], 4),
            })
        df_cmp = pd.DataFrame(rows)

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Avant Optuna", x=df_cmp["Modèle"], y=df_cmp["ADE Avant Optuna (m)"], marker_color=TOKENS["text_muted"]))
            fig.add_trace(go.Bar(name="Après Optuna", x=df_cmp["Modèle"], y=df_cmp["ADE Après Optuna (m)"], marker_color=TOKENS["accent_sky"]))
            fig.update_layout(barmode="group")
            _plotly_dark_layout(fig, "Impact de l'optimisation Optuna (ADE Test sur 5 graines)")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            if ablation:
                vars_d = ablation["variants"]
                v_names = list(vars_d.keys())[::-1]
                v_means = [vars_d[k]["ade_mean"] for k in v_names]
                v_stds = [vars_d[k]["ade_std"] for k in v_names]
                fig_ab = go.Figure(go.Bar(
                    x=v_means, y=v_names, orientation="h",
                    error_x=dict(type="data", array=v_stds, color=TOKENS["text_muted"]),
                    marker_color=[TOKENS["status_success"] if n.startswith("Modèle complet") else TOKENS["accent_indigo"] for n in v_names],
                ))
                _plotly_dark_layout(fig_ab, "Étude d'ablation (5 graines)")
                st.plotly_chart(fig_ab, use_container_width=True)

        st.markdown("#### Tableau comparatif complet (5 graines)")
        render_styled_table(df_cmp)
    else:
        st.info("Exécutez `python -m src.eval_rigorous` et `python -m src.optimize` pour afficher les benchmarks.")


# ===========================================================================
# PAGE 3 : DRIFT & MONITORING
# ===========================================================================
elif page == "Drift & Monitoring":
    drift = load_json_report("reports/drift_report.json")
    if drift:
        phases = drift["phases"]
        p_names = [p["phase"] for p in phases]
        vx_w = [p["feature_drift"]["vx_mean"]["wasserstein"] for p in phases]
        miss = [p["missing_traj_rate"] * 100 for p in phases]
        alerts = [p["alert_triggered"] for p in phases]

        c1, c2 = st.columns(2)
        with c1:
            fig_w = go.Figure(go.Bar(
                x=p_names, y=vx_w,
                marker_color=[TOKENS["status_danger"] if a else TOKENS["status_success"] for a in alerts],
            ))
            _plotly_dark_layout(fig_w, "Dérive des données : Distance de Wasserstein (vx)")
            st.plotly_chart(fig_w, use_container_width=True)

        with c2:
            fig_m = go.Figure()
            fig_m.add_trace(go.Scatter(x=p_names, y=miss, mode="lines+markers", name="Modalités manquantes (%)", line=dict(color=TOKENS["status_warning"], width=3)))
            fig_m.add_hline(y=drift["thresholds"]["missing_rate"] * 100, line_dash="dash", line_color=TOKENS["status_danger"], annotation_text="Seuil d'alerte (25 %)")
            _plotly_dark_layout(fig_m, "Taux de modalités manquantes & Seuil d'alerte")
            st.plotly_chart(fig_m, use_container_width=True)

        df_drift = pd.DataFrame([
            {
                "Phase": p["phase"],
                "Canaux en dérive (KS p<0.05)": f"{p['drifted_features_count']} / 4",
                "Distance Wasserstein (vx)": p["feature_drift"]["vx_mean"]["wasserstein"],
                "Taux modalité absente": f"{p['missing_traj_rate']:.0%}",
                "Alerte déclenchée": "🚨 OUI" if p["alert_triggered"] else "✅ NON",
            }
            for p in phases
        ])
        render_styled_table(df_drift)

    retrain = load_json_report("reports/retrain_report.json")
    if retrain:
        st.markdown("#### Boucle de réentraînement (Champion vs Challenger)")
        r1, r2, r3 = st.columns(3)
        r1.metric("Champion initial", f"v{retrain['champion_version']} — ADE {retrain['champion_metrics']['ade']:.4f} m")
        r2.metric("Challenger candidat", f"ADE {retrain['challenger_metrics']['ade']:.4f} m")
        r3.metric("Décision registre MLflow", f"Promu @champion v{retrain['new_champion_version']}" if retrain["promoted"] else "Conservé")


# ===========================================================================
# PAGE 4 : MODEL CARD & SYSTEM
# ===========================================================================
elif page == "Model Card & System":
    final_sel = load_json_report("reports/final_selection.json")
    if final_sel:
        st.markdown("#### Benchmark Latence CPU & Taille (Tâche 5-F)")
        df_sys = pd.DataFrame([
            {
                "Modèle": name,
                "ADE (m)": round(info["ade_mean"], 4),
                "Latence p50 (ms)": round(info["latency_p50_ms"], 3),
                "Latence p95 (ms)": round(info["latency_p95_ms"], 3),
                "Taille (MB)": info["size_mb"],
                "Paramètres": info["n_params"],
            }
            for name, info in final_sel["comparison"].items()
        ])
        render_styled_table(df_sys)

    mc = load_text_file("docs/model_card.md")
    if mc:
        with st.expander("Model Card complète (docs/model_card.md)", expanded=True):
            st.markdown(mc)
