"""
app.py
------
Premium Streamlit front-end for the Multi-Label Disease Prediction
and Remedy Recommendation System.
"""

import streamlit as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
from predict import DiseasePredictor
from remedy_engine import get_remedy
from utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger("app")

# ------------------------------------------------------------------ #
#  Page configuration                                                  #
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="AI Disease Predictor",
    layout="wide",
    page_icon="🧬",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------------ #
#  Premium CSS Styling                                                 #
# ------------------------------------------------------------------ #
st.markdown("""
<style>
    /* ===== Import Google Font ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ===== Animations ===== */
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes float1 {
        0%, 100% { transform: translate(0, 0) scale(1); }
        33%      { transform: translate(30px, -40px) scale(1.05); }
        66%      { transform: translate(-20px, 20px) scale(0.95); }
    }
    @keyframes float2 {
        0%, 100% { transform: translate(0, 0) scale(1); }
        33%      { transform: translate(-40px, 30px) scale(1.08); }
        66%      { transform: translate(25px, -15px) scale(0.92); }
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ===== Light Gradient Background ===== */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8ecf1 25%, #f0e6fa 50%, #e6f0fa 75%, #f5f7fa 100%);
        background-size: 400% 400%;
        animation: gradientShift 20s ease infinite;
        position: relative;
        overflow: hidden;
    }
    /* Soft floating pastel orbs */
    .main::before {
        content: '';
        position: fixed;
        top: 5%;
        left: -8%;
        width: 500px;
        height: 500px;
        background: radial-gradient(circle, rgba(167,139,250,0.12) 0%, transparent 70%);
        border-radius: 50%;
        animation: float1 14s ease-in-out infinite;
        pointer-events: none;
    }
    .main::after {
        content: '';
        position: fixed;
        bottom: 0%;
        right: -10%;
        width: 450px;
        height: 450px;
        background: radial-gradient(circle, rgba(99,179,237,0.10) 0%, transparent 70%);
        border-radius: 50%;
        animation: float2 16s ease-in-out infinite;
        pointer-events: none;
    }
    .block-container {
        padding-top: 2rem;
    }

    /* ===== Sidebar ===== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9fc 0%, #eef1f8 100%);
        border-right: 1px solid #e2e8f0;
    }

    /* ===== Title ===== */
    .app-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #4338ca !important;
        letter-spacing: -0.5px;
        margin-bottom: 4px;
        line-height: 1.3;
    }
    .app-subtitle {
        font-size: 1rem;
        color: #64748b !important;
        margin-bottom: 28px;
        font-weight: 400;
    }

    /* ===== Disease Cards ===== */
    .disease-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 28px 24px;
        border-radius: 18px;
        margin-bottom: 16px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
        box-shadow: 0 4px 16px rgba(0,0,0,0.04);
    }
    .disease-card::after {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        border-radius: 18px 18px 0 0;
    }
    .disease-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 16px 40px rgba(99,102,241,0.12);
        border-color: #c7d2fe;
    }
    .card-gold::after   { background: linear-gradient(90deg, #f59e0b, #f97316); }
    .card-silver::after { background: linear-gradient(90deg, #818cf8, #6366f1); }
    .card-bronze::after { background: linear-gradient(90deg, #34d399, #10b981); }

    .disease-name {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 6px;
    }
    .disease-rank {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-weight: 600;
        margin-bottom: 14px;
    }
    .rank-1 { color: #f97316; }
    .rank-2 { color: #6366f1; }
    .rank-3 { color: #10b981; }

    .confidence-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #6366f1;
        margin: 8px 0;
    }
    .confidence-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 500;
    }

    /* ===== Severity Badges ===== */
    .severity-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 30px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-top: 6px;
    }
    .sev-High     { background: #fef2f2; color: #dc2626; border: 1px solid #fecaca; }
    .sev-Moderate { background: #fffbeb; color: #d97706; border: 1px solid #fde68a; }
    .sev-Low      { background: #f0fdf4; color: #16a34a; border: 1px solid #bbf7d0; }
    .sev-Unknown  { background: #f8fafc; color: #64748b; border: 1px solid #e2e8f0; }

    /* ===== Section Headers ===== */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1e293b;
        margin: 36px 0 16px 0;
        padding-bottom: 10px;
        border-bottom: 2px solid #e0e7ff;
    }
    .section-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-bottom: 20px;
    }

    /* ===== Remedy Panel ===== */
    .remedy-panel {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 22px;
        margin-top: 10px;
    }
    .remedy-panel h4 {
        color: #6366f1;
        font-weight: 600;
        font-size: 0.95rem;
        margin: 14px 0 6px 0;
    }
    .remedy-panel h4:first-child { margin-top: 0; }
    .remedy-panel li, .remedy-panel p {
        color: #475569;
        font-size: 0.88rem;
        line-height: 1.7;
    }

    /* ===== Emergency Banner ===== */
    .emergency-banner {
        background: linear-gradient(135deg, #fef2f2 0%, #fff1f2 100%);
        border: 1px solid #fecaca;
        border-radius: 14px;
        padding: 24px;
        margin-top: 30px;
    }
    .emergency-title {
        color: #dc2626;
        font-weight: 700;
        font-size: 1.1rem;
        margin-bottom: 12px;
    }
    .emergency-item {
        color: #991b1b;
        font-size: 0.9rem;
        padding: 4px 0;
    }

    /* ===== Info Cards Row ===== */
    .info-pill {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    }
    .info-pill-number {
        font-size: 1.8rem;
        font-weight: 800;
        color: #6366f1;
    }
    .info-pill-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    /* ===== Global text visibility ===== */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
    .stText, [data-testid="stText"],
    .element-container, label, .stSelectbox label,
    [data-testid="stWidgetLabel"] {
        color: #1e293b !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #1e293b !important;
    }
    .stExpander { border-color: #e2e8f0 !important; }
    .stExpander summary span { color: #334155 !important; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ #
#  Load model (cached)                                                 #
# ------------------------------------------------------------------ #
@st.cache_resource
def load_predictor():
    if not os.path.exists('models/clf_model.joblib'):
        return None
    return DiseasePredictor()

predictor = load_predictor()

if predictor is None:
    st.error("⚠️ Trained model not found!  Run `python train_model.py` first.")
    st.stop()

# ------------------------------------------------------------------ #
#  Title                                                               #
# ------------------------------------------------------------------ #
st.title("🧬 Disease Prediction & Remedy Engine")
st.markdown("##### AI-powered multi-label diagnosis using XGBoost with SHAP explainability")

# ------------------------------------------------------------------ #
#  Stats row                                                           #
# ------------------------------------------------------------------ #
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class="info-pill">
        <div class="info-pill-number">{len(predictor.known_symptoms)}</div>
        <div class="info-pill-label">Symptoms Tracked</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="info-pill">
        <div class="info-pill-number">{len(predictor.known_diseases)}</div>
        <div class="info-pill-label">Diseases Covered</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown("""<div class="info-pill">
        <div class="info-pill-number">SHAP</div>
        <div class="info-pill-label">Explainability</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown("""<div class="info-pill">
        <div class="info-pill-number">XGB</div>
        <div class="info-pill-label">Algorithm</div>
    </div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ #
#  Sidebar inputs                                                      #
# ------------------------------------------------------------------ #
st.sidebar.markdown("## 🔍 Symptom Selector")
st.sidebar.markdown("---")
all_symptoms = sorted(predictor.known_symptoms)
selected_symptoms = st.sidebar.multiselect(
    "Choose your symptoms:",
    all_symptoms,
    help="Select at least 2 symptoms for reliable diagnosis."
)

st.sidebar.markdown("")
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold", 0, 100, 15, 5,
    help="Hide predictions below this probability."
) / 100.0

st.sidebar.markdown("---")
col_a, col_b = st.sidebar.columns(2)
with col_a:
    predict_clicked = st.button("🩺 Predict", type="primary", use_container_width=True)
with col_b:
    if st.button("🔄 Reset", use_container_width=True):
        st.rerun()

# ------------------------------------------------------------------ #
#  Prediction                                                          #
# ------------------------------------------------------------------ #
if predict_clicked:
    if len(selected_symptoms) < 2:
        st.warning("⚠️ Select **at least 2 symptoms** for a reliable prediction.")
        st.stop()

    with st.spinner("🧠 Analyzing symptoms with XGBoost…"):
        probs, valid_symp, unknown = predictor.predict(selected_symptoms)

    if unknown:
        st.info(f"ℹ️ Unrecognised symptoms skipped: **{', '.join(unknown)}**")

    if probs is None or not valid_symp:
        st.error("No valid symptoms matched. Please choose from the dropdown.")
        st.stop()

    filtered = {k: v for k, v in probs.items() if v >= confidence_threshold}
    ranked = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:3]

    if not ranked:
        st.warning(
            f"No conditions found above **{confidence_threshold*100:.0f}%** confidence. "
            "Try lowering the threshold or adding more symptoms."
        )
        st.info("💡 If symptoms persist, consult a healthcare professional.")
        st.stop()

    # ---------- Top-3 disease cards ---------- #
    st.markdown('<div class="section-header">🏥 Top Predicted Conditions</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Ranked by prediction confidence from the XGBoost multi-output model.</div>', unsafe_allow_html=True)

    rank_labels = ["MOST LIKELY", "2ND PROBABLE", "3RD PROBABLE"]
    rank_classes = ["card-gold", "card-silver", "card-bronze"]
    rank_css = ["rank-1", "rank-2", "rank-3"]

    cols = st.columns(len(ranked))
    for idx, (disease, prob) in enumerate(ranked):
        with cols[idx]:
            remedy_info = get_remedy(disease)
            sev = remedy_info['severity']
            st.markdown(f"""
            <div class="disease-card {rank_classes[idx]}">
                <div class="disease-rank {rank_css[idx]}">{rank_labels[idx]}</div>
                <div class="disease-name">{disease}</div>
                <div class="confidence-label">Confidence</div>
                <div class="confidence-value">{prob*100:.1f}%</div>
                <span class="severity-badge sev-{sev}">● {sev} Severity</span>
            </div>
            """, unsafe_allow_html=True)

            # Remedy details in expander
            with st.expander(f"📋 View Remedies & Advice"):
                st.markdown(f"""<div class="remedy-panel">
                    <h4>🩺 Remedies</h4>
                    <ul>{''.join(f'<li>{r}</li>' for r in remedy_info['remedies'])}</ul>
                    <h4>⚠️ Precautions</h4>
                    <ul>{''.join(f'<li>{p}</li>' for p in remedy_info['precautions'])}</ul>
                    <h4>🍲 Dietary Guidance</h4>
                    <p>{', '.join(remedy_info['diet'])}</p>
                    <h4>💧 Hydration</h4>
                    <p>{remedy_info['hydration']}</p>
                    <h4>⏱️ Consultation Urgency</h4>
                    <p>{remedy_info['urgency']}</p>
                </div>""", unsafe_allow_html=True)

    # ---------- SHAP explanation ---------- #
    st.markdown('<div class="section-header">🧠 SHAP Explainability Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Which symptoms drove the primary diagnosis? Red = increases probability, Blue = decreases it.</div>', unsafe_allow_html=True)

    top_disease = ranked[0][0]
    explainer, shap_vals, feat_names = predictor.get_shap_values(valid_symp, top_disease)

    if shap_vals is not None and feat_names is not None:
        top_n = min(10, len(shap_vals))
        indices = np.argsort(np.abs(shap_vals))[::-1][:top_n]
        features = feat_names[indices]
        values = shap_vals[indices]

        fig, ax = plt.subplots(figsize=(9, max(3, top_n * 0.45)))
        fig.patch.set_facecolor('#f8fafc')
        ax.set_facecolor('#f8fafc')

        colors = ['#dc2626' if v > 0 else '#6366f1' for v in values]
        bars = ax.barh(range(len(features)), values[::-1], color=colors[::-1],
                       height=0.6, edgecolor='none')
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features[::-1], fontsize=11, fontweight=500, color='#334155')
        ax.set_xlabel("SHAP Value (Impact on Prediction)", fontsize=11,
                       color='#64748b', labelpad=10)
        ax.set_title(f"Symptom Contributions → {top_disease}",
                     fontsize=14, fontweight=700, color='#1e293b', pad=15)
        ax.tick_params(axis='x', colors='#94a3b8')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#e2e8f0')
        ax.spines['left'].set_color('#e2e8f0')
        ax.axvline(0, color='#cbd5e1', linewidth=0.8, linestyle='--')
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("SHAP analysis is not available for this prediction.")

    # ---------- Emergency warnings ---------- #
    top_remedy = get_remedy(ranked[0][0])
    if top_remedy['severity'] in ('High', 'Moderate'):
        signs_html = ''.join(
            f'<div class="emergency-item">⛑️ {s}</div>' for s in top_remedy['emergency_signs']
        )
        st.markdown(f"""
        <div class="emergency-banner">
            <div class="emergency-title">🚨 Emergency Warning Signs — Seek Immediate Medical Care</div>
            {signs_html}
        </div>
        """, unsafe_allow_html=True)

elif not predict_clicked:
    # Show a placeholder when no prediction is active
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px;">
        <div style="font-size: 4rem; margin-bottom: 16px;">🩺</div>
        <div style="font-size: 1.3rem; font-weight: 600; color: #475569;">
            Select symptoms from the sidebar and click Predict
        </div>
        <div style="font-size: 0.9rem; color: #94a3b8; margin-top: 8px;">
            The AI engine will analyze your symptoms and provide ranked diagnoses with explanations.
        </div>
    </div>
    """, unsafe_allow_html=True)
