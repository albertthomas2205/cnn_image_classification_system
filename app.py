"""
app.py
──────
Streamlit UI for CNN Image Classification.

Run:
    streamlit run app.py
"""

import json
import os
import subprocess
import sys

import numpy as np
import streamlit as st
from PIL import Image


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def _ensure_streamlit_context() -> None:
    """
    If the script is executed directly (bare mode), relaunch it via
    `streamlit run` to avoid ScriptRunContext warnings.
    """
    if _running_in_streamlit():
        return

    script_path = os.path.abspath(__file__)
    cmd = [sys.executable, "-m", "streamlit", "run", script_path]
    if len(sys.argv) > 1:
        cmd += ["--", *sys.argv[1:]]
    subprocess.run(cmd, check=False)
    sys.exit(0)


_ensure_streamlit_context()

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CNN Image Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background: #F4F6FA; }

    /* Card style */
    .card {
        background: white;
        border-radius: 14px;
        padding: 24px 28px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        margin-bottom: 18px;
    }

    /* Result box */
    .result-box {
        background: linear-gradient(135deg, #0D2137, #1A3A5C);
        border-radius: 14px;
        padding: 28px;
        text-align: center;
        color: white;
        margin: 10px 0;
    }
    .result-class {
        font-size: 2.4rem;
        font-weight: 800;
        color: #4EA8DE;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    .result-conf {
        font-size: 1.3rem;
        color: #0ED2A3;
        margin-top: 6px;
    }

    /* Top-3 row */
    .top3-item {
        background: #EBF4FF;
        border-left: 4px solid #1F6FEB;
        border-radius: 8px;
        padding: 10px 16px;
        margin: 6px 0;
        font-weight: 600;
        color: #0D2137;
    }

    /* Sidebar metric */
    .metric-row {
        display: flex;
        justify-content: space-between;
        padding: 5px 0;
        border-bottom: 1px solid #EEF2F8;
        font-size: 0.9rem;
    }
    .metric-label { color: #6B7280; }
    .metric-val   { color: #1F6FEB; font-weight: 700; }

    /* Upload zone */
    [data-testid="stFileUploader"] {
        border: 2px dashed #1F6FEB;
        border-radius: 12px;
        padding: 10px;
    }

    h1, h2, h3 { color: #0D2137; }
    .stButton > button {
        background: linear-gradient(135deg, #1F6FEB, #0D2137);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 36px;
        font-size: 1.05rem;
        font-weight: 700;
        width: 100%;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.88; }
</style>
""", unsafe_allow_html=True)


# ── Cached model loader ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_pipeline():
    """Load prediction pipeline once and cache it."""
    from src.pipeline.prediction_pipeline import PredictionPipeline
    return PredictionPipeline()


@st.cache_data
def load_metrics():
    """Load evaluation metrics if available."""
    path = "artifacts/evaluation/metrics.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 CNN Classifier")
    st.markdown("---")

    st.markdown("### ⚙️ Model Info")

    # Config info
    try:
        from src.utils.common import load_config
        cfg = load_config()
        backbone = cfg.model.backbone
        img_size = cfg.data.image_size
        classes  = cfg.data.classes
        n_cls    = cfg.model.num_classes
    except Exception:
        backbone = "MobileNetV2"
        img_size = [224, 224]
        classes  = ["bike","cars","cats","dogs","flowers","horses","human"]
        n_cls    = 7

    rows = [
        ("Backbone",   backbone),
        ("Input Size", f"{img_size[0]}×{img_size[1]}"),
        ("Classes",    str(n_cls)),
        ("Framework",  "PyTorch"),
    ]
    for lbl, val in rows:
        st.markdown(
            f'<div class="metric-row">'
            f'<span class="metric-label">{lbl}</span>'
            f'<span class="metric-val">{val}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 📊 Validation Metrics")
    metrics = load_metrics()
    if metrics:
        m_rows = [
            ("Accuracy",   f"{metrics.get('accuracy', 0)*100:.2f}%"),
            ("Macro F1",   f"{metrics.get('macro_f1', 0)*100:.2f}%"),
            ("Precision",  f"{metrics.get('macro_precision', 0)*100:.2f}%"),
            ("Recall",     f"{metrics.get('macro_recall', 0)*100:.2f}%"),
        ]
        for lbl, val in m_rows:
            st.markdown(
                f'<div class="metric-row">'
                f'<span class="metric-label">{lbl}</span>'
                f'<span class="metric-val">{val}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Train the model first to see metrics.")

    st.markdown("---")
    st.markdown("### 🏷️ Classes")
    for cls in classes:
        st.markdown(f"• `{cls}`")

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.75rem;color:#6B7280;text-align:center;">'
        'CNN Image Classifier · 2025<br>Production ML System'
        '</div>',
        unsafe_allow_html=True,
    )


# ── Main area ──────────────────────────────────────────────────────────────
# st.markdown("# 🧠 CNN Image Classification System")
st.markdown(
    "<h1 style='color: #FFA6A6'>🧠 CNN Image Classification System</h1>",
    unsafe_allow_html=True
)
st.markdown("Upload an image and the model will classify it into one of 7 categories.")
st.markdown("---")

col_upload, col_result = st.columns([1, 1], gap="large")

# ── Left column: Upload + Preview ─────────────────────────────────────────
with col_upload:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📤 Upload Image")

    uploaded_file = st.file_uploader(
        "Drag & drop or browse",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        pil_img = Image.open(uploaded_file).convert("RGB")
        w, h    = pil_img.size

        st.image(pil_img, use_container_width=True, caption=uploaded_file.name)

        st.markdown(
            f'<div style="text-align:center;font-size:0.85rem;color:#6B7280;margin-top:6px;">'
            f'📄 {uploaded_file.name} &nbsp;|&nbsp; '
            f'📐 {w} × {h} px &nbsp;|&nbsp; '
            f'💾 {uploaded_file.size / 1024:.1f} KB'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔍  Classify Image", use_container_width=True)
    else:
        st.markdown(
            '<div style="text-align:center;padding:40px;color:#94A3B8;">'
            '<span style="font-size:3rem;">🖼️</span><br>'
            '<span style="font-size:1rem;">No image uploaded yet</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        predict_btn = False

    st.markdown('</div>', unsafe_allow_html=True)

# ── Right column: Results ──────────────────────────────────────────────────
with col_result:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📊 Prediction Results")

    if uploaded_file and predict_btn:
        with st.spinner("Classifying…"):
            try:
                pipeline = load_pipeline()
                result   = pipeline.predict(pil_img)

                pred_class  = result["predicted_class"]
                confidence  = result["confidence"]
                all_probs   = result["all_probabilities"]
                top3        = result["top3"]

                # ── Main result box ────────────────────────────────────
                emoji_map = {
                    "bike":"🚴", "cars":"🚗", "cats":"🐱",
                    "dogs":"🐶", "flowers":"🌸", "horses":"🐴",
                    "human":"🧍"
                }
                emoji = emoji_map.get(pred_class, "🎯")

                st.markdown(
                    f'<div class="result-box">'
                    f'<div style="font-size:3rem;">{emoji}</div>'
                    f'<div class="result-class">{pred_class}</div>'
                    f'<div class="result-conf">Confidence: {confidence*100:.2f}%</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # ── Confidence progress bar ────────────────────────────
                st.markdown("**Confidence Level**")
                st.progress(float(confidence))
                st.markdown(f"<div style='text-align:right;font-size:0.85rem;color:#1F6FEB;'><b>{confidence*100:.2f}%</b></div>", unsafe_allow_html=True)

                # ── Top-3 predictions ──────────────────────────────────
                st.markdown("**Top 3 Predictions**")
                for rank, (cls, prob) in enumerate(top3, 1):
                    medal = ["🥇","🥈","🥉"][rank-1]
                    st.markdown(
                        f'<div class="top3-item">'
                        f'{medal} {cls.capitalize()}'
                        f'<span style="float:right;color:#1F6FEB;">{prob*100:.2f}%</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # ── Full probability chart ─────────────────────────────
                st.markdown("**All Class Probabilities**")
                chart_data = {cls.capitalize(): round(p * 100, 2) for cls, p in all_probs.items()}
                sorted_data = dict(sorted(chart_data.items(), key=lambda x: x[1], reverse=True))

                import pandas as pd
                chart_df = pd.DataFrame.from_dict(
                    sorted_data, orient="index", columns=["Probability (%)"]
                )
                st.bar_chart(chart_df, height=220)

            except FileNotFoundError as e:
                st.error(f"⚠️ Model not found!\n\n{e}")
            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")

    elif uploaded_file and not predict_btn:
        st.markdown(
            '<div style="text-align:center;padding:50px;color:#94A3B8;">'
            '<span style="font-size:3rem;">👆</span><br>'
            '<span style="font-size:1rem;">Click <b>Classify Image</b> to get prediction</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="text-align:center;padding:50px;color:#94A3B8;">'
            '<span style="font-size:3rem;">🎯</span><br>'
            '<span style="font-size:1rem;">Upload an image to begin</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)


# ── Evaluation artifacts ───────────────────────────────────────────────────
st.markdown("---")
with st.expander("📈 View Training Evaluation Artifacts", expanded=False):
    col1, col2 = st.columns(2)

    with col1:
        cm_path = "artifacts/evaluation/confusion_matrix.png"
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix", use_container_width=True)
        else:
            st.info("Confusion matrix not available. Train the model first.")

    with col2:
        tc_path = "artifacts/evaluation/training_curves.png"
        if os.path.exists(tc_path):
            st.image(tc_path, caption="Training Curves", use_container_width=True)
        else:
            st.info("Training curves not available. Train the model first.")

    report_path = "artifacts/evaluation/classification_report.txt"
    if os.path.exists(report_path):
        with open(report_path) as f:
            report_text = f.read()
        st.markdown("**Classification Report**")
        st.code(report_text, language="text")
