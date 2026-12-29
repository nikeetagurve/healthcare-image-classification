import base64
import gc
from pathlib import Path

import streamlit as st
import torch

st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #e2e8f0;
}
.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(120deg,#14253c,#102d35);
    border: 1px solid #25445a;
    margin-bottom: 25px;
}
.hero h1 {
    font-size: 42px;
    margin-bottom: 8px;
}
.small-label {
    color: #2dd4bf;
    letter-spacing: 2px;
    font-size: 12px;
}
.stButton button {
    background: #14b8a6;
    color: #081820;
    border-radius: 10px;
    font-weight: bold;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <div class="small-label">DEEP LEARNING • MEDICAL IMAGING</div>
    <h1>🧠 NeuroScan AI</h1>
    <h3>Brain MRI Classification</h3>
    <p>Explore brain tumor image classification using
    ResNet50 and Grad-CAM explainability.</p>
    <small>RESEARCH USE ONLY · NOT FOR CLINICAL DIAGNOSIS</small>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Recorded test accuracy", "92.74%")
m2.metric("Model", "ResNet50")
m3.metric("Classes", "3")
m4.metric("Explainability", "Grad-CAM")

@st.cache_resource
def load_predictor():
    from src.modeling.predict import BrainTumorPredictor
    return BrainTumorPredictor()

left, right = st.columns(2, gap="large")

with left:
    st.subheader("01 / Upload MRI image")
    uploaded = st.file_uploader(
        "Select a brain MRI image",
        type=["jpg", "jpeg", "png"],
        max_upload_size=10,
    )

    if uploaded:
        st.image(
            uploaded.getvalue(),
            caption=uploaded.name,
            use_container_width=True,
        )

    analyze = st.button(
        "Analyze MRI →",
        type="primary",
        disabled=uploaded is None,
    )

with right:
    st.subheader("02 / Analysis results")

    if analyze and uploaded:
        try:
            with st.spinner("Loading model and analyzing MRI..."):
                predictor = load_predictor()
                result = predictor.predict(uploaded.getvalue())
                gc.collect()

            st.session_state["neuroscan_result"] = result

        except Exception as error:
            st.error(f"Analysis failed: {error}")

    result = st.session_state.get("neuroscan_result")

    if result:
        confidence = result["confidence"]
        st.success("Research inference completed")
        st.metric(
            "Predicted class",
            result["prediction"],
            f"{confidence * 100:.2f}% confidence",
        )

        st.write("**Class probabilities**")
        for name, probability in result["probabilities"].items():
            st.write(f"{name} — {probability * 100:.2f}%")
            st.progress(float(probability))

        st.write("**Grad-CAM explainability**")
        heatmap = base64.b64decode(result["heatmap"])
        overlay = base64.b64decode(result["overlay"])

        tab1, tab2 = st.tabs(["MRI + Heatmap", "Heatmap"])
        with tab1:
            st.image(overlay, use_container_width=True)
        with tab2:
            st.image(heatmap, use_container_width=True)

        report = (
            "NeuroScan AI — Research Inference Report\n"
            f"Prediction: {result['prediction']}\n"
            f"Confidence: {confidence * 100:.2f}%\n\n"
            + "\n".join(
                f"{name}: {prob * 100:.2f}%"
                for name, prob in result["probabilities"].items()
            )
            + "\n\nResearch use only. Not a medical diagnosis."
        )

        st.download_button(
            "Download research report",
            report,
            file_name="neuroscan_report.txt",
            mime="text/plain",
        )
    else:
        st.info(
            "Awaiting analysis. Upload an MRI image "
            "and select Analyze."
        )

st.divider()
st.subheader("03 / Built with explainable AI")

c1, c2, c3 = st.columns(3)
c1.info("MENINGIOMA")
c2.info("GLIOMA")
c3.info("PITUITARY")

st.caption(
    "Grad-CAM visualizes model attention, not clinical evidence. "
    "Research prototype only — not for diagnostic use."
)
