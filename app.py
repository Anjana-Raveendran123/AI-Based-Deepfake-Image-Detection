import json
import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(
    page_title="AI Deepfake Image Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Custom Colorful Glassmorphism CSS ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    /* Vibrant dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1744 45%, #2b1d52 100%);
        color: #f8fafc;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #141132 0%, #1f1949 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.12);
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.28), rgba(6, 182, 212, 0.22), rgba(236, 72, 153, 0.22));
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 20px;
        padding: 28px 32px;
        margin-bottom: 24px;
        text-align: center;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(12px);
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00f5d4, #00bbf9, #a855f7, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
    }

    .hero-sub {
        color: #cbd5e1;
        font-size: 1.05rem;
        margin: 0;
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 18px;
        padding: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(10px);
        margin-bottom: 16px;
    }

    /* Result Banners */
    .result-real {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(6, 182, 212, 0.25));
        border: 2px solid #10b981;
        border-radius: 18px;
        padding: 22px;
        text-align: center;
        box-shadow: 0 0 25px rgba(16, 185, 129, 0.25);
    }

    .result-fake {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.28), rgba(249, 115, 22, 0.22));
        border: 2px solid #f43f5e;
        border-radius: 18px;
        padding: 22px;
        text-align: center;
        box-shadow: 0 0 25px rgba(244, 63, 94, 0.25);
    }

    .result-label {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0;
    }

    .prob-row {
        display: flex;
        justify-content: space-between;
        margin-top: 12px;
        font-weight: 600;
        font-size: 0.95rem;
        color: #e2e8f0;
    }

    /* Custom Gradient Button */
    div.stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #06b6d4, #8b5cf6, #ec4899);
        color: #ffffff;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.7rem 1.2rem;
        border: none;
        border-radius: 12px;
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.45);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 26px rgba(236, 72, 153, 0.55);
        color: #ffffff;
    }

    /* File Uploader */
    section[data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.05);
        border: 2px dashed rgba(0, 245, 212, 0.45);
        border-radius: 16px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "deepfake_detector.keras")
CLASS_PATH = os.path.join(BASE_DIR, "model", "classes.json")


# ---------- Helper Functions ----------
@st.cache_resource
def load_model(path: str):
    return tf.keras.models.load_model(path)


@st.cache_data
def load_classes(path: str):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        return [str(c) for c in raw]
    if isinstance(raw, dict):
        # Handles {"fake": 0, "real": 1} or {"0": "fake", "1": "real"}
        if all(isinstance(v, int) for v in raw.values()):
            return [k for k, _ in sorted(raw.items(), key=lambda item: item[1])]
        return [str(v) for _, v in sorted(raw.items(), key=lambda item: int(item[0]))]
    raise ValueError("Unsupported classes.json format. Expected a list or dictionary.")


def has_rescaling_layer(model) -> bool:
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Rescaling) or "rescaling" in layer.__class__.__name__.lower():
            return True
        if hasattr(layer, "layers") and has_rescaling_layer(layer):
            return True
    return False


def get_target_size(model) -> tuple[int, int]:
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    if shape and len(shape) >= 3 and shape[1] and shape[2]:
        return (int(shape[2]), int(shape[1]))  # PIL expects (width, height)
    return (128, 128)


def predict_image(model, class_names, image: Image.Image, norm_mode: str):
    target_size = get_target_size(model)
    resample_filter = getattr(Image, "Resampling", Image).LANCZOS
    resized = image.resize(target_size, resample_filter)

    arr = np.array(resized, dtype=np.float32)

    if norm_mode == "Normalize to [0, 1]":
        arr = arr / 255.0
    elif norm_mode == "Auto-detect" and not has_rescaling_layer(model):
        arr = arr / 255.0

    arr = np.expand_dims(arr, axis=0)
    raw_pred = model.predict(arr, verbose=0)
    probs = np.squeeze(raw_pred)

    if probs.ndim == 0:
        p1 = float(np.clip(probs, 0.0, 1.0))
        p0 = 1.0 - p1
        class_probs = [p0, p1]
    else:
        class_probs = [float(np.clip(p, 0.0, 1.0)) for p in probs]

    pred_idx = int(np.argmax(class_probs))
    pred_label = class_names[pred_idx] if pred_idx < len(class_names) else f"Class {pred_idx}"
    confidence = float(np.clip(class_probs[pred_idx], 0.0, 1.0))
    return pred_label, confidence, class_probs


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## ⚙️ Model & Settings")
    model_exists = os.path.exists(MODEL_PATH)
    class_exists = os.path.exists(CLASS_PATH)

    st.write(f"**Model File:** {'🟢 Found' if model_exists else '🔴 Missing'}")
    st.write(f"**Classes File:** {'🟢 Found' if class_exists else '🔴 Missing'}")

    norm_mode = st.selectbox(
        "Pixel Normalization",
        ["Auto-detect", "Normalize to [0, 1]", "Keep [0, 255]"],
        help="Auto-detect skips dividing by 255 if your Keras model already includes a Rescaling layer.",
    )

    st.divider()
    st.markdown("### 💡 Tips for Best Results")
    st.caption(
        "• Use clear, front-facing photos.\n"
        "• Avoid heavily cropped or low-res screenshots.\n"
        "• Confidence indicates model probability, not absolute proof."
    )

# ---------- Hero Header ----------
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🔍 AI Deepfake Image Detector</div>
        <p class="hero-sub">CNN-Powered Face Authenticity Analyzer • Upload an image to inspect whether it is REAL or FAKE</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Upload Section ----------
uploaded_file = st.file_uploader(
    "📤 Drag & drop or browse a face image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    key="deepfake_uploader",
)

if uploaded_file is not None:
    try:
        raw_image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(raw_image).convert("RGB")
    except Exception as e:
        st.error(f"Could not read the uploaded image: {e}")
        st.stop()

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 🖼️ Uploaded Face Image")
        st.image(image, use_container_width=True)
        st.caption(f"Resolution: {image.width} × {image.height} px • Format: {uploaded_file.type}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 🧪 Authenticity Analysis")

        analyze_clicked = st.button("✨ Detect Deepfake", key="detect_btn")

        if analyze_clicked:
            if not model_exists:
                st.error(f"Trained model not found at `{MODEL_PATH}`. Train the model first.")
            elif not class_exists:
                st.error(f"Class names file not found at `{CLASS_PATH}`. Train the model again.")
            else:
                try:
                    with st.spinner("Scanning facial features with CNN..."):
                        model = load_model(MODEL_PATH)
                        class_names = load_classes(CLASS_PATH)
                        predicted_class, confidence, class_probs = predict_image(
                            model, class_names, image, norm_mode
                        )

                    is_real = predicted_class.strip().lower() == "real"
                    if is_real:
                        st.markdown(
                            """
                            <div class="result-real">
                                <p class="result-label">✅ REAL IMAGE</p>
                                <p style="margin:4px 0 0 0; color:#d1fae5;">Predicted as authentic</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            """
                            <div class="result-fake">
                                <p class="result-label">⚠️ FAKE IMAGE</p>
                                <p style="margin:4px 0 0 0; color:#ffe4e6;">Potential AI manipulation detected</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.write("")
                    st.metric("🎯 Prediction Confidence", f"{confidence * 100:.2f}%")
                    st.progress(confidence)

                    # Class probability breakdown
                    st.markdown("##### 📊 Class Probabilities")
                    for idx, name in enumerate(class_names):
                        if idx < len(class_probs):
                            prob = class_probs[idx]
                            st.markdown(
                                f'<div class="prob-row"><span>{name.upper()}</span><span>{prob * 100:.2f}%</span></div>',
                                unsafe_allow_html=True,
                            )
                            st.progress(float(np.clip(prob, 0.0, 1.0)))

                    st.info(
                        "Confidence is the model's estimated probability, "
                        "not definitive proof that an image is authentic or manipulated."
                    )
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
        else:
            st.markdown(
                """
                <div style="text-align:center; padding: 40px 16px; color: #94a3b8;">
                    <p style="font-size: 2.2rem; margin-bottom: 8px;">🤖</p>
                    <p>Click <b>Detect Deepfake</b> above to run the CNN model on this image.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)
else:
    st.markdown(
        """
        <div class="glass-card" style="text-align:center; padding: 36px;">
            <p style="font-size: 2.5rem; margin-bottom: 8px;">📸</p>
            <h4 style="margin-bottom: 6px; color: #e2e8f0;">Ready to Analyze</h4>
            <p style="color: #94a3b8; margin: 0;">Upload a JPG or PNG face image above to get started.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )