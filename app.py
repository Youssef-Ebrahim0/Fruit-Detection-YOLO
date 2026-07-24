"""
FruitVision AI - Streamlit Web App for Real-Time Fruit Detection using YOLOv8
Author: Youssef
Run locally with:  streamlit run app.py
"""

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------------
st.set_page_config(
    page_title="FruitVision AI",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------
# PATHS  (adjust if your repo structure is different)
# --------------------------------------------------------------------------------
MODEL_PATH = Path("best.pt")
SAMPLES_DIR = Path("assets/samples")  # put sample_apple.jpg, sample_kiwi.jpg, etc. here

SAMPLE_IMAGES = {
    "🍎 Apple": SAMPLES_DIR / "sample_apple.jpg",
    "🥝 Kiwi": SAMPLES_DIR / "sample_kiwi.jpg",
    "🍊 Orange": SAMPLES_DIR / "sample_orange.jpg",
    "🍉 Watermelon": SAMPLES_DIR / "sample_watermelon.jpg",
}

# --------------------------------------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main { background-color: #fafafa; }

    .app-header {
        text-align: center;
        padding: 1.6rem 1rem 1.2rem 1rem;
        background: linear-gradient(135deg, #ff6b6b 0%, #ffa751 100%);
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }
    .app-header h1 {
        font-size: 2.4rem;
        margin-bottom: 0.2rem;
    }
    .app-header p {
        font-size: 1.05rem;
        opacity: 0.95;
        margin: 0;
    }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid #eee;
    }
    .metric-card h2 {
        margin: 0;
        font-size: 1.8rem;
        color: #ff6b6b;
    }
    .metric-card p {
        margin: 0;
        color: #666;
        font-size: 0.9rem;
    }

    .stButton>button {
        border-radius: 10px;
        border: none;
        background: linear-gradient(135deg, #ff6b6b 0%, #ffa751 100%);
        color: white;
        font-weight: 600;
        padding: 0.5rem 1.2rem;
    }
    .stButton>button:hover {
        opacity: 0.9;
        color: white;
    }

    section[data-testid="stSidebar"] {
        background-color: #fff5f0;
    }

    .sample-caption {
        text-align: center;
        font-weight: 600;
        color: #444;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1>🍎 FruitVision AI</h1>
        <p>Real-Time Fruit Detection using YOLOv8</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------
# MODEL LOADING (cached so it only loads once)
# --------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_model(model_path: str):
    return YOLO(model_path)


if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`. "
        "Place your trained `best.pt` in the project root before running the app."
    )
    st.stop()

model = load_model(str(MODEL_PATH))
class_names = model.names

# --------------------------------------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)
    st.markdown("---")
    st.markdown("### 📌 About")
    st.markdown(
        "FruitVision AI detects and counts fruits in images using a "
        "custom-trained **YOLOv8n** model.\n\n"
        "- Precision: **80.67%**\n"
        "- Recall: **81.11%**\n"
        "- mAP@50: **83.39%**\n"
        "- mAP@50-95: **57.32%**"
    )
    st.markdown("---")
    st.markdown("Made with ❤️ using Streamlit + Ultralytics YOLOv8")

# --------------------------------------------------------------------------------
# IMAGE SOURCE: UPLOAD OR SAMPLE GALLERY
# --------------------------------------------------------------------------------
st.subheader("📤 Upload your image")

uploaded_file = st.file_uploader(
    "Drag & drop an image here, or browse files",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    label_visibility="collapsed",
)

st.markdown("---")
st.markdown("#### 🖼️ Or try a sample image")

sample_cols = st.columns(len(SAMPLE_IMAGES))
selected_sample = None

for col, (label, img_path) in zip(sample_cols, SAMPLE_IMAGES.items()):
    with col:
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
        else:
            st.caption("(missing sample)")
        if st.button(label, use_container_width=True, key=f"sample_{label}"):
            selected_sample = img_path

st.markdown("---")

# --------------------------------------------------------------------------------
# RESOLVE INPUT IMAGE (priority: fresh sample click > uploaded file > session state)
# --------------------------------------------------------------------------------
if "current_image" not in st.session_state:
    st.session_state.current_image = None
    st.session_state.image_source = None

if selected_sample is not None and selected_sample.exists():
    st.session_state.current_image = Image.open(selected_sample).convert("RGB")
    st.session_state.image_source = selected_sample.name
elif uploaded_file is not None:
    st.session_state.current_image = Image.open(uploaded_file).convert("RGB")
    st.session_state.image_source = uploaded_file.name

input_image = st.session_state.current_image

# --------------------------------------------------------------------------------
# RUN INFERENCE
# --------------------------------------------------------------------------------
if input_image is not None:
    run_col1, run_col2 = st.columns([1, 4])
    with run_col1:
        run_detection = st.button("🔍 Detect Fruits", use_container_width=True)

    if run_detection:
        img_array = np.array(input_image)

        start_time = time.time()
        results = model.predict(
            img_array,
            conf=confidence,
            iou=iou,
            verbose=False,
        )
        inference_ms = (time.time() - start_time) * 1000
        fps = 1000 / inference_ms if inference_ms > 0 else 0.0

        result = results[0]
        annotated_bgr = result.plot()  # returns BGR numpy array
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        annotated_image = Image.fromarray(annotated_rgb)

        # ------------------------------------------------------------------
        # COUNT OBJECTS PER CLASS
        # ------------------------------------------------------------------
        counts = {}
        if result.boxes is not None and len(result.boxes) > 0:
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            for cid in cls_ids:
                name = class_names.get(cid, str(cid)) if isinstance(class_names, dict) else class_names[cid]
                counts[name] = counts.get(name, 0) + 1

        total_objects = sum(counts.values())

        # ------------------------------------------------------------------
        # DISPLAY RESULT
        # ------------------------------------------------------------------
        st.subheader("📊 Detection Result")
        st.image(annotated_image, use_container_width=True, caption="Annotated Image")

        st.markdown("### 🍇 Objects Found")
        if counts:
            df = pd.DataFrame(
                sorted(counts.items(), key=lambda x: x[1], reverse=True),
                columns=["Fruit", "Count"],
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.bar_chart(df.set_index("Fruit"))
        else:
            st.info("No objects detected. Try lowering the confidence threshold.")

        # ------------------------------------------------------------------
        # METRICS
        # ------------------------------------------------------------------
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f'<div class="metric-card"><h2>{total_objects}</h2><p>Total Objects</p></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="metric-card"><h2>{fps:.1f}</h2><p>FPS</p></div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="metric-card"><h2>{inference_ms:.0f} ms</h2><p>Inference Time</p></div>',
                unsafe_allow_html=True,
            )

        # ------------------------------------------------------------------
        # DOWNLOAD BUTTON
        # ------------------------------------------------------------------
        buf = io.BytesIO()
        annotated_image.save(buf, format="PNG")
        st.download_button(
            label="💾 Download Result",
            data=buf.getvalue(),
            file_name="fruitvision_result.png",
            mime="image/png",
            use_container_width=True,
        )
else:
    st.info("Upload an image or select a sample above, then click **Detect Fruits**.")

# --------------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "FruitVision AI · YOLOv8 · Built with Streamlit · "
    "Dataset prepared with Roboflow · Trained on Google Colab (T4 GPU)"
)
