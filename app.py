"""
FruitVision AI - Streamlit Web App for Real-Time Fruit Detection using YOLOv8
Author: Youssef

Modes:
  1. Image        - upload / sample image, single-shot detection
  2. Video File    - upload an offline video, process frame-by-frame,
                     save + download the annotated output video
  3. Live Camera   - real-time webcam inference in the browser (via streamlit-webrtc)

Bonus:
  - Pick any class from the dataset and the app overlays a running count of how
    many times it has appeared, live on the video/camera feed (and in the UI).

Run locally with:  streamlit run app.py
"""

import io
import tempfile
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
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

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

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
    .app-header h1 { font-size: 2.4rem; margin-bottom: 0.2rem; }
    .app-header p { font-size: 1.05rem; opacity: 0.95; margin: 0; }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid #eee;
    }
    .metric-card h2 { margin: 0; font-size: 1.8rem; color: #ff6b6b; }
    .metric-card p { margin: 0; color: #666; font-size: 0.9rem; }

    .stButton>button {
        border-radius: 10px;
        border: none;
        background: linear-gradient(135deg, #ff6b6b 0%, #ffa751 100%);
        color: white;
        font-weight: 600;
        padding: 0.5rem 1.2rem;
    }
    .stButton>button:hover { opacity: 0.9; color: white; }

    section[data-testid="stSidebar"] { background-color: #fff5f0; }

    .sample-caption { text-align: center; font-weight: 600; color: #444; }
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
class_names = model.names  # dict {id: name}
class_name_list = [class_names[i] for i in sorted(class_names.keys())]


def name_to_id(name: str):
    for cid, cname in class_names.items():
        if cname == name:
            return cid
    return None


# --------------------------------------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("IoU threshold (NMS)", 0.1, 0.9, 0.45, 0.05)

    st.markdown("---")
    st.markdown("### 🔢 Object Counter (bonus)")
    count_enabled = st.checkbox("Enable class counting overlay", value=False)
    count_class_name = None
    if count_enabled:
        count_class_name = st.selectbox("Class to count", class_name_list)

    st.markdown("---")
    st.markdown("### 📌 About")
    st.markdown(
        "FruitVision AI detects and counts fruits using a custom-trained "
        "**YOLOv8n** model.\n\n"
        "- Precision: **80.67%**\n"
        "- Recall: **81.11%**\n"
        "- mAP@50: **83.39%**\n"
        "- mAP@50-95: **57.32%**"
    )
    st.markdown("---")
    st.markdown("Made with ❤️ using Streamlit + Ultralytics YOLOv8")

# --------------------------------------------------------------------------------
# MODE SELECTOR
# --------------------------------------------------------------------------------
mode = st.radio(
    "Select mode",
    ["🖼️ Image", "🎬 Video File", "📷 Live Camera"],
    horizontal=True,
)
st.markdown("---")


def count_detections(result, class_id):
    """Count how many boxes in a single result belong to class_id."""
    if class_id is None or result.boxes is None or len(result.boxes) == 0:
        return 0
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    return int(np.sum(cls_ids == class_id))


# ================================================================================
# MODE 1: IMAGE
# ================================================================================
if mode == "🖼️ Image":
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

    if "current_image" not in st.session_state:
        st.session_state.current_image = None

    if selected_sample is not None and selected_sample.exists():
        st.session_state.current_image = Image.open(selected_sample).convert("RGB")
    elif uploaded_file is not None:
        st.session_state.current_image = Image.open(uploaded_file).convert("RGB")

    input_image = st.session_state.current_image

    if input_image is not None:
        run_col1, _ = st.columns([1, 4])
        with run_col1:
            run_detection = st.button("🔍 Detect Fruits", use_container_width=True)

        if run_detection:
            img_array = np.array(input_image)

            start_time = time.time()
            results = model.predict(img_array, conf=confidence, iou=iou, verbose=False)
            inference_ms = (time.time() - start_time) * 1000
            fps = 1000 / inference_ms if inference_ms > 0 else 0.0

            result = results[0]
            annotated_bgr = result.plot()
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            annotated_image = Image.fromarray(annotated_rgb)

            counts = {}
            if result.boxes is not None and len(result.boxes) > 0:
                cls_ids = result.boxes.cls.cpu().numpy().astype(int)
                for cid in cls_ids:
                    name = class_names[cid]
                    counts[name] = counts.get(name, 0) + 1
            total_objects = sum(counts.values())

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

# ================================================================================
# MODE 2: VIDEO FILE (offline, frame-by-frame)
# ================================================================================
elif mode == "🎬 Video File":
    st.subheader("📤 Upload a video")

    uploaded_video = st.file_uploader(
        "Upload any offline video (mp4, avi, mov, mkv)",
        type=["mp4", "avi", "mov", "mkv"],
        label_visibility="collapsed",
    )

    frame_skip = st.slider(
        "Process every Nth frame (higher = faster, lower quality tracking)",
        1, 5, 1,
    )

    if uploaded_video is not None:
        st.video(uploaded_video)
        process_btn = st.button("🎯 Process Video", use_container_width=False)

        if process_btn:
            # Save upload to a temp file so OpenCV can read it
            in_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            in_tmp.write(uploaded_video.read())
            in_tmp.close()

            cap = cv2.VideoCapture(in_tmp.name)
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            out_path = str(Path(tempfile.gettempdir()) / "fruitvision_output.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps_in, (width, height))

            count_class_id = name_to_id(count_class_name) if count_enabled else None
            running_count = 0
            class_totals = {}

            progress_bar = st.progress(0)
            status_text = st.empty()
            preview_placeholder = st.empty()

            frame_idx = 0
            start_time = time.time()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    results = model.predict(frame, conf=confidence, iou=iou, verbose=False)
                    result = results[0]
                    annotated = result.plot()

                    if result.boxes is not None and len(result.boxes) > 0:
                        cls_ids = result.boxes.cls.cpu().numpy().astype(int)
                        for cid in cls_ids:
                            cname = class_names[cid]
                            class_totals[cname] = class_totals.get(cname, 0) + 1

                    if count_enabled and count_class_id is not None:
                        frame_hits = count_detections(result, count_class_id)
                        running_count += frame_hits
                        cv2.putText(
                            annotated,
                            f"{count_class_name} Count: {running_count}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    last_annotated = annotated
                else:
                    # reuse last annotated frame's overlay style but write raw frame
                    last_annotated = frame

                writer.write(last_annotated)

                frame_idx += 1
                if frame_idx % 5 == 0 or frame_idx == total_frames:
                    progress_bar.progress(min(frame_idx / total_frames, 1.0))
                    status_text.text(f"Processing frame {frame_idx}/{total_frames}...")
                    preview_placeholder.image(
                        cv2.cvtColor(last_annotated, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                    )

            cap.release()
            writer.release()

            elapsed = time.time() - start_time
            avg_fps = frame_idx / elapsed if elapsed > 0 else 0.0

            status_text.text("✅ Done!")
            progress_bar.progress(1.0)

            st.subheader("📊 Processing Summary")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f'<div class="metric-card"><h2>{frame_idx}</h2><p>Frames Processed</p></div>',
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f'<div class="metric-card"><h2>{avg_fps:.1f}</h2><p>Avg. FPS</p></div>',
                    unsafe_allow_html=True,
                )
            with m3:
                total_detected = sum(class_totals.values())
                st.markdown(
                    f'<div class="metric-card"><h2>{total_detected}</h2><p>Total Detections</p></div>',
                    unsafe_allow_html=True,
                )

            if class_totals:
                st.markdown("### 🍇 Detections by Class")
                df = pd.DataFrame(
                    sorted(class_totals.items(), key=lambda x: x[1], reverse=True),
                    columns=["Fruit", "Total Detections"],
                )
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.bar_chart(df.set_index("Fruit"))

            if count_enabled and count_class_name:
                st.success(f"🔢 **{count_class_name}** appeared **{running_count}** times across the video.")

            st.subheader("🎬 Annotated Output Video")
            with open(out_path, "rb") as f:
                video_bytes = f.read()
            st.video(video_bytes)
            st.download_button(
                label="💾 Download Annotated Video",
                data=video_bytes,
                file_name="output.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
    else:
        st.info("Upload a video file, then click **Process Video**.")

# ================================================================================
# MODE 3: LIVE CAMERA (real-time, browser webcam via WebRTC)
# ================================================================================
elif mode == "📷 Live Camera":
    st.subheader("📷 Live Camera Detection")
    st.caption(
        "Runs real-time inference on your browser's webcam feed. "
        "Click **START** below and allow camera access."
    )

    class YOLOVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.conf = confidence
            self.iou = iou
            self.count_class_id = name_to_id(count_class_name) if count_enabled else None
            self.count_class_name = count_class_name
            self.total_count = 0
            self.last_fps = 0.0

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")

            start = time.time()
            results = model.predict(img, conf=self.conf, iou=self.iou, verbose=False)
            self.last_fps = 1.0 / max(time.time() - start, 1e-6)

            result = results[0]
            annotated = result.plot()

            if self.count_class_id is not None:
                hits = count_detections(result, self.count_class_id)
                self.total_count += hits
                cv2.putText(
                    annotated,
                    f"{self.count_class_name} Count: {self.total_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                annotated,
                f"FPS: {self.last_fps:.1f}",
                (20, annotated.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    ctx = webrtc_streamer(
        key="fruitvision-live",
        video_processor_factory=YOLOVideoProcessor,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if count_enabled:
        st.markdown("### 🔢 Live Count")
        count_placeholder = st.empty()
        while ctx.state.playing:
            if ctx.video_processor:
                count_placeholder.markdown(
                    f'<div class="metric-card"><h2>{ctx.video_processor.total_count}</h2>'
                    f'<p>{count_class_name} detected so far</p></div>',
                    unsafe_allow_html=True,
                )
            time.sleep(0.5)
    else:
        st.info("Enable **Object Counter** in the sidebar to see a live running count overlay.")

# --------------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "FruitVision AI · YOLOv8 · Built with Streamlit · "
    "Dataset prepared with Roboflow · Trained on Google Colab (T4 GPU)"
)
