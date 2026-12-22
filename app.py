import os
import shutil
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
from ultralytics import YOLO

# ============================================================
# TRAFFIC VISION AI — INTEGRATED DASHBOARD
# UI template + existing YOLO detection and ByteTrack pipeline
#
# Run: streamlit run dashboard_integrated.py
# Expected model: models/best.pt (relative to this file)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

# Speed estimation uses a four-point perspective transform saved in Streamlit session state.

st.set_page_config(
    page_title="Traffic Vision AI | Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------- Styling -----------------------------

st.markdown("""
<style>

:root {
    --bg: #FFFFFF;
    --surface: #FFFFFF;
    --surface2: #F7F8F5;
    --border: #E1E5DC;
    --text: #263322;
    --muted: #687466;
}

html, body, [class*="css"] {
    font-family: Inter, sans-serif;
}

.stApp {
    background: #FFFFFF;
    color: #263322;
}

[data-testid="stHeader"] {
    background: #FFFFFF;
}

.block-container {
    background: #FFFFFF;
}

/* ========== SIDEBAR VISIBILITY FIX ========== */

section[data-testid="stSidebar"] {
    background-color: #606F49 !important;
}

/* Sidebar headings and labels */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

/* Upload box */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border-radius: 12px;
    padding: 10px;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #263322 !important;
}

/* Success and information messages */
section[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #F7F8F5 !important;
    border: 1px solid #E1E5DC !important;
    border-radius: 10px;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #263322 !important;
}

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton button {
    background: #FFFFFF !important;
    color: #263322 !important;
    border: 1px solid #E1E5DC !important;
    font-weight: 700;
}

/* Detection confidence slider */
section[data-testid="stSidebar"] [data-testid="stSlider"] {
    color: #FFFFFF !important;
}

/* Sidebar divider */
section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.4) !important;
}

/* Sidebar captions */
section[data-testid="stSidebar"] .stCaption {
    color: #FFFFFF !important;
}

/* Sidebar input text */
section[data-testid="stSidebar"] input {
    color: #263322 !important;
}

/* Sidebar selectbox */
section[data-testid="stSidebar"] [data-baseweb="select"] {
    background: #FFFFFF !important;
}

/* FIX SIDEBAR CLEAR RESULTS BUTTON */

section[data-testid="stSidebar"] div.stButton > button {
    background-color: #FFFFFF !important;
    color: #263322 !important;
    border: 1px solid #E1E5DC !important;
}

section[data-testid="stSidebar"] div.stButton > button p,
section[data-testid="stSidebar"] div.stButton > button span {
    color: #263322 !important;
}

section[data-testid="stSidebar"] div.stButton > button:hover {
    background-color: #F0F3EB !important;
    color: #263322 !important;
}

/* Dashboard metric cards */
div[data-testid="stMetric"] {
    background: #F7F8F5;
    border: 1px solid #E1E5DC;
    border-radius: 12px;
    padding: 14px 16px;
}

div[data-testid="stMetricLabel"] {
    color: #687466;
    font-size: 11px;
    text-transform: uppercase;
}

div[data-testid="stMetricValue"] {
    color: #263322;
    font-weight: 800;
}

/* Dashboard panels */
.panel {
    background: #FFFFFF;
    border: 1px solid #E1E5DC;
    border-radius: 13px;
    padding: 15px 16px;
    margin-bottom: 14px;
}

.panel-title {
    color: #263322;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: .5px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.subtle {
    color: #687466;
    font-size: 12px;
}

/* Video placeholder */
.video-placeholder {
    min-height: 350px;
    border: 1px dashed #AAB59E;
    border-radius: 10px;
    background: #F7F8F5;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    color: #687466;
    padding: 24px;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    border-radius: 8px;
    font-weight: 700;
    min-height: 40px;
}

.stButton button[kind="primary"] {
    background: #606F49;
    color: #FFFFFF;
    border: none;
}

.stButton button[kind="primary"]:hover {
    background: #4E5B3C;
    color: #FFFFFF;
}

/* Tables */
[data-testid="stDataFrame"] {
    border: 1px solid #E1E5DC;
    border-radius: 9px;
    overflow: hidden;
}

/* Text */
h1, h2, h3, p, label {
    color: #263322;
}

hr {
    border-color: #E1E5DC;
}

</style>
""", unsafe_allow_html=True)
# ----------------------------- Model and helpers -----------------------------
@st.cache_resource
def load_model(model_path):
    return YOLO(str(model_path))


def class_name_from_id(names, class_id):
    if isinstance(names, dict):
        return str(names.get(int(class_id), f"class_{class_id}"))
    return str(names[int(class_id)])


def traffic_level(vehicle_count):
    # Provisional count thresholds, not a calibrated road-capacity measure.
    if vehicle_count <= 5:
        return "LOW"
    if vehicle_count <= 15:
        return "MODERATE"
    if vehicle_count <= 30:
        return "HIGH"
    return "HEAVY"


def chart_layout(fig, height=220):
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#263322", size=10, family="Inter"),
        margin=dict(l=8, r=8, t=8, b=8),

        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=-0.22,
            font=dict(color="#606F49", size=9)
        ),

        xaxis=dict(
            gridcolor="#E1E5DC",
            zerolinecolor="#E1E5DC",
            tickfont=dict(size=9, color="#687466")
        ),

        yaxis=dict(
            gridcolor="#E1E5DC",
            zerolinecolor="#E1E5DC",
            tickfont=dict(size=9, color="#687466")
        ),
    )

    return fig


def make_browser_compatible(source_path):
    """Convert processed video into browser-compatible H.264 MP4."""

    import imageio_ffmpeg

    source_path = Path(source_path)

    compatible_path = source_path.with_name(
        source_path.stem + "_h264.mp4"
    )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-y",
        "-i", str(source_path),
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(compatible_path)
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=600
        )

        if (
            result.returncode == 0
            and compatible_path.exists()
            and compatible_path.stat().st_size > 1000
        ):
            return compatible_path

        raise RuntimeError(result.stderr[-2000:])

    except Exception as exc:
        raise RuntimeError(
            f"Video conversion failed: {exc}"
        )



def process_uploaded_video(input_path, output_path, confidence, progress, status, live_preview, homography):
    model = load_model(MODEL_PATH)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video. Try another MP4/AVI/MOV file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Video has invalid frame dimensions.")

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not initialize the output video writer.")

    unique_ids = set()
    class_observations = Counter()
    frame_rows, log_rows, speed_samples, confidence_samples = [], [], [], []
    previous_centers = {}
    frame_no = 0
    latest_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1

            result = model.track(
                frame, persist=True, tracker="bytetrack.yaml",
                conf=confidence, verbose=False
            )[0]
            annotated = result.plot()
            frame_counts = Counter()

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                xyxy = boxes.xyxy.cpu().numpy()
                class_ids = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                track_ids = (
                    boxes.id.cpu().numpy().astype(int)
                    if boxes.id is not None else [None] * len(class_ids)
                )

                for box, class_id, conf_value, track_id in zip(xyxy, class_ids, confs, track_ids):
                    label = class_name_from_id(model.names, class_id)
                    frame_counts[label] += 1
                    class_observations[label] += 1
                    confidence_samples.append(float(conf_value))

                    speed_value = None
                    if track_id is not None:
                        track_id = int(track_id)
                        unique_ids.add(track_id)
                        x1, y1, x2, y2 = box

                        # Project the vehicle's bottom-center (road contact point)
                        # from image pixels onto the calibrated ground plane in meters.
                        image_point = np.array(
                            [[[(x1 + x2) / 2.0, y2]]], dtype=np.float32
                        )
                        road_point = cv2.perspectiveTransform(
                            image_point, homography
                        )[0][0]
                        center_m = (float(road_point[0]), float(road_point[1]))
                        old_center_m = previous_centers.get(track_id)

                        if old_center_m is not None:
                            dx_m = center_m[0] - old_center_m[0]
                            dy_m = center_m[1] - old_center_m[1]
                            distance_m = (dx_m * dx_m + dy_m * dy_m) ** 0.5
                            speed_value = distance_m * fps * 3.6

                            # Reject implausible jumps caused by temporary tracking noise.
                            if 0.5 <= speed_value <= 220:
                                speed_samples.append(speed_value)
                            else:
                                speed_value = None

                        previous_centers[track_id] = center_m
                        log_rows.append({
                            "Time": f"{frame_no / fps:.1f}s",
                            "ID": f"#{track_id}",
                            "Class": label.title(),
                            "Confidence": f"{float(conf_value) * 100:.1f}%",
                            "Speed": f"{speed_value:.1f} km/h" if speed_value is not None else "Not calibrated",
                            "Lane": "—",
                            "Status": "TRACKED",
                        })

            latest_count = int(sum(frame_counts.values()))
            frame_rows.append({
                "Time": frame_no / fps,
                "Vehicles": latest_count,
                "Cars": frame_counts.get("car", 0),
                "Trucks": frame_counts.get("truck", 0),
                "Buses": frame_counts.get("bus", 0),
                "Motorcycles": frame_counts.get("motorcycle", 0),
                "Other": max(0, latest_count - frame_counts.get("car", 0)
                             - frame_counts.get("truck", 0) - frame_counts.get("bus", 0)
                             - frame_counts.get("motorcycle", 0)),
            })
            writer.write(annotated)

            # Show the annotated frame while processing. Update every 2 frames
            # to keep the Streamlit UI responsive on longer clips.
            if frame_no == 1 or frame_no % 2 == 0:
                preview_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                live_preview.image(
                    preview_rgb,
                    caption=f"Live processing preview • Frame {frame_no:,}",
                    use_container_width=True,
                )

            if total_frames:
                progress.progress(min(frame_no / total_frames, 1.0))
            status.caption(f"Processing frame {frame_no:,} / {total_frames or 'unknown'}")

    finally:
        cap.release()
        writer.release()

    if frame_no == 0:
        raise RuntimeError("No readable frames were found in this video.")

    return {
        "unique_ids": len(unique_ids),
        "class_counts": class_observations,
        "frame_data": pd.DataFrame(frame_rows),
        "logs": pd.DataFrame(log_rows).tail(500),
        "speed_samples": speed_samples,
        "average_confidence": (
            sum(confidence_samples) / len(confidence_samples) if confidence_samples else None
        ),
        "frames": frame_no,
        "fps": fps,
        "latest_count": latest_count,
    }


# ----------------------------- Session state -----------------------------
for key, default in {
    "homography": None,
    "calibration_dimensions": None,
    "calibration_points": [],
    "calibration_widget_version": 0,
    "analytics": None,
    "output_path": None,
    "output_playback_path": None,
    "uploaded_video_bytes": None,
    "uploaded_video_name": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## 🚦 Traffic Vision AI")
    st.caption("Vehicle detection • tracking • analytics")
    st.divider()
    uploaded = st.file_uploader(
        "Upload traffic video", type=["mp4", "avi", "mov", "mkv"],
        key="traffic_video_uploader"
    )
    if uploaded is not None:
        if uploaded.name != st.session_state.uploaded_video_name:
            st.session_state.homography = None
            st.session_state.calibration_dimensions = None
            st.session_state.calibration_points = []
            st.session_state.calibration_widget_version += 1
        st.session_state.uploaded_video_bytes = uploaded.getvalue()
        st.session_state.uploaded_video_name = uploaded.name
    if st.session_state.uploaded_video_name:
        st.success(f"Selected: {st.session_state.uploaded_video_name}")
    else:
        st.info("No video selected")

    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.25, 0.05)
    st.divider()
    if MODEL_PATH.exists():
        st.success("YOLO model found")
    else:
        st.error(f"Model not found: {MODEL_PATH}")
    st.caption("Tracker: ByteTrack")
    st.caption("Speed: four-point road calibration")
    if st.button("Clear results", use_container_width=True):
        st.session_state.analytics = None
        st.session_state.output_path = None
        st.session_state.output_playback_path = None
        st.rerun()

# ----------------------------- Header -----------------------------
header_left, header_right = st.columns([3, 1])
with header_left:
    st.markdown("# 🚦 Traffic Monitoring Dashboard")
    st.markdown(
        '<div class="subtle">AI-powered vehicle detection, multi-object tracking and traffic analytics</div>',
        unsafe_allow_html=True
    )
with header_right:
    st.markdown(
        f'<div style="text-align:right;padding-top:18px;color:#91a2b8;font-size:12px">'
        f'● SYSTEM READY<br>{datetime.now().strftime("%d %b %Y • %H:%M:%S")}</div>',
        unsafe_allow_html=True
    )

# ----------------------------- Camera calibration -----------------------------
with st.expander("📐 Camera calibration — four-point perspective mapping", expanded=False):
    st.markdown(
        "Click four points on a **rectangular road area** in this order: "
        "**top-left → top-right → bottom-right → bottom-left**. "
        "Use the same road patch whose real width and length you know."
    )

    if st.session_state.uploaded_video_bytes is None:
        st.info("Upload a traffic video in the sidebar to select calibration points.")
    else:
        video_suffix = Path(
            st.session_state.uploaded_video_name or "calibration.mp4"
        ).suffix.lower()
        if video_suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
            video_suffix = ".mp4"

        calibration_video_path = UPLOAD_DIR / f"calibration_reference{video_suffix}"
        calibration_video_path.write_bytes(st.session_state.uploaded_video_bytes)

        calibration_capture = cv2.VideoCapture(str(calibration_video_path))
        ok, calibration_frame = calibration_capture.read()
        calibration_capture.release()

        if not ok or calibration_frame is None:
            st.error("Could not read the first frame from this video.")
        else:
            frame_h, frame_w = calibration_frame.shape[:2]
            rgb_frame = cv2.cvtColor(calibration_frame, cv2.COLOR_BGR2RGB)

            # Keep the selectable image at a practical display size. The returned
            # click coordinates are scaled back to the original video resolution.
            display_width = min(frame_w, 900)
            display_height = int(frame_h * display_width / frame_w)
            display_frame = cv2.resize(
                rgb_frame, (display_width, display_height),
                interpolation=cv2.INTER_AREA
            )

            st.caption(
                f"Original video resolution: {frame_w} × {frame_h} pixels. "
                "Click the four corners of a known rectangular road patch."
            )
            click_data = streamlit_image_coordinates(
                display_frame,
                key=f"road_point_picker_{st.session_state.calibration_widget_version}"
            )

            if click_data is not None and len(st.session_state.calibration_points) < 4:
                shown_w = click_data.get("width", display_width) or display_width
                shown_h = click_data.get("height", display_height) or display_height
                point_x = int(round(click_data["x"] * frame_w / shown_w))
                point_y = int(round(click_data["y"] * frame_h / shown_h))
                point = (point_x, point_y)

                if point not in st.session_state.calibration_points:
                    st.session_state.calibration_points.append(point)

            point_names = ["Top-left", "Top-right", "Bottom-right", "Bottom-left"]
            if st.session_state.calibration_points:
                st.markdown("**Selected road points (original video pixels):**")
                for idx, point in enumerate(st.session_state.calibration_points):
                    st.write(f"{idx + 1}. {point_names[idx]}: X={point[0]}, Y={point[1]}")

            col_reset, col_status = st.columns([1, 2])
            with col_reset:
                if st.button("Reset selected points", key="reset_road_points"):
                    st.session_state.calibration_points = []
                    st.session_state.homography = None
                    st.session_state.calibration_dimensions = None
                    st.session_state.calibration_widget_version += 1
                    st.rerun()

            road_col1, road_col2 = st.columns(2)
            with road_col1:
                known_width_m = st.number_input(
                    "Real road width (meters)", min_value=0.1,
                    value=7.0, step=0.5, key="known_road_width_m"
                )
            with road_col2:
                known_length_m = st.number_input(
                    "Real road length (meters)", min_value=0.1,
                    value=20.0, step=0.5, key="known_road_length_m"
                )

            if len(st.session_state.calibration_points) == 4:
                if st.button("Save camera calibration", type="primary", key="save_road_calibration"):
                    image_points = np.array(
                        st.session_state.calibration_points, dtype=np.float32
                    )
                    if (
                        np.any(image_points[:, 0] < 0)
                        or np.any(image_points[:, 0] >= frame_w)
                        or np.any(image_points[:, 1] < 0)
                        or np.any(image_points[:, 1] >= frame_h)
                    ):
                        st.error("One or more selected points are outside the video frame.")
                    else:
                        road_points = np.array(
                            [
                                [0.0, 0.0],
                                [known_width_m, 0.0],
                                [known_width_m, known_length_m],
                                [0.0, known_length_m],
                            ],
                            dtype=np.float32
                        )
                        matrix = cv2.getPerspectiveTransform(image_points, road_points)
                        if not np.isfinite(matrix).all():
                            st.error("Calibration failed. Select four valid road corners.")
                        else:
                            st.session_state.homography = matrix
                            st.session_state.calibration_dimensions = (
                                float(known_width_m), float(known_length_m)
                            )
                            st.success(
                                "Calibration saved. Run video analysis again to calculate speed."
                            )

            if st.session_state.homography is not None:
                saved_width, saved_length = st.session_state.calibration_dimensions
                st.success(
                    f"Calibration active: {saved_width:g} m × {saved_length:g} m. "
                    "Speed estimates will use the calibrated road plane."
                )
            else:
                st.warning("Speed will remain N/A until four points are selected and calibration is saved.")

# ----------------------------- Controls -----------------------------
run_col, info_col = st.columns([1, 3])
with run_col:
    start_clicked = st.button("▶  Start analysis", type="primary", use_container_width=True)
with info_col:
    st.caption("Upload a video from the sidebar, then start analysis. Processing runs until the uploaded clip is complete.")

if start_clicked:
    if not MODEL_PATH.exists():
        st.error(f"YOLO weights not found at: {MODEL_PATH}")
    elif st.session_state.uploaded_video_bytes is None:
        st.warning("Upload a traffic video in the sidebar first.")
    else:
        safe_input = UPLOAD_DIR / "traffic_input"
        input_suffix = Path(st.session_state.uploaded_video_name or "input.mp4").suffix.lower()
        if input_suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
            input_suffix = ".mp4"
        input_path = safe_input.with_suffix(input_suffix)
        raw_output_path = OUTPUT_DIR / "processed_traffic.mp4"
        with open(input_path, "wb") as f:
            f.write(st.session_state.uploaded_video_bytes)

        st.markdown("#### 🔴 Live processing preview")
        live_preview = st.empty()
        progress = st.progress(0)
        status = st.empty()
        try:
            with st.spinner("YOLO is detecting vehicles and ByteTrack is tracking them..."):
                if st.session_state.homography is None:
                    raise RuntimeError(
                        "Camera calibration is missing. Open Camera calibration, "
                        "select four road corners, save calibration, then start analysis."
                    )

                results = process_uploaded_video(
                    input_path, raw_output_path, confidence, progress, status,
                    live_preview, st.session_state.homography
                )
            playback_path = make_browser_compatible(raw_output_path)
            st.session_state.analytics = results
            st.session_state.output_path = str(raw_output_path)
            st.session_state.output_playback_path = str(playback_path)
            live_preview.empty()
            status.success("Processing completed. The processed video is saved below.")
            st.success("Analysis completed successfully.")
        except Exception as exc:
            status.empty()
            st.error(f"Analysis failed: {exc}")
            st.exception(exc)

analytics = st.session_state.analytics
has_results = analytics is not None

# ----------------------------- KPI cards -----------------------------
if has_results:
    class_counts = analytics["class_counts"]
    total_observations = int(sum(class_counts.values()))
    avg_conf = analytics["average_confidence"]
    confidence_text = f"{avg_conf * 100:.1f}%" if avg_conf is not None else "N/A"
    density = traffic_level(analytics["latest_count"])
    avg_speed = (
        f"{sum(analytics['speed_samples']) / len(analytics['speed_samples']):.1f} km/h"
        if analytics["speed_samples"] else "N/A"
    )
    active_tracks = analytics["unique_ids"]
else:
    class_counts = Counter()
    total_observations = 0
    confidence_text = "—"
    density = "WAITING"
    avg_speed = "N/A"
    active_tracks = 0

st.markdown("")
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric("DETECTION OBSERVATIONS", f"{total_observations:,}", "Across processed frames")
with k2:
    st.metric("UNIQUE TRACKED VEHICLES", f"{active_tracks:,}", "ByteTrack IDs")
with k3:
    st.metric("AVERAGE SPEED", avg_speed, "Four-point calibration enabled" if st.session_state.homography is not None else "Camera calibration required")
with k4:
    st.metric("TRAFFIC DENSITY", density, "Provisional frame-count level")
with k5:
    st.metric("AI CONFIDENCE", confidence_text, "Mean detection confidence")

# ----------------------------- Main video + logs -----------------------------
st.markdown("")
video_col, analytics_col = st.columns([1.8, 1.0], gap="medium")

with video_col:
    st.markdown('<div class="panel"><div class="panel-title">▣ Processed traffic video</div>', unsafe_allow_html=True)
    playback_path = st.session_state.output_playback_path
    if playback_path and Path(playback_path).exists():
        with open(playback_path, "rb") as video_file:
            video_bytes = video_file.read()

        st.video(video_bytes, format="video/mp4")
        st.caption(
            f"Frames processed: {analytics['frames']:,} • "
            f"Vehicles in final frame: {analytics['latest_count']} • "
            f"Unique tracked IDs: {analytics['unique_ids']}"
        )
        with open(playback_path, "rb") as video_file:
            st.download_button(
                "⬇ Download processed video", data=video_file.read(),
                file_name="processed_traffic.mp4", mime="video/mp4",
                use_container_width=True
            )
    else:
        st.markdown("""
        <div class="video-placeholder">
            <div>
                <div style="font-size:42px;margin-bottom:10px">📹</div>
                <div style="font-size:17px;font-weight:800;color:#e8eef7">VIDEO FEED WAITING</div>
                <div style="font-size:12px;margin-top:8px">Upload a traffic video and click Start analysis.</div>
                <div style="font-size:11px;margin-top:4px">Annotated video will appear here after processing.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="panel-title">▤ Recent vehicle detections</div>', unsafe_allow_html=True)
    if has_results and not analytics["logs"].empty:
        st.dataframe(
            analytics["logs"].tail(12).iloc[::-1],
            use_container_width=True, hide_index=True, height=300
        )
    else:
        st.dataframe(
            pd.DataFrame(columns=["Time", "ID", "Class", "Confidence", "Speed", "Lane", "Status"]),
            use_container_width=True, hide_index=True, height=240
        )
        st.caption("Detection records appear here after video analysis.")
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------- Analytics -----------------------------
with analytics_col:
    st.markdown('<div class="panel"><div class="panel-title">◉ Vehicle classification</div>', unsafe_allow_html=True)
    if class_counts:
        class_df = pd.DataFrame([
            {"Vehicle": name.title(), "Count": int(value)}
            for name, value in class_counts.items()
        ]).sort_values("Count", ascending=False)
        fig = px.pie(
            class_df, names="Vehicle", values="Count", hole=.66,
            color="Vehicle",
            color_discrete_sequence=["#4b9bea", "#f3ad55", "#35c995", "#ed6875",
                                     "#9b70e8", "#22b8cf", "#d977a8", "#9ca3af"]
        )
        fig.update_traces(textinfo="none", marker=dict(line=dict(color="#111c2d", width=2)))
        fig.update_layout(
            height=235, paper_bgcolor="rgba(0,0,0,0)", font_color="#dce6f1",
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(orientation="h", y=-.12, font=dict(size=9))
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("Vehicle classification chart will populate after analysis.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel"><div class="panel-title">▥ Traffic volume over video</div>', unsafe_allow_html=True)
    if has_results and not analytics["frame_data"].empty:
        frame_data = analytics["frame_data"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=frame_data["Time"], y=frame_data["Vehicles"],
            mode="lines", name="All vehicles", line=dict(color="#4b9bea", width=2),
            fill="tozeroy", fillcolor="rgba(75,155,234,.12)"
        ))
        fig.add_trace(go.Scatter(
            x=frame_data["Time"], y=frame_data["Cars"],
            mode="lines", name="Cars", line=dict(color="#35c995", width=1.5)
        ))
        fig.add_trace(go.Scatter(
            x=frame_data["Time"], y=frame_data["Trucks"],
            mode="lines", name="Trucks", line=dict(color="#f3ad55", width=1.5)
        ))
        chart_layout(fig, 230)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("Traffic volume trend will populate after analysis.")
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------- Lower panels -----------------------------
speed_col, lane_col, system_col = st.columns(3, gap="medium")
with speed_col:
    st.markdown('<div class="panel"><div class="panel-title">◴ Speed monitoring</div>', unsafe_allow_html=True)
    if has_results and analytics["speed_samples"]:
        speed_df = pd.DataFrame({"Speed (km/h)": analytics["speed_samples"]})
        fig = px.histogram(speed_df, x="Speed (km/h)", nbins=10)
        fig.update_traces(marker_color="#35c995")
        chart_layout(fig, 190)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.caption("Speed remains N/A until four road corners and their real-world dimensions are calibrated.")
    st.markdown('</div>', unsafe_allow_html=True)

with lane_col:
    st.markdown('<div class="panel"><div class="panel-title">⇥ Lane occupancy</div>', unsafe_allow_html=True)
    st.caption("Lane polygons are not configured in this project yet.")
    for lane in ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]:
        st.progress(0, text=f"{lane} — Not configured")
    st.markdown('</div>', unsafe_allow_html=True)

with system_col:
    st.markdown('<div class="panel"><div class="panel-title">⚙ Processing status</div>', unsafe_allow_html=True)
    st.write("**YOLO model:**", "Loaded" if MODEL_PATH.exists() else "Missing")
    st.write("**Tracker:** ByteTrack")
    st.write("**Video input:**", "Processed" if has_results else "Waiting")
    st.write("**Analytics:**", "Available" if has_results else "Waiting")
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------- Exports and notes -----------------------------
if has_results:
    csv_data = analytics["logs"].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⇩ Export detection log (CSV)", data=csv_data,
        file_name="traffic_detection_log.csv", mime="text/csv"
    )

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#71839a;font-size:11px">'
    'TRAFFIC VISION AI • YOLO OBJECT DETECTION • BYTE TRACK TRACKING'
    '</div>',
    unsafe_allow_html=True
)
if has_results:
    st.caption(
        "Detection observations count per-frame detections, not distinct vehicles. "
        "Unique tracked vehicles are based on ByteTrack IDs. Traffic density uses "
        "provisional frame-count thresholds. Speed and lane occupancy require "
        "four-point camera calibration and lane-region configuration respectively."
    )
