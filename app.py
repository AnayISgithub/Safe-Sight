import math
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from fractions import Fraction
from hashlib import sha256
from inspect import signature
from pathlib import Path
from urllib.parse import urlsplit

import av
import cv2
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from PIL import Image
from streamlit.runtime.scriptrunner import get_script_run_ctx
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parent / "yolov8_background1k_best.pt"
MODEL_DISPLAY_NAME = "SafeSight's trained model by Anay and Utkarsh"
MODEL_LOCK = threading.Lock()

if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ]
        )
    )

from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

st.set_page_config(
    page_title="Arms Detection | SafeSight",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172b3a;
        --muted: #687b8d;
        --line: #e3eaf0;
        --surface: #ffffff;
        --canvas: #f3f6fa;
        --accent: #0c8178;
        --accent-dark: #08665f;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(12, 129, 120, 0.07), transparent 34rem),
            var(--canvas);
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .stApp p,
    .stApp label,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"],
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMetricLabel"],
    .stApp [data-testid="stMetricValue"] {
        color: var(--ink) !important;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f9fbfc 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.8rem;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        letter-spacing: -0.035em;
    }
    .brand {
        color: var(--accent);
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.06em;
    }
    .hero-shell {
        align-items: center;
        background: transparent;
        border: 0;
        border-radius: 0;
        box-shadow: none;
        color: var(--ink);
        display: flex;
        gap: 2rem;
        justify-content: space-between;
        margin: 0.15rem 0 1.5rem;
        padding: 0.2rem 0;
        position: relative;
    }
    .hero-copy {
        position: relative;
        z-index: 1;
    }
    .hero-eyebrow {
        align-items: center;
        background: #e8f4f2;
        border: 1px solid #d5e9e6;
        border-radius: 999px;
        color: #176f68;
        display: inline-flex;
        font-size: 0.68rem;
        font-weight: 750;
        gap: 0.5rem;
        letter-spacing: 0.13em;
        padding: 0.4rem 0.72rem;
    }
    .hero-status-dot {
        background: #54d6b7;
        border-radius: 50%;
        box-shadow: 0 0 0 3px rgba(84, 214, 183, 0.16);
        height: 0.42rem;
        width: 0.42rem;
    }
    .hero-title {
        color: var(--ink) !important;
        font-size: clamp(2.1rem, 4vw, 3.25rem);
        font-weight: 760;
        letter-spacing: -0.055em;
        line-height: 1.05;
        margin: 1rem 0 0.6rem;
    }
    .hero-description {
        color: var(--muted) !important;
        font-size: 0.98rem;
        line-height: 1.6;
        max-width: 39rem;
    }
    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1.15rem;
    }
    .hero-tags span {
        border: 1px solid #d8e3e9;
        border-radius: 7px;
        color: #476172;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 0.34rem 0.58rem;
    }
    .hero-model-card {
        align-items: flex-start;
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 16px;
        box-shadow: 0 8px 22px rgba(24, 50, 67, 0.06);
        display: flex;
        flex: 0 0 235px;
        flex-direction: column;
        justify-content: center;
        min-height: 145px;
        padding: 1.1rem 1.2rem;
        position: relative;
        z-index: 1;
    }
    .hero-model-icon {
        color: #65dec0;
        font-size: 1.35rem;
        line-height: 1;
        margin-bottom: 0.8rem;
    }
    .hero-model-label {
        color: var(--muted);
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.12em;
    }
    .hero-model-name {
        color: var(--ink);
        font-size: 0.98rem;
        font-weight: 720;
        letter-spacing: -0.02em;
        line-height: 1.4;
        margin-top: 0.25rem;
        overflow-wrap: anywhere;
    }
    .hero-model-note {
        color: var(--muted);
        font-size: 0.76rem;
        margin-top: 0.18rem;
    }
    .section-heading {
        color: var(--ink);
        font-size: 1.08rem;
        font-weight: 730;
        letter-spacing: -0.025em;
        margin: 0 0 0.2rem;
    }
    .section-caption {
        color: var(--muted);
        font-size: 0.88rem;
        margin: 0 0 1.1rem;
    }
    .empty-state {
        align-items: center;
        background: linear-gradient(145deg, #ffffff, #f8fafc);
        border: 1px dashed #c5d2dc;
        border-radius: 16px;
        color: var(--muted);
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: 320px;
        padding: 2.25rem;
        text-align: center;
    }
    .empty-state strong {
        color: var(--ink);
        display: block;
        font-size: 1.02rem;
        margin-bottom: 0.45rem;
    }
    [role="tablist"] {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid var(--line);
        border-radius: 12px;
        gap: 0.25rem;
        padding: 0.28rem;
    }
    [role="tablist"] [role="tab"] {
        border-radius: 9px;
        color: #66798a;
        font-weight: 650;
        height: 2.65rem;
        padding: 0 1rem;
    }
    [role="tablist"] [role="tab"][aria-selected="true"] {
        background: #e8f4f2;
        color: #08665f;
    }
    [role="tablist"] [data-baseweb="tab-highlight"] {
        background: transparent;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background: #fbfcfd;
        border: 1px dashed #bdccd6;
        border-radius: 13px;
        transition: border-color 150ms ease, background 150ms ease;
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        background: #f3faf9;
        border-color: var(--accent);
    }
    div.stButton > button {
        background: var(--accent);
        border: 1px solid var(--accent);
        border-radius: 10px;
        color: #ffffff;
        font-weight: 650;
        min-height: 2.9rem;
        width: 100%;
    }
    div.stButton > button:hover {
        background: var(--accent-dark);
        border-color: var(--accent-dark);
        color: #ffffff;
    }
    div.stButton > button:focus-visible,
    div[data-testid="stDownloadButton"] button:focus-visible {
        box-shadow: 0 0 0 3px rgba(12, 129, 120, 0.22);
        outline: 2px solid var(--accent);
        outline-offset: 2px;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #ffffff, #f8fafb);
        border: 1px solid var(--line);
        border-radius: 13px;
        box-shadow: 0 4px 12px rgba(24, 50, 67, 0.035);
        padding: 0.9rem 1rem;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 0.78rem;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: var(--ink) !important;
        font-weight: 740;
    }
    .sidebar-model {
        background: #f2f7f7;
        border: 1px solid #deebe9;
        border-radius: 9px;
        color: #245c59;
        font-size: 0.76rem;
        font-weight: 650;
        overflow-wrap: anywhere;
        padding: 0.65rem 0.7rem;
    }
    .footer-note {
        color: #748596;
        font-size: 0.8rem;
        padding-top: 1.5rem;
    }
    @media (max-width: 1000px) {
        .hero-shell {
            align-items: flex-start;
            flex-direction: column;
        }
        .hero-model-card {
            align-self: stretch;
            flex-basis: auto;
            min-height: auto;
        }
        .hero-model-icon {
            margin-bottom: 0.45rem;
        }
    }
    @media (max-width: 720px) {
        [data-testid="stAppViewContainer"] .main .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1.1rem;
        }
        .hero-shell {
            gap: 1.25rem;
            padding: 1.45rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


def build_rtc_configuration():
    ice_servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        turn_settings = st.secrets.get("turn")
    except StreamlitSecretNotFoundError:
        turn_settings = None

    if turn_settings is None:
        return {"iceServers": ice_servers}, False
    if not isinstance(turn_settings, Mapping):
        raise ValueError("The [turn] Streamlit secret must be a table.")

    urls = turn_settings.get("urls")
    if isinstance(urls, str):
        urls = [urls]
    username = turn_settings.get("username")
    credential = turn_settings.get("credential")
    if (
        not isinstance(urls, list)
        or not urls
        or not all(isinstance(url, str) and url.strip() for url in urls)
        or not isinstance(username, str)
        or not username.strip()
        or not isinstance(credential, str)
        or not credential.strip()
    ):
        raise ValueError(
            "Configure [turn].urls, [turn].username, and [turn].credential "
            "in Streamlit Secrets."
        )

    ice_servers.append(
        {"urls": urls, "username": username, "credential": credential}
    )
    return {"iceServers": ice_servers}, True


def show_image(image, caption):
    if "width" in signature(st.image).parameters:
        st.image(image, caption=caption, width="stretch")
    else:
        st.image(image, caption=caption, use_column_width=True)


def run_detection(image, confidence):
    with MODEL_LOCK:
        return load_model()(image, conf=confidence, verbose=False)[0]


def process_video(video_bytes, suffix, confidence, progress):
    with tempfile.TemporaryDirectory(prefix="arms_detection_") as directory:
        input_path = Path(directory) / ("input" + suffix)
        output_path = Path(directory) / "annotated.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            return None

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width -= width % 2
        height -= height % 2
        if width <= 0 or height <= 0:
            capture.release()
            return None

        frames_analyzed = 0
        detections = 0
        output_container = None
        try:
            output_container = av.open(str(output_path), mode="w")
            output_stream = output_container.add_stream(
                "libx264",
                rate=Fraction(str(fps)).limit_denominator(1001),
            )
            output_stream.width = width
            output_stream.height = height
            output_stream.pix_fmt = "yuv420p"
            output_stream.options = {"preset": "ultrafast", "crf": "23"}

            while True:
                success, frame = capture.read()
                if not success:
                    break

                prediction = run_detection(frame, confidence)
                annotated_frame = prediction.plot()
                if annotated_frame.shape[1] != width or annotated_frame.shape[0] != height:
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_frame = av.VideoFrame.from_ndarray(
                    annotated_frame,
                    format="bgr24",
                )
                for packet in output_stream.encode(video_frame):
                    output_container.mux(packet)
                frames_analyzed += 1
                if prediction.boxes is not None:
                    detections += len(prediction.boxes)
                if total_frames > 0:
                    progress.progress(
                        min(frames_analyzed / total_frames, 1.0),
                        text=f"Analyzed frame {frames_analyzed:,} of {total_frames:,}",
                    )
            for packet in output_stream.encode():
                output_container.mux(packet)
        finally:
            capture.release()
            if output_container is not None:
                output_container.close()

        if frames_analyzed == 0:
            return None
        progress.progress(1.0, text="Video analysis complete")
        return {
            "video": output_path.read_bytes(),
            "frames": frames_analyzed,
            "detections": detections,
        }


class LiveDetectionProcessor(VideoProcessorBase):
    def __init__(self, confidence=0.55):
        self.confidence = confidence

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        prediction = run_detection(image, self.confidence)
        return av.VideoFrame.from_ndarray(prediction.plot(), format="bgr24")


with st.sidebar:
    st.markdown('<div class="brand">SafeSight</div>', unsafe_allow_html=True)
    st.markdown("## Detection settings")
    st.caption("Configure the confidence threshold for this analysis.")
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.55,
        step=0.05,
        help="Detections below this confidence score are filtered out.",
    )
    st.divider()
    st.markdown("**Active model**")
    st.markdown(
        f'<div class="sidebar-model">{MODEL_DISPLAY_NAME}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="footer-note">Choose an image, video, or live camera feed to inspect.</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div class="hero-shell">
        <div class="hero-copy">
            <div class="hero-eyebrow"><span class="hero-status-dot"></span>SafeSight</div>
            <div class="hero-title">Arms Detection</div>
            <div class="hero-description">
                Inspect images, video clips, and live camera feeds in one focused detection workspace.
            </div>
            <div class="hero-tags">
                <span>IMAGE</span><span>VIDEO</span><span>LIVE CAMERA</span>
            </div>
        </div>
        <div class="hero-model-card">
            <div class="hero-model-icon">◈</div>
            <div class="hero-model-label">ACTIVE MODEL</div>
            <div class="hero-model-name">SafeSight's trained model</div>
            <div class="hero-model-note">by Anay &amp; Utkarsh</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

image_tab, video_tab, camera_tab = st.tabs(["Image", "Video", "Live camera"])

with image_tab:
    upload_column, result_column = st.columns([0.95, 1.25], gap="large")

    with upload_column:
        st.markdown('<div class="section-heading">1. Choose an image</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Supported formats: JPG and PNG</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="image_uploader",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            image_signature = sha256(uploaded_file.getvalue()).hexdigest()
            show_image(image, uploaded_file.name)
            analyze_clicked = st.button("Run detection", type="primary", key="image_detect")
        else:
            image = None
            image_signature = None
            analyze_clicked = False
            st.markdown(
                """
                <div class="empty-state">
                    <div>
                        <strong>Your image preview will appear here</strong>
                        Choose a JPG or PNG image to get started.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with result_column:
        st.markdown('<div class="section-heading">2. Detection results</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Annotated output and summary for the current image</div>',
            unsafe_allow_html=True,
        )

        if analyze_clicked and image is not None and image_signature is not None:
            with st.spinner("Analyzing image..."):
                prediction = run_detection(image, confidence)
                annotated_image = prediction.plot()[:, :, ::-1]
                st.session_state["detection_result"] = {
                    "signature": image_signature,
                    "count": len(prediction.boxes) if prediction.boxes is not None else 0,
                    "image": annotated_image,
                }

        detection_result = st.session_state.get("detection_result")
        if (
            detection_result is not None
            and image_signature is not None
            and detection_result["signature"] == image_signature
        ):
            metric_column, threshold_column = st.columns(2)
            with metric_column:
                st.metric("Objects detected", detection_result["count"])
            with threshold_column:
                st.metric("Confidence threshold", f"{confidence:.0%}")
            show_image(detection_result["image"], "Annotated detection output")
        else:
            st.markdown(
                """
                <div class="empty-state">
                    <div>
                        <strong>Results will appear here</strong>
                        Upload an image, then select “Run detection”.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with video_tab:
    st.markdown('<div class="section-heading">Analyze a video clip</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Upload an MP4, MOV, AVI, or MKV clip. Each frame is analyzed.</div>',
        unsafe_allow_html=True,
    )
    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "mov", "avi", "mkv"],
        label_visibility="collapsed",
        key="video_uploader",
    )

    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        video_signature = sha256(video_bytes).hexdigest()
        st.caption(f"Selected video: {uploaded_video.name}")
        if st.button("Run video detection", type="primary", key="video_detect"):
            progress = st.progress(0, text="Preparing video...")
            with st.spinner("Analyzing video frames..."):
                video_result = process_video(
                    video_bytes,
                    Path(uploaded_video.name).suffix.lower(),
                    confidence,
                    progress,
                )
            if video_result is None:
                st.error("The video could not be decoded or contains no readable frames.")
            else:
                video_result["signature"] = video_signature
                st.session_state["video_detection_result_h264"] = video_result

        video_result = st.session_state.get("video_detection_result_h264")
        if video_result is not None and video_result["signature"] == video_signature:
            frames_column, detections_column = st.columns(2)
            with frames_column:
                st.metric("Frames analyzed", video_result["frames"])
            with detections_column:
                st.metric("Detections across frames", video_result["detections"])
            st.video(video_result["video"], format="video/mp4")
            st.download_button(
                "Download annotated video",
                data=video_result["video"],
                file_name="annotated_video.mp4",
                mime="video/mp4",
                key="video_download",
            )
    else:
        st.markdown(
            """
            <div class="empty-state">
                <div>
                    <strong>Your annotated video will appear here</strong>
                    Upload a supported video clip to get started.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with camera_tab:
    st.markdown('<div class="section-heading">Live camera detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Allow camera access in your browser, then start the feed.</div>',
        unsafe_allow_html=True,
    )
    page_url = urlsplit(st.context.url)
    is_secure_origin = page_url.scheme == "https" or page_url.hostname in {
        "localhost",
        "127.0.0.1",
        "::1",
    }

    if is_secure_origin:
        rtc_configuration, turn_enabled = build_rtc_configuration()
        if not turn_enabled:
            st.info(
                "This connection is using STUN only. If the video stays black, "
                "configure a TURN relay in Streamlit Secrets."
            )
        camera_context = webrtc_streamer(
            key="live-camera-detection",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: LiveDetectionProcessor(confidence),
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration=rtc_configuration,
            async_processing=True,
        )
        if camera_context.video_processor is not None:
            camera_context.video_processor.confidence = confidence
    else:
        st.warning(
            "Live camera is blocked because this page is using HTTP on a local network address. "
            "Browsers require HTTPS for live camera access. You can capture a still photo below, "
            "or reopen the app over HTTPS to use the live feed."
        )
        captured_photo = st.camera_input("Capture a photo", key="camera_photo")
        if captured_photo is not None:
            camera_image = Image.open(captured_photo).convert("RGB")
            camera_signature = sha256(captured_photo.getvalue()).hexdigest()
            show_image(camera_image, "Camera capture")

            if st.button("Detect in captured photo", type="primary", key="camera_photo_detect"):
                with st.spinner("Analyzing camera capture..."):
                    prediction = run_detection(camera_image, confidence)
                    st.session_state["camera_photo_result"] = {
                        "signature": camera_signature,
                        "count": len(prediction.boxes) if prediction.boxes is not None else 0,
                        "image": prediction.plot()[:, :, ::-1],
                    }

            camera_result = st.session_state.get("camera_photo_result")
            if (
                camera_result is not None
                and camera_result["signature"] == camera_signature
            ):
                st.metric("Objects detected", camera_result["count"])
                show_image(camera_result["image"], "Detection result")
