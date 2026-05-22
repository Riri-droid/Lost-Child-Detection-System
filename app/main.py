from __future__ import annotations
import sys
import time
from pathlib import Path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

for path in [str(APP_DIR), str(WORKSPACE_ROOT)]:
    if path not in sys.path:
        sys.path.append(path)

import cv2
import numpy as np
import streamlit as st
from dotenv import load_dotenv

from alerts import AlertManager
from tracker import LostChildTracker
from ui import banner, card, inject_theme
from utils import (
    COLOR_NAMES,
    OperatorProfile,
    detect_profile_conflicts,
    merge_profiles,
    normalize_color_name,
    normalize_optional,
    parse_description,
    profile_to_text,
)


@st.cache_resource
def load_model(model_path: str):
    from ultralytics import YOLO

    return YOLO(model_path)


def init_state(outputs_dir: str) -> None:
    if "run" not in st.session_state:
        st.session_state.run = False
    if "cap" not in st.session_state:
        st.session_state.cap = None
    if "frame_index" not in st.session_state:
        st.session_state.frame_index = 0
    if "last_frame_time" not in st.session_state:
        st.session_state.last_frame_time = time.time()
    if "fps" not in st.session_state:
        st.session_state.fps = 0.0
    if "alert_manager" not in st.session_state:
        st.session_state.alert_manager = AlertManager(outputs_dir)
    if "tracker" not in st.session_state:
        st.session_state.tracker = None
    if "tracker_key" not in st.session_state:
        st.session_state.tracker_key = None


def open_capture(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return None
    return cap


def should_rerun() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


st.set_page_config(page_title="LostChild Detection System", layout="wide")
inject_theme()
load_dotenv(override=True)

outputs_dir = str(PROJECT_ROOT / "outputs")
init_state(outputs_dir)

st.sidebar.markdown("### System Controls")

model_default = str(PROJECT_ROOT / "yolov8n.pt")
model_path = st.sidebar.text_input("Model path", value=model_default)

st.sidebar.markdown("### CCTV Source")
uploaded = st.sidebar.file_uploader("Upload CCTV clip", type=["mp4", "avi", "mov", "mkv"])
if uploaded:
    uploads_dir = PROJECT_ROOT / "outputs" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(uploads_dir / uploaded.name)
    with open(video_path, "wb") as handle:
        handle.write(uploaded.read())
else:
    default_video = PROJECT_ROOT / "videos" / "mall.mp4"
    video_path = st.sidebar.text_input("Video path", value=str(default_video))
source = video_path

conf = st.sidebar.slider("Confidence", min_value=0.1, max_value=0.9, value=0.4, step=0.05)
iou = st.sidebar.slider("IoU", min_value=0.1, max_value=0.9, value=0.5, step=0.05)

tracker_config = "bytetrack.yaml"

reacquire_after_frames = st.sidebar.slider("Reacquire after frames", 5, 45, 15, 1)
reacquire_distance_threshold = st.sidebar.slider("Reacquire distance", 60, 250, 120, 5)
snapshot_after_frames = st.sidebar.slider("Snapshot after frames", 20, 120, 45, 5)
alert_after_frames = st.sidebar.slider("Alert after frames", 40, 200, 60, 5)

start_clicked = st.sidebar.button("Start Tracking", width='stretch')
stop_clicked = st.sidebar.button("Stop", width='stretch')

left_col, center_col = st.columns([1.2, 2.8])

with left_col:
    st.markdown("### Target Profile")
    color_options = ["Any"] + COLOR_NAMES
    upper_color = normalize_color_name(normalize_optional(st.selectbox("Upper clothing color", color_options)))
    lower_color = normalize_color_name(normalize_optional(st.selectbox("Lower clothing color", color_options)))
    backpack_color = normalize_color_name(normalize_optional(st.selectbox("Backpack color", color_options)))
    size_label = normalize_optional(st.selectbox("Approx size", ["Any", "small", "medium", "tall"]))
    age_group = normalize_optional(st.selectbox("Age category", ["Any", "child", "teen", "adult"]))
    gender = normalize_optional(st.selectbox("Gender", ["Any", "female", "male"]))
    description_text = st.text_area("Free text description", placeholder="Red hoodie, black pants, blue backpack")

    structured_profile = OperatorProfile(
        upper_color=upper_color,
        lower_color=lower_color,
        backpack_color=backpack_color,
        size_label=size_label,
        age_group=age_group,
        gender=gender,
        raw_text=description_text,
    )
    parsed_profile = parse_description(description_text or "")
    conflicts = detect_profile_conflicts(structured_profile, parsed_profile)
    profile = merge_profiles(structured_profile, parsed_profile)
    profile_text = profile_to_text(profile)

    if conflicts:
        banner("Conflicts between dropdowns and text: " + "; ".join(conflicts))

    zone_label = st.text_input("CCTV zone label", value="Primary corridor")

try:
    model = load_model(model_path)
except Exception as exc:
    st.error(f"Model load failed: {exc}")
    st.stop()

tracker_key = (
    model_path,
    conf,
    iou,
    tracker_config,
    reacquire_after_frames,
    reacquire_distance_threshold,
    snapshot_after_frames,
    alert_after_frames,
)

if st.session_state.tracker is None or st.session_state.tracker_key != tracker_key:
    st.session_state.tracker = LostChildTracker(
        model=model,
        conf=conf,
        iou=iou,
        tracker_config=tracker_config,
        reacquire_after_frames=reacquire_after_frames,
        reacquire_distance_threshold=float(reacquire_distance_threshold),
        snapshot_after_frames=snapshot_after_frames,
        alert_after_frames=alert_after_frames,
    )
    st.session_state.tracker_key = tracker_key

tracker = st.session_state.tracker
alert_manager = st.session_state.alert_manager
continue_stream = False

if start_clicked:
    st.session_state.run = True
    st.session_state.frame_index = 0
    st.session_state.last_frame_time = time.time()
    st.session_state.fps = 0.0
    tracker.update_profile(profile)
    alert_manager.reset_incident()
    if st.session_state.cap is not None:
        st.session_state.cap.release()
    st.session_state.cap = open_capture(source)

if stop_clicked:
    st.session_state.run = False
    if st.session_state.cap is not None:
        st.session_state.cap.release()
    st.session_state.cap = None

profile_key = (
    profile.upper_color,
    profile.lower_color,
    profile.backpack_color,
    profile.size_label,
    profile.age_group,
    profile.gender,
    profile.raw_text,
)
if st.session_state.get("profile_key") != profile_key:
    tracker.update_profile(profile)
    st.session_state.profile_key = profile_key

with center_col:
    if st.session_state.run:
        if st.session_state.cap is None:
            st.session_state.cap = open_capture(source)
        cap = st.session_state.cap
        if cap is None:
            st.warning("Unable to open video source")
            st.session_state.run = False
        else:
            ok, frame = cap.read()
            if not ok:
                st.warning("End of stream or frame read failed")
                st.session_state.run = False
                cap.release()
                st.session_state.cap = None
            else:
                now = time.time()
                dt = max(0.001, now - st.session_state.last_frame_time)
                st.session_state.fps = 1.0 / dt
                st.session_state.last_frame_time = now

                annotated, state = tracker.process_frame(
                    frame,
                    st.session_state.frame_index,
                    alert_manager,
                    zone_label,
                    profile_text,
                )
                st.session_state.frame_index += 1

                st.image(annotated, channels="BGR", width='stretch')
                continue_stream = True
    else:
        placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
        placeholder[:] = (15, 22, 35)
        cv2.putText(
            placeholder,
            "Awaiting live feed",
            (40, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (200, 200, 200),
            2,
        )
        st.image(placeholder, channels="BGR", width='stretch')

with left_col:
    state = tracker.state
    card("Target status", state.state, state.message)
    card("Target description", profile_text)

with center_col:
    if state.last_snapshot_path:
        st.markdown("### Snapshot")
        st.image(state.last_snapshot_path, use_container_width=True)
        if state.alert_error:
            st.warning(state.alert_error)

if st.session_state.run and continue_stream:
    time.sleep(0.02)
    should_rerun()