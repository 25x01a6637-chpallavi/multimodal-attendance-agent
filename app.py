import time
import tempfile
import cv2
import pandas as pd
import streamlit as st
from vision_module import VisionAnalyzer
from audio_module import analyze_audio_file, capture_live_mic_activity
from agent_engine import evaluate_session

st.set_page_config(page_title="Multimodal Attendance & Engagement Agent", layout="wide")
st.title("🎓 Multimodal Attendance & Engagement Agent")

# Sidebar Configuration
st.sidebar.header("1. Input Source")
source_mode = st.sidebar.radio("Select Video Source", ["Live Webcam", "Recorded Video File"])

rotation_label = st.sidebar.selectbox(
    "Camera Orientation / Rotation",
    ["0° (Normal)", "90° Clockwise", "270° (90° Counter-Clockwise)", "180° (Upside Down)"]
)
rotation_map = {
    "0° (Normal)": 0,
    "90° Clockwise": 90,
    "270° (90° Counter-Clockwise)": 270,
    "180° (Upside Down)": 180
}
rotation_angle = rotation_map[rotation_label]

run_session = st.sidebar.checkbox("Start Session Analysis", value=False)

uploaded_video = None
if source_mode == "Recorded Video File":
    uploaded_video = st.sidebar.file_uploader("Upload Classroom Video (.mp4 / .avi)", type=["mp4", "avi", "mov"])

st.sidebar.header("2. Audio Mode")
audio_mode = st.sidebar.radio("Select Audio Input", ["Live Microphone", "Uploaded Audio File", "Simulated Baseline"])
uploaded_audio = None
if audio_mode == "Uploaded Audio File":
    uploaded_audio = st.sidebar.file_uploader("Upload Session Audio (.wav / .mp3)", type=["wav", "mp3"])

st.sidebar.header("3. Agent Thresholds")
presence_sec = st.sidebar.slider("Attendance Presence Threshold (sec)", 2, 15, 5)
inactivity_sec_limit = st.sidebar.slider("Inactivity Alert Threshold (sec)", 5, 30, 10)

# Pre-process uploaded audio if selected
file_audio_score = 50
if audio_mode == "Uploaded Audio File" and uploaded_audio is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_audio.read())
        file_audio_score, _ = analyze_audio_file(tmp.name)

# Session State Initialization
if "session_logs" not in st.session_state:
    st.session_state.session_logs = []

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Classroom Vision Stream")
    frame_placeholder = st.empty()

with col2:
    st.subheader("Live Attendance & Engagement Insights")
    attendance_box = st.empty()
    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    overall_metric = kpi_col1.empty()
    visual_metric = kpi_col2.empty()
    audio_metric = kpi_col3.empty()

    suggestion_box = st.empty()
    pacing_box = st.empty()
    chart_placeholder = st.empty()

if run_session:
    cap = None
    if source_mode == "Live Webcam":
        cap = cv2.VideoCapture(0)
    elif source_mode == "Recorded Video File" and uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        cap = cv2.VideoCapture(tfile.name)
    else:
        st.warning("Please upload a video file in the sidebar first.")

    if cap is not None and cap.isOpened():
        analyzer = VisionAnalyzer(
            presence_threshold_sec=presence_sec,
            inactivity_limit_sec=inactivity_sec_limit
        )
        frame_counter = 0
        current_audio_score = file_audio_score

        while run_session and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.info("Video stream ended.")
                break

            processed_frame, faces, v_score, is_present, att_time, inactivity = analyzer.process_frame(
                frame, rotation_angle=rotation_angle
            )

            # Sample live mic every 15 frames to keep video smooth
            if audio_mode == "Live Microphone" and frame_counter % 15 == 0:
                current_audio_score, _ = capture_live_mic_activity(duration=0.4)
            elif audio_mode == "Simulated Baseline":
                current_audio_score = 60

            scores_so_far = [row["Overall_Score"] for row in st.session_state.session_logs]
            agent_out = evaluate_session(v_score, current_audio_score, faces, inactivity, scores_so_far)

            # Render Video
            frame_placeholder.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), channels="RGB")

            # Render Attendance
            if is_present:
                attendance_box.success(f"✅ Attendance Confirmed at **{att_time}** | Active Faces: **{faces}**")
            else:
                attendance_box.warning(f"⏳ Verifying sustained presence ({presence_sec}s required)...")

            # Render KPIs
            overall_metric.metric("Engagement", f"{agent_out['overall_score']}%")
            visual_metric.metric("Visual Focus", f"{v_score}%")
            audio_metric.metric("Audio Activity", f"{current_audio_score}%")

            # Render AI Suggestions & Pacing
            suggestion_box.info(f"💡 **AI Suggestion ({agent_out['status']}):** {agent_out['suggestion']}")
            pacing_box.caption(f"📊 **Session Dynamics:** {agent_out['pacing_note']} | Inactivity: {inactivity}s")

            # Record Analytics
            st.session_state.session_logs.append({
                "Timestamp": time.strftime("%H:%M:%S"),
                "Faces_Detected": faces,
                "Attendance_Marked": is_present,
                "Visual_Score": v_score,
                "Audio_Score": current_audio_score,
                "Overall_Score": agent_out["overall_score"],
                "Status": agent_out["status"],
                "Attention_Drop": agent_out["attention_drop"],
                "Interaction_Peak": agent_out["interaction_peak"]
            })

            recent_df = pd.DataFrame(st.session_state.session_logs[-50:])
            chart_placeholder.line_chart(recent_df.set_index("Timestamp")[["Overall_Score", "Visual_Score", "Audio_Score"]])
            frame_counter += 1

        cap.release()
else:
    st.info("Configure your video/audio source in the sidebar and check **'Start Session Analysis'**.")

# Session Analytics & Report Export
if st.session_state.session_logs:
    st.divider()
    st.subheader("📑 Post-Session Student Analytics")
    full_df = pd.DataFrame(st.session_state.session_logs)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Avg Session Engagement", f"{int(full_df['Overall_Score'].mean())}%")
    s2.metric("Peak Engagement", f"{int(full_df['Overall_Score'].max())}%")
    s3.metric("Attention Drops Flagged", int(full_df["Attention_Drop"].sum()))
    s4.metric("Interaction Peaks", int(full_df["Interaction_Peak"].sum()))

    st.download_button(
        label="📥 Download Complete Session & Attendance Report (CSV)",
        data=full_df.to_csv(index=False),
        file_name="multimodal_session_analytics.csv",
        mime="text/csv"
    )
