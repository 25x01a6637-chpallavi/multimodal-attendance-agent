# 🎓 Multimodal Attendance & Engagement Agent

An offline, privacy-preserving AI classroom assistant that automates attendance tracking and evaluates real-time student engagement using computer vision, audio analysis, and rule-based reasoning.

## 🚀 Features
* **Automated Attendance Tracking:** Uses MediaPipe Face Landmarker to verify sustained presence before logging timestamped attendance.
* **Visual Engagement Analysis:** Tracks head pose (yaw/pitch) and movement/inactivity duration to detect focus vs. distraction.
* **Audio Signal Processing:** Uses Librosa and SoundDevice to measure live or recorded vocal activity without storing raw audio.
* **Rule-Based AI Teaching Suggestions:** Generates actionable instructor prompts for attention drops, inactivity, and pacing.
* **Interactive Dashboard & Export:** Real-time Streamlit interface with engagement trend charts and downloadable CSV reports.

## 🛠️ Tech Stack
* **Language:** Python 3.8+
* **Computer Vision:** OpenCV, MediaPipe Tasks API
* **Audio Processing:** Librosa, SoundDevice, SoundFile
* **Dashboard & Analytics:** Streamlit, Pandas, NumPy

## ⚙️ How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the application:
   ```bash
   streamlit run app.py
   ```
