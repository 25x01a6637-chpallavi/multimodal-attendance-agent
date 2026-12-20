import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = "https://googleapis.com"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

class VisionAnalyzer:
    def __init__(self, presence_threshold_sec=5.0, inactivity_limit_sec=10.0):
        ensure_model()
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=5,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

        self.presence_threshold = presence_threshold_sec
        self.inactivity_limit = inactivity_limit_sec
        self.first_seen_time = None
        self.attendance_marked = False
        self.attendance_timestamp = None
        self.last_timestamp_ms = 0

        self.prev_nose_pos = None
        self.last_movement_time = time.time()

    def rotate_frame(self, frame, rotation_angle):
        if rotation_angle == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation_angle == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif rotation_angle == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def process_frame(self, frame, rotation_angle=0):
        frame = self.rotate_frame(frame, rotation_angle)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        results = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        h, w, _ = frame.shape

        face_count = 0
        focused_faces = 0
        inactivity_sec = 0.0

        if results.face_landmarks:
            face_count = len(results.face_landmarks)

            if self.first_seen_time is None:
                self.first_seen_time = time.time()
            elif not self.attendance_marked and (time.time() - self.first_seen_time >= self.presence_threshold):
                self.attendance_marked = True
                self.attendance_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

            primary_nose = results.face_landmarks[0][1]
            curr_pos = np.array([primary_nose.x, primary_nose.y])
            if self.prev_nose_pos is not None:
                movement = np.linalg.norm(curr_pos - self.prev_nose_pos)
                if movement > 0.008:
                    self.last_movement_time = time.time()
            self.prev_nose_pos = curr_pos
            inactivity_sec = round(time.time() - self.last_movement_time, 1)

            for landmarks in results.face_landmarks:
                nose = landmarks[1]
                left_cheek = landmarks[234]
                right_cheek = landmarks[454]
                forehead = landmarks[10]
                chin = landmarks[152]

                # Yaw check (left/right)
                dist_left = abs(nose.x - left_cheek.x)
                dist_right = abs(right_cheek.x - nose.x)
                yaw_ratio = dist_left / (dist_right + 1e-6)

                # Pitch check (up/down)
                dist_top = abs(nose.y - forehead.y)
                dist_bottom = abs(chin.y - nose.y)
                pitch_ratio = dist_top / (dist_bottom + 1e-6)

                is_active = inactivity_sec < self.inactivity_limit
                is_focused = (0.55 <= yaw_ratio <= 1.8) and (0.6 <= pitch_ratio <= 1.7) and is_active

                if is_focused:
                    focused_faces += 1

                xs = [int(lm.x * w) for lm in landmarks]
                ys = [int(lm.y * h) for lm in landmarks]
                color = (0, 255, 0) if is_focused else (0, 165, 255)
                label = "Engaged" if is_focused else ("Inactive" if not is_active else "Distracted")

                cv2.rectangle(frame, (min(xs), min(ys)), (max(xs), max(ys)), color, 2)
                cv2.putText(frame, label, (min(xs), min(ys) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            self.first_seen_time = None
            self.prev_nose_pos = None

        visual_score = int((focused_faces / face_count) * 100) if face_count > 0 else 0
        return frame, face_count, visual_score, self.attendance_marked, self.attendance_timestamp, inactivity_sec
