import librosa
import numpy as np
import sounddevice as sd

def analyze_audio_file(audio_path):
    """Analyzes a recorded audio file for vocal activity."""
    y, sr = librosa.load(audio_path, sr=16000)
    rms = librosa.feature.rms(y=y)[0]
    speech_frames = np.sum(rms > 0.015)
    speech_ratio = speech_frames / len(rms) if len(rms) > 0 else 0
    audio_score = min(100, int(speech_ratio * 150))
    return audio_score, round(speech_ratio * 100, 1)

def capture_live_mic_activity(duration=0.4, sr=16000):
    """Captures a brief live microphone sample to measure classroom vocal energy."""
    try:
        audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        rms = float(np.sqrt(np.mean(np.square(audio))))
        audio_score = min(100, int((rms / 0.05) * 100))
        return audio_score, round(rms, 4)
    except Exception:
        return 50, 0.0
