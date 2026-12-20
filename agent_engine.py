def evaluate_session(visual_score, audio_score, face_count, inactivity_sec, history):
    overall_score = int((0.65 * visual_score) + (0.35 * audio_score))

    attention_drop = False
    interaction_peak = overall_score >= 85
    pacing_note = "Steady classroom rhythm."

    if len(history) >= 10:
        recent_avg = sum(history[-5:]) / 5
        earlier_avg = sum(history[-10:-5]) / 5
        if earlier_avg - recent_avg >= 20:
            attention_drop = True
            pacing_note = "Sudden attention drop detected over recent interval."
        elif recent_avg > 75:
            pacing_note = "High interaction peak — strong student responsiveness."

    if face_count == 0:
        status = "No Participants Detected"
        suggestion = "Check camera angle or wait for students to enter the frame."
    elif inactivity_sec >= 10.0:
        status = "Prolonged Inactivity"
        suggestion = "Students appear static/unresponsive. Ask a direct question or prompt a quick stretch."
    elif attention_drop or overall_score < 45:
        status = "Low Engagement / Attention Drop"
        suggestion = "Engagement dropped. Trigger a live poll, interactive Q&A, or switch to a visual example."
    elif 45 <= overall_score < 75:
        status = "Moderate Engagement"
        suggestion = "Moderate focus. Summarize key points and check for questions before moving on."
    else:
        status = "High Engagement"
        suggestion = "Strong focus and participation. Maintain current teaching pace."

    return {
        "overall_score": overall_score,
        "status": status,
        "suggestion": suggestion,
        "attention_drop": attention_drop,
        "interaction_peak": interaction_peak,
        "pacing_note": pacing_note
    }
