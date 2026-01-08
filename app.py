import cv2
import pickle
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response
from collections import deque

app = Flask(__name__)

# ================= LOAD MODEL =================
with open("model/signbank_model.pkl", "rb") as f:
    model = pickle.load(f)

# ================= MEDIAPIPE ==================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
latest_gesture = "Waiting..."

EXPECTED_FEATURES = 126  # 21 landmarks * 3 * 2 hands
cap = cv2.VideoCapture(0)

# prediction smoothing
predictions = deque(maxlen=10)

# ================= ROUTES =====================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/detect")
def detect_page():
    return render_template("detect.html")

@app.route("/about")
def about_page():
    return render_template("about.html")

@app.route("/exit")
def exit_page():
    return render_template("exit.html")

@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"

    )
@app.route("/get_gesture")
def get_gesture():
    return {"gesture": latest_gesture}


# ================= CORE FUNCTION =================
def generate_frames():
    global latest_gesture

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture_text = "Waiting..."

        if results.multi_hand_landmarks:
            hands_data = []
            empty = [0.0] * 63

            for hand_landmarks in results.multi_hand_landmarks:
                base = hand_landmarks.landmark[0]
                temp = []
                for lm in hand_landmarks.landmark:
                    temp.extend([
                        lm.x - base.x,
                        lm.y - base.y,
                        lm.z - base.z
                    ])
                hands_data.append(temp)
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            while len(hands_data) < 2:
                hands_data.append(empty)

            final_features = hands_data[0] + hands_data[1]

            if len(final_features) == EXPECTED_FEATURES:
                pred = model.predict([final_features])[0]
                predictions.append(pred)

                gesture_text = max(set(predictions), key=predictions.count)

        latest_gesture = gesture_text

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )

# ================= RUN =================
#if __name__ == "__main__":
 #   app.run(debug=True)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
