import cv2
import mediapipe as mp
import pickle
import numpy as np
from collections import deque

with open("model/signbank_model.pkl", "rb") as f:
    model = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
predictions = deque(maxlen=10)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    text = "Detecting..."

    if result.multi_hand_landmarks:
        hands_data = []
        for h in result.multi_hand_landmarks:
            base = h.landmark[0]
            temp = []
            for lm in h.landmark:
                temp += [
                    lm.x - base.x,
                    lm.y - base.y,
                    lm.z - base.z
                ]
            hands_data.append(temp)
            mp_draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)

        while len(hands_data) < 2:
            hands_data.append([0.0] * 63)

        final = hands_data[0] + hands_data[1]
        pred = model.predict([final])[0]
        predictions.append(pred)

        text = max(set(predictions), key=predictions.count)

    cv2.putText(frame, f"Gesture: {text}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("SignBank UI", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
