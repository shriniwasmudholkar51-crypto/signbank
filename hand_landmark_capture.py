import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "signs.csv")
os.makedirs(DATA_DIR, exist_ok=True)

if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        header = []
        for h in range(2):
            for i in range(21):
                header += [f"h{h}_x{i}", f"h{h}_y{i}", f"h{h}_z{i}"]
        header.append("label")
        writer.writerow(header)

label_map = {
    ord('1'): "ACCOUNT",
    ord('2'): "BALANCE",
    ord('3'): "WITHDRAW",
    ord('4'): "DEPOSIT",
    ord('o'): "OPEN_ACCOUNT",
    ord('c'): "CLOSE_ACCOUNT"
}

print("Press keys to save gestures (ESC to quit)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for h in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)

        key = cv2.waitKey(1) & 0xFF
        if key in label_map:
            row = []
            empty = [0.0] * 63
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

            while len(hands_data) < 2:
                hands_data.append(empty)

            row += hands_data[0] + hands_data[1]
            row.append(label_map[key])

            with open(CSV_PATH, "a", newline="") as f:
                csv.writer(f).writerow(row)

            print("Saved:", label_map[key])

    cv2.imshow("Data Collection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
