import time

# Shared variables
latest_gesture = "Detecting..."
latest_status = "No Hand"

def start_detection():
    global latest_gesture, latest_status

    # 🔴 TEMP DEMO LOOP
    # We will replace this with your real OpenCV code
    gestures = ["Detecting...", "BALANCE", "WITHDRAW", "DEPOSIT"]

    i = 0
    while True:
        if i == 0:
            latest_status = "No Hand"
        else:
            latest_status = "Hand Detected"

        latest_gesture = gestures[i]
        i = (i + 1) % len(gestures)
        time.sleep(2)
