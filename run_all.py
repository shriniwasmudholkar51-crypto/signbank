# run_all.py
import os

# 1️⃣ Capture dataset (optional)
os.system("py hand_landmark_capture.py")

# 2️⃣ Train model
os.system("py train_model.py")

# 3️⃣ Run UI
os.system("py signbank_ui.py")
