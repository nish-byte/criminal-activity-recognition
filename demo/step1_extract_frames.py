import cv2
import os

# ================= CONFIG =================
VIDEO_PATH = "test.mp4"          # your input video
OUT_DIR = "annotated_frames"     # frames output folder
FRAME_GAP = 1                    # save every frame (keep 1)
# ========================================

os.makedirs(OUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Could not open video:", VIDEO_PATH)
    exit()

frame_id = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_id % FRAME_GAP == 0:
        fname = f"frame_{frame_id:05d}.jpg"
        cv2.imwrite(os.path.join(OUT_DIR, fname), frame)
        saved += 1

    frame_id += 1

cap.release()
print(f"✅ Extracted {saved} frames into '{OUT_DIR}/'")