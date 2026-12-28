import cv2
import os

# -------- CONFIG --------
FRAME_DIR = "demo/output_frames"
OUT_VIDEO = "demo/final_output_video.mp4"
FPS = 25
# ------------------------

frames = sorted([
    f for f in os.listdir(FRAME_DIR)
    if f.endswith(".jpg")
])

assert len(frames) > 0, "❌ No frames found in output_frames"

first_frame = cv2.imread(os.path.join(FRAME_DIR, frames[0]))
h, w, _ = first_frame.shape

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video = cv2.VideoWriter(OUT_VIDEO, fourcc, FPS, (w, h))

for fname in frames:
    img_path = os.path.join(FRAME_DIR, fname)
    frame = cv2.imread(img_path)
    if frame is None:
        continue
    video.write(frame)

video.release()
print(f"✅ Video saved as {OUT_VIDEO}")