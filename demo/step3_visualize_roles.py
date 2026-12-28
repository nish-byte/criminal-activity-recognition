import os
import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- PATHS ----------------
FRAME_DIR = "annotated_frames"
ROLES_FILE = "demo/roles.txt"
OUT_DIR = "demo/output_frames"

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- YOLO ----------------
yolo = YOLO("yolov8x.pt")

# ---------------- COLORS ----------------
COLOR_THREAT = (0, 0, 255)       # Red
COLOR_HOSTAGE = (0, 255, 255)    # Yellow
COLOR_OTHER = (255, 255, 0)      # Cyan
COLOR_WEAPON = (0, 165, 255)     # ORANGE

# ---------------- LOAD ROLES ----------------
roles_by_frame = {}

with open(ROLES_FILE) as f:
    for line in f:
        fname, x1, y1, x2, y2, role = line.strip().split(",")
        box = list(map(int, [x1, y1, x2, y2]))
        roles_by_frame.setdefault(fname, []).append((box, role))

print(f"Loaded roles for {len(roles_by_frame)} frames")

# ---------------- MAIN ----------------
for fname in sorted(os.listdir(FRAME_DIR)):
    img_path = os.path.join(FRAME_DIR, fname)
    img = cv2.imread(img_path)
    if img is None:
        continue

    # ---- DRAW PERSON ROLES ----
    if fname in roles_by_frame:
        for (x1, y1, x2, y2), role in roles_by_frame[fname]:
            if role == "HOSTAGE-TAKER":
                color = COLOR_THREAT
            elif role == "HOSTAGE":
                color = COLOR_HOSTAGE
            else:
                color = COLOR_OTHER

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img, role,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2
            )

    # ---- RUN YOLO AGAIN FOR WEAPONS ----
    results = yolo(img, conf=0.25)[0]

    for box in results.boxes:
        cls = int(box.cls[0])
        label = yolo.names[cls]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "knife":
            wlabel = "KNIFE"
        elif label in ["cell phone", "remote"]:
            wlabel = "GUN"
        elif label == "bottle":
            wlabel = "WEAPON"
        else:
            continue

        cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_WEAPON, 3)
        cv2.putText(
            img, wlabel,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, COLOR_WEAPON, 2
        )

    cv2.imwrite(os.path.join(OUT_DIR, fname), img)

print("✅ Annotated frames with PERSON + WEAPON saved to demo/output_frames/")