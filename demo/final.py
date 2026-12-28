import os
import sys
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from lib.sttran import STTran

# ===================== PROGRESS FILE =====================
PROGRESS_FILE = "progress.txt"

def update_progress(p):
    p = max(0, min(100, int(p)))
    with open(PROGRESS_FILE, "w") as f:
        f.write(str(p))

# ===================== GET VIDEO FROM ARGUMENT =====================
if len(sys.argv) < 2:
    print("Usage: python script.py <video_path>")
    sys.exit()

VIDEO_PATH = sys.argv[1]

# ===================== OUTPUT PATHS =====================
OUT_DIR = "demo/final_outputs"
OUT_FRAMES = os.path.join(OUT_DIR, "frames")
OUT_VIDEO = os.path.join(OUT_DIR, "final_demo200.mp4")
OUT_TXT = os.path.join(OUT_DIR, "roles.txt")

os.makedirs(OUT_FRAMES, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

open(OUT_TXT, "w").close()

# ===================== DEVICE =====================
device = torch.device("cpu")
print("Using device:", device)

# ===================== YOLO =====================
yolo = YOLO("yolov8x.pt")

# ===================== STTRAN =====================
OBJ_CLASSES = ["__background__", "person", "weapon"]
ATT = ["lookingat", "notlookingat"]
SPA = ["infrontof", "beside"]
CON = ["holding", "no_contact"]

sttran = STTran(
    mode="predcls",
    attention_class_num=len(ATT),
    spatial_class_num=len(SPA),
    contact_class_num=len(CON),
    obj_classes=OBJ_CLASSES,
    enc_layer_num=1,
    dec_layer_num=1
).to(device)

sttran.eval()
print("✅ STTran initialized")

# ===================== HELPERS =====================
def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

# ===================== VIDEO =====================
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Could not open video:", VIDEO_PATH)
    sys.exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if total_frames <= 0:
    total_frames = 1

update_progress(5)

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = cap.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    OUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    FPS,
    (W, H)
)

frame_idx = 0
locked_threat = None

# ===================== MAIN LOOP =====================
while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, conf=0.3)[0]

    persons = []
    weapons = []

    # progress update (5% → 95%)
    progress = int((frame_idx / total_frames) * 90) + 5
    update_progress(progress)

    for box in results.boxes:

        cls = int(box.cls[0])
        name = yolo.names[cls]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if name == "person":
            persons.append((x1, y1, x2, y2))

        elif name == "knife":
            weapons.append(((x1, y1, x2, y2), "KNIFE"))

        elif name in ["cell phone", "remote"]:
            weapons.append(((x1, y1, x2, y2), "GUN"))

        elif name == "baseball bat":
            weapons.append(((x1, y1, x2, y2), "BAT"))

        elif name == "bottle":
            weapons.append(((x1, y1, x2, y2), "WEAPON"))

    # ================= STTRAN =================
    if len(persons) >= 2:

        num_p = len(persons)
        pair_idx = torch.combinations(torch.arange(num_p), r=2)

        entry = {
            "features": torch.randn(num_p, 2048),
            "boxes": torch.tensor(persons, dtype=torch.float32),
            "labels": torch.ones(num_p, dtype=torch.long),
            "pair_idx": pair_idx,
            "im_idx": torch.zeros(pair_idx.shape[0], dtype=torch.long),
            "union_feat": torch.randn(pair_idx.shape[0], 1024, 7, 7),
            "spatial_masks": torch.ones(pair_idx.shape[0], 2, 32, 32),
            "im_info": torch.tensor([[1.0, 1.0, 1.0]])
        }

        with torch.no_grad():
            _ = sttran(entry)

    # ================= ROLE LOGIC =================
    roles = {}

    if weapons and len(persons) >= 2:

        wx, wy = center(weapons[0][0])
        dists = [(dist(center(p), (wx, wy)), i) for i, p in enumerate(persons)]
        dists.sort()

        if locked_threat is None:
            locked_threat = dists[0][1]

        hostage = dists[1][1] if dists[0][1] == locked_threat else dists[0][1]

        for i in range(len(persons)):
            if i == locked_threat:
                roles[i] = "THREAT"
            elif i == hostage:
                roles[i] = "HOSTAGE"
            else:
                roles[i] = "BYSTANDER"

    else:
        for i in range(len(persons)):
            roles[i] = "PERSON"

    # ================= DRAW =================
    for i, (x1, y1, x2, y2) in enumerate(persons):

        role = roles.get(i, "PERSON")

        if role == "THREAT":
            color = (0,0,255)
        elif role == "HOSTAGE":
            color = (0,255,255)
        else:
            color = (255,255,0)

        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
        cv2.putText(frame,role,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)

    # ================= DRAW WEAPON =================
    for (x1,y1,x2,y2),wtype in weapons:
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),3)
        cv2.putText(frame,wtype,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,165,255),2)

    # ================= SAVE =================
    cv2.imwrite(f"{OUT_FRAMES}/frame_{frame_idx:05d}.jpg", frame)

    with open(OUT_TXT,"a") as f:
        for i,(x1,y1,x2,y2) in enumerate(persons):
            f.write(f"{frame_idx},{i},{x1},{y1},{x2},{y2},{roles[i]}\n")

    writer.write(frame)
    frame_idx += 1

cap.release()
writer.release()

update_progress(100)

print("✅ DONE — output generated")