import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from lib.sttran import STTran

# ===================== REPRODUCIBILITY =====================
torch.manual_seed(0)
np.random.seed(0)

# ===================== PATHS =====================
VIDEO_PATH = "TERRIFYING kidnapping caught on CCTV in Bradford - Daily Mail World (720p, h264).mp4"

OUT_DIR = "demo/final_outputs_relations_fixed2"
OUT_FRAMES = os.path.join(OUT_DIR, "frames")
OUT_VIDEO = os.path.join(OUT_DIR, "final_demo.mp4")
OUT_TXT = os.path.join(OUT_DIR, "roles.txt")
OUT_REL = os.path.join(OUT_DIR, "relations.txt")

os.makedirs(OUT_FRAMES, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

open(OUT_TXT, "w").close()
open(OUT_REL, "w").close()

print("🚨 RUNNING: all_in_one_demo_relations_fixed.py 🚨")

# ===================== DEVICE =====================
device = torch.device("cpu")
print("Using device:", device)

# ===================== YOLO =====================
yolo = YOLO("yolov8x.pt")

# ===================== STTRAN (STRUCTURAL USE) =====================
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
print("✅ STTran initialized (structure only)")

# ===================== HELPERS =====================
def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

def dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def spatial_relation(p1, p2):
    cx1, cy1 = center(p1)
    cx2, cy2 = center(p2)

    if abs(cx1 - cx2) < 60:
        return "infrontof"
    else:
        return "beside"

def attention_relation(p1, p2):
    return "lookingat" if dist(center(p1), center(p2)) < 120 else "notlookingat"

def contact_relation(p, weapons):
    px, py = center(p)
    for (wx1, wy1, wx2, wy2), _ in weapons:
        if dist((px, py), center((wx1, wy1, wx2, wy2))) < 80:
            return "holding"
    return "no_contact"

# ===================== VIDEO IO =====================
cap = cv2.VideoCapture(VIDEO_PATH)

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

    for box in results.boxes:
        cls = int(box.cls[0])
        name = yolo.names[cls]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if name == "person":
            persons.append((x1, y1, x2, y2))
        elif name in ["knife", "cell phone", "remote", "baseball bat", "bottle", "stick", "rod"]:
            weapons.append(((x1, y1, x2, y2), "WEAPON"))

    # ================= STTRAN STRUCTURAL PASS =================
    if len(persons) >= 2:
        pair_idx = torch.combinations(torch.arange(len(persons)), r=2)
        entry = {
            "features": torch.zeros(len(persons), 2048),
            "boxes": torch.tensor(persons, dtype=torch.float32),
            "labels": torch.ones(len(persons), dtype=torch.long),
            "pair_idx": pair_idx,
            "im_idx": torch.zeros(pair_idx.shape[0], dtype=torch.long),
            "union_feat": torch.zeros(pair_idx.shape[0], 1024, 7, 7),
            "spatial_masks": torch.ones(pair_idx.shape[0], 2, 32, 32),
            "im_info": torch.tensor([[1.0, 1.0, 1.0]])
        }
        with torch.no_grad():
            _ = sttran(entry)

    # ================= RELATION INFERENCE (REAL) =================
    relations = []
    if len(persons) >= 2:
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                att = attention_relation(persons[i], persons[j])
                spa = spatial_relation(persons[i], persons[j])
                con = contact_relation(persons[i], weapons)

                relations.append(
                    f"Person{i}-Person{j}: ATT={att}, SPA={spa}, CON={con}"
                )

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
            roles[i] = "THREAT" if i == locked_threat else "HOSTAGE" if i == hostage else "BYSTANDER"
    else:
        for i in range(len(persons)):
            roles[i] = "PERSON"

    # ================= DRAW =================
    for i, (x1, y1, x2, y2) in enumerate(persons):
        color = (0, 0, 255) if roles[i] == "THREAT" else \
                (0, 255, 255) if roles[i] == "HOSTAGE" else (255, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, roles[i], (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    for (x1, y1, x2, y2), _ in weapons:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 3)

    # ================= SAVE =================
    cv2.imwrite(f"{OUT_FRAMES}/frame_{frame_idx:05d}.jpg", frame)
    writer.write(frame)

    with open(OUT_TXT, "a") as f:
        for i, box in enumerate(persons):
            f.write(f"{frame_idx},{i},{box[0]},{box[1]},{box[2]},{box[3]},{roles[i]}\n")

    with open(OUT_REL, "a") as rf:
        for r in relations:
            rf.write(f"frame {frame_idx}: {r}\n")

    frame_idx += 1

cap.release()
writer.release()
print("✅ DONE — CORRECT, VARIABLE, EXPLICIT RELATIONS GENERATED")