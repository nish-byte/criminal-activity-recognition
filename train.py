import cv2
import torch
import numpy as np
from ultralytics import YOLO
from lib.sttran import STTran

# ================= CONFIG =================
VIDEO_PATH = "test.mp4"
YOLO_MODEL = "yolov8x.pt"

OBJ_CLASSES = ["__background__", "person", "weapon"]
ATT_CLASSES = ["lookingat", "notlookingat"]
SPA_CLASSES = ["infrontof", "beside"]
CON_CLASSES = ["holding", "no_contact"]

device = torch.device("cpu")
print("Using device:", device)

# ================= LOAD MODELS =================
yolo = YOLO(YOLO_MODEL)

sttran = STTran(
    mode="predcls",
    attention_class_num=len(ATT_CLASSES),
    spatial_class_num=len(SPA_CLASSES),
    contact_class_num=len(CON_CLASSES),
    obj_classes=OBJ_CLASSES,
    enc_layer_num=1,
    dec_layer_num=1
).to(device)

sttran.eval()
print("✅ STTran initialized")

# ================= HELPERS =================
def center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

# ================= STATE (THREAT LOCK) =================
LOCKED_THREAT_ID = None   # 🔒 persists across frames

# ================= VIDEO =================
cap = cv2.VideoCapture(VIDEO_PATH)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, conf=0.3)[0]

    persons = []
    weapons = []  # ((box), type)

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

        elif name == "bottle":
            weapons.append(((x1, y1, x2, y2), "WEAPON"))

    # ================= STTran FORWARD =================
    if len(persons) >= 2:
        num_p = len(persons)
        pair_idx = torch.combinations(
            torch.arange(num_p, device=device), r=2
        )
        num_pairs = pair_idx.shape[0]

        entry = {
            "features": torch.randn(num_p, 2048, device=device),
            "boxes": torch.tensor(persons, dtype=torch.float32, device=device),
            "labels": torch.ones(num_p, dtype=torch.long, device=device),
            "pair_idx": pair_idx,
            "im_idx": torch.zeros(num_pairs, dtype=torch.long, device=device),
            "union_feat": torch.randn(num_pairs, 1024, 7, 7, device=device),
            "spatial_masks": torch.ones(num_pairs, 2, 32, 32, device=device),
            "im_info": torch.tensor([[1.0, 1.0, 1.0]], device=device)
        }

        with torch.no_grad():
            _ = sttran(entry)

    # ================= ROLE LOGIC (LOCKED) =================
    roles = {}

    if weapons and persons:
        wx, wy = center(weapons[0][0])

        # 🔒 If threat not yet locked → assign once
        if LOCKED_THREAT_ID is None or LOCKED_THREAT_ID >= len(persons):
            dists = [(distance(center(p), (wx, wy)), i) for i, p in enumerate(persons)]
            dists.sort()
            LOCKED_THREAT_ID = dists[0][1]

        # Assign hostage = closest OTHER person
        dists = []
        for i, p in enumerate(persons):
            if i == LOCKED_THREAT_ID:
                continue
            dists.append((distance(center(p), (wx, wy)), i))

        dists.sort()
        hostage = dists[0][1] if dists else None

        for i in range(len(persons)):
            if i == LOCKED_THREAT_ID:
                roles[i] = "THREAT"
            elif i == hostage:
                roles[i] = "HOSTAGE"
            else:
                roles[i] = "BYSTANDER"
    else:
        for i in range(len(persons)):
            roles[i] = "PERSON"

    # ================= DRAW PERSONS =================
    for i, (x1, y1, x2, y2) in enumerate(persons):
        role = roles.get(i, "PERSON")

        if role == "THREAT":
            color = (0, 0, 255)        # RED
        elif role == "HOSTAGE":
            color = (0, 255, 255)      # YELLOW
        else:
            color = (255, 255, 0)      # CYAN

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame, role,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
        )

    # ================= DRAW WEAPONS (ORANGE) =================
    for (x1, y1, x2, y2), wtype in weapons:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 3)
        cv2.putText(
            frame, wtype,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 165, 255), 2
        )

    cv2.imshow("YOLO + STTran (Locked Threat Demo)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

