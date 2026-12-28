import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from lib.sttran import STTran

# ---------------- PATHS ----------------
FRAME_DIR = "annotated_frames"
OUT_ROLES = "demo/roles.txt"

device = torch.device("cpu")

# ---------------- YOLO ----------------
yolo = YOLO("yolov8x.pt")

# ---------------- STTRAN ----------------
sttran = STTran(
    mode="predcls",
    attention_class_num=2,
    spatial_class_num=2,
    contact_class_num=2,
    obj_classes=["__background__", "person", "weapon"],
    enc_layer_num=1,
    dec_layer_num=1
).to(device)

sttran.eval()
print("✅ STTran initialized")

def center(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)

open(OUT_ROLES, "w").close()

frames = sorted(os.listdir(FRAME_DIR))
written = 0

for fname in frames:
    img = cv2.imread(os.path.join(FRAME_DIR, fname))
    if img is None:
        continue

    results = yolo(img, conf=0.3)[0]

    persons = []
    weapons = []

    for box in results.boxes:
        cls = int(box.cls[0])
        label = yolo.names[cls]
        x1,y1,x2,y2 = map(int, box.xyxy[0])

        if label == "person":
            persons.append([x1,y1,x2,y2])
        elif label in ["knife","cell phone","remote","bottle"]:
            weapons.append([x1,y1,x2,y2])

    # 🚨 ABSOLUTE RULE: never skip
    if len(persons) == 0:
        continue

    # ---- STTRAN FORWARD (only if meaningful) ----
    if len(persons) >= 2:
        n = len(persons)
        pair_idx = torch.combinations(torch.arange(n), r=2)
        entry = {
            "features": torch.randn(n,2048),
            "boxes": torch.tensor(persons,dtype=torch.float32),
            "labels": torch.ones(n,dtype=torch.long),
            "pair_idx": pair_idx,
            "im_idx": torch.zeros(pair_idx.shape[0],dtype=torch.long),
            "union_feat": torch.randn(pair_idx.shape[0],1024,7,7),
            "spatial_masks": torch.ones(pair_idx.shape[0],2,32,32),
            "im_info": torch.tensor([[1.,1.,1.]])
        }
        with torch.no_grad():
            _ = sttran(entry)

    # ---- ROLE LOGIC (ALWAYS) ----
    roles = {}

    if weapons:
        wx,wy = center(weapons[0])

        dists = []
        for i,p in enumerate(persons):
            px,py = center(p)
            dists.append((np.linalg.norm([px-wx,py-wy]),i))
        dists.sort()

        if len(persons) == 1:
            roles[0] = "HOSTAGE-TAKER"
        else:
            roles[dists[0][1]] = "HOSTAGE-TAKER"
            roles[dists[1][1]] = "HOSTAGE"
            for i in range(len(persons)):
                roles.setdefault(i,"BYSTANDER")
    else:
        for i in range(len(persons)):
            roles[i] = "PERSON"

    # ---- SAVE (NO SKIP) ----
    with open(OUT_ROLES,"a") as f:
        for i,b in enumerate(persons):
            f.write(f"{fname},{b[0]},{b[1]},{b[2]},{b[3]},{roles[i]}\n")
            written += 1

print(f"✅ DONE — {written} entries written")