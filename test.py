import os
import copy
import numpy as np
np.set_printoptions(precision=4)

import torch

from dataloader.hostage_ag import HostageAG as AG
from lib.config import Config
from lib.evaluation_recall import BasicSceneGraphEvaluator
from lib.object_detector import detector
from lib.sttran import STTran

# ---------------- DEVICE (FORCE CPU TO MATCH TRAINING) ----------------
device = torch.device("cpu")
print("Using device:", device)


# ---------------- CUSTOM COLLATE FN ----------------
def cuda_collate_fn(batch):
    """
    Batch elements similar to HostageAG's collate:
      - im_data  -> stacked tensor [B, 3, H, W]
      - im_info  -> stacked tensor [B, 3]
      - gt_boxes -> list of [N_i, 5] tensors
      - num_boxes-> list of [1] tensors
      - idx_list -> list of frame_keys (strings)
    """
    im_datas = []
    im_infos = []
    gt_boxes_list = []
    num_boxes_list = []
    idx_list = []

    for im_data, im_info, gt_boxes, num_boxes, frame_key in batch:
        im_datas.append(im_data)
        im_infos.append(im_info)
        gt_boxes_list.append(gt_boxes)
        num_boxes_list.append(num_boxes)
        idx_list.append(frame_key)

    im_datas = torch.stack(im_datas, dim=0)   # [B, 3, H, W]
    im_infos = torch.stack(im_infos, dim=0)   # [B, 3]

    return im_datas, im_infos, gt_boxes_list, num_boxes_list, idx_list


# ---------------- CONFIG ----------------
conf = Config()
print("mode :", conf.mode)
for k in conf.args:
    print(k, ":", conf.args[k])


# ---------------- DATASET & DATALOADER ----------------
AG_dataset = AG(
    mode="test",
    datasize=conf.datasize,
    data_path=conf.data_path,
    filter_nonperson_box_frame=True,
    filter_small_box=False if conf.mode == "predcls" else True,
)

dataloader = torch.utils.data.DataLoader(
    AG_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    collate_fn=cuda_collate_fn,
    pin_memory=False,
)

print(f"[HostageAG] Test images: {len(AG_dataset)}")


# ---------------- DETECTOR ----------------
# NOTE: detector internally sets self.device = cpu and moves tensors there.
object_detector = detector(
    train=False,
    object_classes=AG_dataset.object_classes,
    use_SUPPLY=True,
    mode=conf.mode,
)
object_detector.eval()
print("Detector device:", object_detector.device if hasattr(object_detector, "device") else "unknown")


# ---------------- STTran MODEL ----------------
model = STTran(
    mode=conf.mode,
    attention_class_num=len(AG_dataset.attention_relationships),
    spatial_class_num=len(AG_dataset.spatial_relationships),
    contact_class_num=len(AG_dataset.contacting_relationships),
    obj_classes=AG_dataset.object_classes,
    enc_layer_num=conf.enc_layer,
    dec_layer_num=conf.dec_layer,
).to(device)
model.eval()


# ---------------- LOAD CKPT ----------------
ckpt_path = conf.model_path

# If not set in config, automatically take the last model_*.tar in save_path
if ckpt_path is None:
    ckpt_dir = conf.save_path
    cand = []
    if os.path.isdir(ckpt_dir):
        for f in os.listdir(ckpt_dir):
            if f.startswith("model_") and f.endswith(".tar"):
                cand.append(f)
    if len(cand) == 0:
        raise FileNotFoundError(
            f"No checkpoints found in {ckpt_dir}. "
            f"Train first or set conf.model_path manually."
        )
    cand = sorted(cand)  # model_0.tar ... model_9.tar
    ckpt_path = os.path.join(ckpt_dir, cand[-1])

print("Loading checkpoint from:", ckpt_path)
ckpt = torch.load(ckpt_path, map_location=device)
model.load_state_dict(ckpt["state_dict"], strict=False)
print("*" * 50)
print("CKPT {} is loaded".format(ckpt_path))


# ---------------- EVALUATORS ----------------
evaluator_with = BasicSceneGraphEvaluator(
    mode=conf.mode,
    AG_object_classes=AG_dataset.object_classes,
    AG_all_predicates=AG_dataset.relationship_classes,
    AG_attention_predicates=AG_dataset.attention_relationships,
    AG_spatial_predicates=AG_dataset.spatial_relationships,
    AG_contacting_predicates=AG_dataset.contacting_relationships,
    iou_threshold=0.5,
    constraint="with",
)

evaluator_semi = BasicSceneGraphEvaluator(
    mode=conf.mode,
    AG_object_classes=AG_dataset.object_classes,
    AG_all_predicates=AG_dataset.relationship_classes,
    AG_attention_predicates=AG_dataset.attention_relationships,
    AG_spatial_predicates=AG_dataset.spatial_relationships,
    AG_contacting_predicates=AG_dataset.contacting_relationships,
    iou_threshold=0.5,
    constraint="semi",   # 🔥 no semithreshold argument
)

evaluator_no = BasicSceneGraphEvaluator(
    mode=conf.mode,
    AG_object_classes=AG_dataset.object_classes,
    AG_all_predicates=AG_dataset.relationship_classes,
    AG_attention_predicates=AG_dataset.attention_relationships,
    AG_spatial_predicates=AG_dataset.spatial_relationships,
    AG_contacting_predicates=AG_dataset.contacting_relationships,
    iou_threshold=0.5,
    constraint="no",
)


# ---------------- MAIN LOOP ----------------
print("[EVAL] Running on test set...")
with torch.no_grad():
    for b, data in enumerate(dataloader):

        im_data, im_info, gt_boxes_list, num_boxes_list, frame_keys = data

        # move batched stuff to same device as STTran (cpu)
        im_data = im_data.to(device)
        im_info = im_info.to(device)
        gt_boxes = [g.to(device) for g in gt_boxes_list]
        num_boxes = [n.to(device) for n in num_boxes_list]

        # batch_size=1, so take first key
        frame_key = frame_keys[0]
        gt_annotation = AG_dataset.gt_annotations[frame_key]

        try:
            entry = object_detector(
                im_data,
                im_info,
                gt_boxes,
                num_boxes,
                gt_annotation,
                im_all=None,
            )

            pred = model(entry)

            # Evaluators expect dict-like preds
            evaluator_with.evaluate_scene_graph(gt_annotation, dict(pred))
            evaluator_semi.evaluate_scene_graph(gt_annotation, dict(pred))
            evaluator_no.evaluate_scene_graph(gt_annotation, dict(pred))

        except Exception as e:
            print(f"[EVAL] Skipping frame {frame_key} due to error: {repr(e)}")
            continue


# ---------------- RESULTS ----------------
print("-------------------------with constraint-------------------------------")
evaluator_with.print_stats()

print("-------------------------semi constraint------------------------------")
evaluator_semi.print_stats()

print("-------------------------no constraint--------------------------------")
evaluator_no.print_stats()