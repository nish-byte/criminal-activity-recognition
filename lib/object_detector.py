import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import cv2

from dataloader.hostage_ag import (
    ATTENTION_RELATIONSHIPS,
    SPATIAL_RELATIONSHIPS,
    CONTACTING_RELATIONSHIPS,
)
from lib.funcs import assign_relations
from lib.draw_rectangles.draw_rectangles import draw_union_boxes
from fasterRCNN.lib.model.faster_rcnn.resnet import resnet
from fasterRCNN.lib.model.rpn.bbox_transform import bbox_transform_inv, clip_boxes
from fasterRCNN.lib.model.roi_layers import nms


class detector(nn.Module):
    def __init__(self, train, object_classes, use_SUPPLY, mode='predcls'):
        super(detector, self).__init__()

        self.is_train = train
        self.use_SUPPLY = use_SUPPLY
        self.object_classes = object_classes
        self.mode = mode

        # relationship name -> index maps (for HostageAG)
        self.attention2idx = {name: i for i, name in enumerate(ATTENTION_RELATIONSHIPS)}
        self.spatial2idx = {name: i for i, name in enumerate(SPATIAL_RELATIONSHIPS)}
        self.contact2idx = {name: i for i, name in enumerate(CONTACTING_RELATIONSHIPS)}

        # force CPU (stable for your setup)
        self.device = torch.device("cpu")
        print("[detector] Using device:", self.device)

        # ---- FASTER-RCNN BACKBONE ----
        self.fasterRCNN = resnet(
            classes=self.object_classes,
            num_layers=101,
            pretrained=False,
            class_agnostic=False,
        )
        self.fasterRCNN.create_architecture()
        self.fasterRCNN.to(self.device)

        # ---- LOAD CHECKPOINT (BACKBONE ONLY, SKIP HEAD LAYERS) ----
        checkpoint = torch.load(
            "fasterRCNN/models/faster_rcnn_ag.pth",
            map_location=self.device,
            weights_only=False,
        )
        state_dict = checkpoint.get("model", checkpoint)
        filtered_state_dict = {
            k: v
            for k, v in state_dict.items()
            if not (k.startswith("RCNN_cls_score") or k.startswith("RCNN_bbox_pred"))
        }
        missing_keys, unexpected_keys = self.fasterRCNN.load_state_dict(
            filtered_state_dict, strict=False
        )

        print("[detector] Loaded backbone weights (skipped head layers)")
        print("Missing keys:", len(missing_keys), "| Unexpected keys:", len(unexpected_keys))

        self.ROI_Align = copy.deepcopy(self.fasterRCNN.RCNN_roi_align)
        self.RCNN_Head = copy.deepcopy(self.fasterRCNN._head_to_tail)

    def forward(self, im_data, im_info, gt_boxes, num_boxes, gt_annotation, im_all):
        # move inputs to detector device
        im_data = im_data.to(self.device)
        im_info = im_info.to(self.device)

        if isinstance(gt_boxes, torch.Tensor):
            gt_boxes = gt_boxes.to(self.device)
        elif isinstance(gt_boxes, (list, tuple)):
            gt_boxes = [g.to(self.device) for g in gt_boxes]

        if isinstance(num_boxes, torch.Tensor):
            num_boxes = num_boxes.to(self.device)
        elif isinstance(num_boxes, (list, tuple)):
            num_boxes = [n.to(self.device) for n in num_boxes]

        # ------------ SGDET BRANCH (NOT USED IN YOUR SETUP) ------------
        if self.mode == "sgdet":
            raise NotImplementedError("sgdet mode not wired for HostageAG yet")

        # ------------ NON-SGDET BRANCH (PREDCLS / SGCLS) ------------
        # Normalize gt_annotation into [frame][object_dict]
        if isinstance(gt_annotation, dict):
            gt_annotation = [[gt_annotation]]
        elif isinstance(gt_annotation, list):
            if len(gt_annotation) > 0 and all(isinstance(x, dict) for x in gt_annotation):
                gt_annotation = [gt_annotation]
            else:
                normalized = []
                for item in gt_annotation:
                    if isinstance(item, dict):
                        normalized.append([item])
                    elif isinstance(item, (list, tuple)):
                        normalized.append([m for m in item if isinstance(m, dict)])
                gt_annotation = normalized
        else:
            gt_annotation = []

        # count boxes
        bbox_num = 0
        for frame_ann in gt_annotation:
            if isinstance(frame_ann, (list, tuple)):
                bbox_num += len(frame_ann)

        # tensors for all boxes
        FINAL_BBOXES = torch.zeros((bbox_num, 5), dtype=torch.float32, device=self.device)
        FINAL_LABELS = torch.zeros((bbox_num,), dtype=torch.int64, device=self.device)
        FINAL_SCORES = torch.ones((bbox_num,), dtype=torch.float32, device=self.device)
        HUMAN_IDX = torch.zeros((len(gt_annotation), 1), dtype=torch.int64, device=self.device)

        im_idx_list = []
        pair_list = []
        a_rel = []
        s_rel = []
        c_rel = []

        bbox_idx = 0
        for fi, frame_ann in enumerate(gt_annotation):
            if not isinstance(frame_ann, (list, tuple)):
                continue
            for m in frame_ann:
                if not isinstance(m, dict):
                    continue

                # person box
                if "person_bbox" in m.keys():
                    pb = m["person_bbox"][0] if isinstance(m["person_bbox"], (list, tuple)) else m["person_bbox"]
                    FINAL_BBOXES[bbox_idx, 1:] = torch.tensor(pb, dtype=torch.float32, device=self.device)
                    FINAL_BBOXES[bbox_idx, 0] = fi
                    FINAL_LABELS[bbox_idx] = 1  # person class index
                    HUMAN_IDX[fi] = bbox_idx
                    bbox_idx += 1
                else:
                    bb = m.get("bbox", None)
                    cls_name = m.get("class", None)
                    if bb is None or cls_name is None:
                        continue

                    FINAL_BBOXES[bbox_idx, 1:] = torch.tensor(bb, dtype=torch.float32, device=self.device)
                    FINAL_BBOXES[bbox_idx, 0] = fi

                    # class id
                    if isinstance(cls_name, str):
                        if cls_name not in self.object_classes:
                            # unknown class, skip
                            continue
                        cls_idx = self.object_classes.index(cls_name)
                    else:
                        cls_idx = int(cls_name)

                    FINAL_LABELS[bbox_idx] = cls_idx

                    # relationships (map to indices)
                    att_raw = m.get("attention_relationship", "None")
                    spa_raw = m.get("spatial_relationship", "None")
                    con_raw = m.get("contacting_relationship", "None")

                    # normalize possible list/tuple/set → single label
                    if isinstance(att_raw, (list, tuple, set)):
                        att_raw = next(iter(att_raw), "None")
                    if isinstance(spa_raw, (list, tuple, set)):
                        spa_raw = next(iter(spa_raw), "None")
                    if isinstance(con_raw, (list, tuple, set)):
                        con_raw = next(iter(con_raw), "None")

                    att_name = att_raw if isinstance(att_raw, str) else "None"
                    spa_name = spa_raw if isinstance(spa_raw, str) else "None"
                    con_name = con_raw if isinstance(con_raw, str) else "None"

                    att_idx = self.attention2idx.get(att_name, self.attention2idx.get("None", 0))
                    spa_idx = self.spatial2idx.get(spa_name, 0)
                    con_idx = self.contact2idx.get(con_name, 0)

                    # pair: (human, object)
                    im_idx_list.append(fi)
                    pair_list.append([int(HUMAN_IDX[fi].item()), bbox_idx])
                    a_rel.append(att_idx)
                    s_rel.append(spa_idx)
                    c_rel.append(con_idx)

                    bbox_idx += 1

        # If no boxes at all, bail gracefully
        if bbox_idx == 0:
            return {
                "boxes": FINAL_BBOXES,
                "labels": FINAL_LABELS,
                "scores": FINAL_SCORES,
                "im_idx": torch.empty(0, dtype=torch.float32, device=self.device),
                "pair_idx": torch.empty((0, 2), dtype=torch.long, device=self.device),
                "human_idx": HUMAN_IDX,
                "features": torch.empty(0, device=self.device),
                "attention_gt": [],
                "spatial_gt": [],
                "contacting_gt": [],
            }

        # trim in case we skipped some annotations
        FINAL_BBOXES = FINAL_BBOXES[:bbox_idx]
        FINAL_LABELS = FINAL_LABELS[:bbox_idx]
        FINAL_SCORES = FINAL_SCORES[:bbox_idx]

        # build pair / im_idx tensors with correct shape
        if len(pair_list) == 0:
            pair = torch.empty((0, 2), dtype=torch.long, device=self.device)
            im_idx = torch.empty(0, dtype=torch.float32, device=self.device)
        else:
            pair = torch.tensor(pair_list, dtype=torch.long, device=self.device).view(-1, 2)
            im_idx = torch.tensor(im_idx_list, dtype=torch.float32, device=self.device)

        # ---- extract base features for all frames ----
        counter = 0
        FINAL_BASE_FEATURES = torch.empty(0, device=self.device)
        while counter < im_data.shape[0]:
            if counter + 10 < im_data.shape[0]:
                inputs_data = im_data[counter:counter + 10]
            else:
                inputs_data = im_data[counter:]
            base_feat = self.fasterRCNN.RCNN_base(inputs_data)
            if FINAL_BASE_FEATURES.numel() == 0:
                FINAL_BASE_FEATURES = base_feat
            else:
                FINAL_BASE_FEATURES = torch.cat((FINAL_BASE_FEATURES, base_feat), 0)
            counter += 10

        # ROIAlign over object boxes
        FINAL_BBOXES_scaled = FINAL_BBOXES.clone()
        FINAL_BBOXES_scaled[:, 1:] = FINAL_BBOXES_scaled[:, 1:] * im_info[0, 2]
        FINAL_FEATURES = self.fasterRCNN.RCNN_roi_align(FINAL_BASE_FEATURES, FINAL_BBOXES_scaled)
        FINAL_FEATURES = self.fasterRCNN._head_to_tail(FINAL_FEATURES)

        # --------------- PREDCLS ---------------
        if self.mode == "predcls":
            if pair.numel() == 0:
                # no relations, just return basic stuff
                FINAL_BBOXES[:, 1:] = FINAL_BBOXES[:, 1:] / im_info[0, 2]
                return {
                    "boxes": FINAL_BBOXES,
                    "labels": FINAL_LABELS,
                    "scores": FINAL_SCORES,
                    "im_idx": im_idx,
                    "pair_idx": pair,
                    "human_idx": HUMAN_IDX,
                    "features": FINAL_FEATURES,
                    "attention_gt": a_rel,
                    "spatial_gt": [[x] for x in s_rel],
                    "contacting_gt": [[x] for x in c_rel],
                }

            # ensure 2D boxes
            if FINAL_BBOXES.dim() == 1:
                FINAL_BBOXES = FINAL_BBOXES.view(-1, 5)
                FINAL_BBOXES_scaled = FINAL_BBOXES_scaled.view(-1, 5)

            # union boxes for relation RoIs
            union_boxes = torch.cat(
                (
                    im_idx[:, None],
                    torch.min(FINAL_BBOXES_scaled[:, 1:3][pair[:, 0]], FINAL_BBOXES_scaled[:, 1:3][pair[:, 1]]),
                    torch.max(FINAL_BBOXES_scaled[:, 3:5][pair[:, 0]], FINAL_BBOXES_scaled[:, 3:5][pair[:, 1]]),
                ),
                1,
            )

            union_feat = self.fasterRCNN.RCNN_roi_align(FINAL_BASE_FEATURES, union_boxes)

            # spatial masks
            pair_rois = torch.cat(
                (
                    FINAL_BBOXES[pair[:, 0], 1:],
                    FINAL_BBOXES[pair[:, 1], 1:],
                ),
                1,
            ).data.cpu().numpy()
            spatial_masks = torch.tensor(
                draw_union_boxes(pair_rois, 27) - 0.5,
                device=self.device,
            )

            FINAL_BBOXES[:, 1:] = FINAL_BBOXES[:, 1:] / im_info[0, 2]

            return {
                "boxes": FINAL_BBOXES,
                "labels": FINAL_LABELS,
                "scores": FINAL_SCORES,
                "im_idx": im_idx,
                "pair_idx": pair,
                "human_idx": HUMAN_IDX,
                "features": FINAL_FEATURES,
                "union_feat": union_feat,
                "spatial_masks": spatial_masks,
                "attention_gt": a_rel,
                "spatial_gt": [[x] for x in s_rel],
                "contacting_gt": [[x] for x in c_rel],
            }

        # --------------- SGCLS ---------------
        elif self.mode == "sgcls":
            FINAL_DISTRIBUTIONS = torch.softmax(
                self.fasterRCNN.RCNN_cls_score(FINAL_FEATURES)[:, 1:], dim=1
            )
            FINAL_SCORES, PRED_LABELS = torch.max(FINAL_DISTRIBUTIONS, dim=1)
            PRED_LABELS = PRED_LABELS + 1

            if pair.numel() == 0:
                FINAL_BBOXES[:, 1:] = FINAL_BBOXES[:, 1:] / im_info[0, 2]
                return {
                    "boxes": FINAL_BBOXES,
                    "labels": FINAL_LABELS,
                    "scores": FINAL_SCORES,
                    "distribution": FINAL_DISTRIBUTIONS,
                    "pred_labels": PRED_LABELS,
                    "im_idx": im_idx,
                    "pair_idx": pair,
                    "human_idx": HUMAN_IDX,
                    "features": FINAL_FEATURES,
                    "attention_gt": a_rel,
                    "spatial_gt": [[x] for x in s_rel],
                    "contacting_gt": [[x] for x in c_rel],
                }

            if FINAL_BBOXES.dim() == 1:
                FINAL_BBOXES = FINAL_BBOXES.view(-1, 5)
                FINAL_BBOXES_scaled = FINAL_BBOXES_scaled.view(-1, 5)

            union_boxes = torch.cat(
                (
                    im_idx[:, None],
                    torch.min(FINAL_BBOXES_scaled[:, 1:3][pair[:, 0]], FINAL_BBOXES_scaled[:, 1:3][pair[:, 1]]),
                    torch.max(FINAL_BBOXES_scaled[:, 3:5][pair[:, 0]], FINAL_BBOXES_scaled[:, 3:5][pair[:, 1]]),
                ),
                1,
            )
            union_feat = self.fasterRCNN.RCNN_roi_align(FINAL_BASE_FEATURES, union_boxes)

            pair_rois = torch.cat(
                (
                    FINAL_BBOXES[pair[:, 0], 1:],
                    FINAL_BBOXES[pair[:, 1], 1:],
                ),
                1,
            ).data.cpu().numpy()
            spatial_masks = torch.tensor(
                draw_union_boxes(pair_rois, 27) - 0.5,
                device=self.device,
            )

            FINAL_BBOXES[:, 1:] = FINAL_BBOXES[:, 1:] / im_info[0, 2]

            return {
                "boxes": FINAL_BBOXES,
                "labels": FINAL_LABELS,
                "scores": FINAL_SCORES,
                "distribution": FINAL_DISTRIBUTIONS,
                "pred_labels": PRED_LABELS,
                "im_idx": im_idx,
                "pair_idx": pair,
                "human_idx": HUMAN_IDX,
                "features": FINAL_FEATURES,
                "union_feat": union_feat,
                "spatial_masks": spatial_masks,
                "attention_gt": a_rel,
                "spatial_gt": [[x] for x in s_rel],
                "contacting_gt": [[x] for x in c_rel],
            }

        else:
            raise NotImplementedError(f"Mode {self.mode} not supported.")