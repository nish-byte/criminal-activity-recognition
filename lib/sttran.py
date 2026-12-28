"""
STTran – predcls-safe version
Fixes:
1) 27x27 vs 7x7 spatial mask mismatch
2) index out-of-bounds in pair_idx
3) 2D vs 3D tensor concat crash
4) predcls semantic embedding misuse
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.word_vectors import obj_edge_vectors
from lib.transformer import transformer
from lib.fpn.box_utils import center_size
from fasterRCNN.lib.model.roi_layers import ROIAlign
from lib.draw_rectangles.draw_rectangles import draw_union_boxes


# ============================================================
# OBJECT CLASSIFIER
# ============================================================

class ObjectClassifier(nn.Module):
    def __init__(self, mode='predcls', obj_classes=None):
        super().__init__()
        self.mode = mode
        self.obj_classes = obj_classes

        embed_vecs = obj_edge_vectors(
            obj_classes[1:], 'glove.6B', 'data', 200
        )
        self.obj_embed = nn.Embedding(len(obj_classes) - 1, 200)
        self.obj_embed.weight.data = embed_vecs.clone()

        self.pos_embed = nn.Sequential(
            nn.BatchNorm1d(4),
            nn.Linear(4, 128),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.Linear(2048 + 200 + 128, 1024),
            nn.ReLU(),
            nn.Linear(1024, len(obj_classes))
        )

    def forward(self, entry):
        if self.mode == "predcls":
            entry["pred_labels"] = entry["labels"]
            return entry

        obj_embed = entry["distribution"] @ self.obj_embed.weight
        pos_embed = self.pos_embed(center_size(entry["boxes"][:, 1:]))
        feats = torch.cat([entry["features"], obj_embed, pos_embed], dim=1)

        entry["distribution"] = self.decoder(feats)
        entry["pred_labels"] = entry["labels"]
        return entry


# ============================================================
# STTRAN
# ============================================================

class STTran(nn.Module):
    def __init__(
        self,
        mode='predcls',
        attention_class_num=None,
        spatial_class_num=None,
        contact_class_num=None,
        obj_classes=None,
        enc_layer_num=1,
        dec_layer_num=3,
    ):
        super().__init__()
        self.mode = mode

        self.object_classifier = ObjectClassifier(mode, obj_classes)

        self.subj_fc = nn.Linear(2048, 512)
        self.obj_fc = nn.Linear(2048, 512)

        self.union_func = nn.Conv2d(1024, 256, 1)
        self.mask_conv = nn.Conv2d(2, 256, 1)
        self.vr_fc = nn.Linear(256 * 7 * 7, 512)

        self.transformer = transformer(
            enc_layer_num, dec_layer_num,
            embed_dim=1536,  # 512+512+512
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            mode='latter'
        )

        self.att_head = nn.Linear(1536, attention_class_num)
        self.spa_head = nn.Linear(1536, spatial_class_num)
        self.con_head = nn.Linear(1536, contact_class_num)

    def forward(self, entry):
        entry = self.object_classifier(entry)

        if "pair_idx" not in entry or entry["pair_idx"].numel() == 0:
            dev = entry["features"].device
            entry["attention_distribution"] = torch.empty((0, self.att_head.out_features), device=dev)
            entry["spatial_distribution"] = torch.empty((0, self.spa_head.out_features), device=dev)
            entry["contacting_distribution"] = torch.empty((0, self.con_head.out_features), device=dev)
            return entry

        pair_idx = entry["pair_idx"]
        max_idx = entry["features"].shape[0]
        valid = (pair_idx[:, 0] < max_idx) & (pair_idx[:, 1] < max_idx)

        pair_idx = pair_idx[valid]
        entry["im_idx"] = entry["im_idx"][valid]
        entry["union_feat"] = entry["union_feat"][valid]
        entry["spatial_masks"] = entry["spatial_masks"][valid]

        if pair_idx.numel() == 0:
            dev = entry["features"].device
            entry["attention_distribution"] = torch.empty((0, self.att_head.out_features), device=dev)
            entry["spatial_distribution"] = torch.empty((0, self.spa_head.out_features), device=dev)
            entry["contacting_distribution"] = torch.empty((0, self.con_head.out_features), device=dev)
            return entry

        entry["pair_idx"] = pair_idx

        subj_feat = self.subj_fc(entry["features"][pair_idx[:, 0]])
        obj_feat = self.obj_fc(entry["features"][pair_idx[:, 1]])

        masks = F.interpolate(
            entry["spatial_masks"], size=(7, 7),
            mode="bilinear", align_corners=False
        )

        vr = self.union_func(entry["union_feat"]) + self.mask_conv(masks)
        vr = self.vr_fc(vr.flatten(1))

        # FINAL SAFE CONCAT (ALL 2D)
        rel_feat = torch.cat([subj_feat, obj_feat, vr], dim=1)

        out, _, _ = self.transformer(rel_feat, entry["im_idx"])

        entry["attention_distribution"] = self.att_head(out)
        entry["spatial_distribution"] = torch.sigmoid(self.spa_head(out))
        entry["contacting_distribution"] = torch.sigmoid(self.con_head(out))

        return entry