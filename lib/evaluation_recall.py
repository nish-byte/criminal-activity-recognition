import numpy as np
import torch


class BasicSceneGraphEvaluator(object):
    """
    Simplified evaluator for our custom HostageAG + STTran setup.

    We completely ignore the original Action Genome box/IoU logic and instead
    compute Recall@K on the *relation classification* branches using the
    GT labels already present in `pred`:
      - pred["attention_gt"]
      - pred["spatial_gt"]
      - pred["contacting_gt"]

    and the predicted distributions:
      - pred["attention_distribution"]  [R, A]
      - pred["spatial_distribution"]    [R, S]
      - pred["contacting_distribution"] [R, C]
    """

    def __init__(
        self,
        mode,
        AG_object_classes=None,
        AG_all_predicates=None,
        AG_attention_predicates=None,
        AG_spatial_predicates=None,
        AG_contacting_predicates=None,
        iou_threshold=0.5,
        constraint="with",
    ):
        self.mode = mode
        self.rel_ks = [10, 20, 50, 100]

        # result_dict[mode + "_recall"][K] = list of per-image recalls
        self.result_dict = {
            f"{self.mode}_recall": {k: [] for k in self.rel_ks}
        }

    # ---------------- INTERNAL UTILS ---------------- #

    def _compute_branch_recall(self, scores, gt_labels, k_list, is_multilabel=False):
        """
        scores: Tensor [R, C]  (R relations, C classes)
        gt_labels:
          - if is_multilabel=False: list[int] of length R
          - if is_multilabel=True : list[list[int]] of length R
        k_list: list of K (e.g., [10, 20, 50, 100])

        Returns: dict {K: recall_at_K}   (or NaN if no valid relations)
        """
        if scores is None or scores.numel() == 0 or len(gt_labels) == 0:
            return {k: float("nan") for k in k_list}

        scores = scores.detach().cpu()
        num_rel, num_classes = scores.shape

        hits = {k: 0 for k in k_list}
        total = 0

        for i in range(num_rel):
            # extract gt for this relation
            if is_multilabel:
                rel_gts = gt_labels[i]
                if rel_gts is None or len(rel_gts) == 0:
                    continue
                # we will consider the *first* label as the primary one
                gt = int(rel_gts[0])
            else:
                gt = gt_labels[i]
                if gt is None:
                    continue
                gt = int(gt)

            if gt < 0 or gt >= num_classes:
                continue

            rel_scores = scores[i]  # [C]
            for K in k_list:
                top_k = min(K, num_classes)
                _, top_idx = torch.topk(rel_scores, k=top_k)
                if gt in top_idx:
                    hits[K] += 1
            total += 1

        if total == 0:
            return {k: float("nan") for k in k_list}

        return {k: hits[k] / float(total) for k in k_list}

    # ---------------- MAIN ENTRY ---------------- #

    def evaluate_scene_graph(self, gt_annotation, pred):
        """
        gt_annotation: unused here (we work off pred[...] GT fields)
        pred: dict from STTran forward(), containing:
            - "attention_distribution"  [R, A]
            - "spatial_distribution"    [R, S]
            - "contacting_distribution" [R, C]
            - "attention_gt"            list[int]
            - "spatial_gt"              list[list[int]] or list[int]
            - "contacting_gt"           list[list[int]] or list[int]
        """

        # If there are no relations in this prediction, skip safely
        if "attention_distribution" not in pred or "attention_gt" not in pred:
            return

        att_scores = pred["attention_distribution"]
        att_gt = pred.get("attention_gt", [])
        spa_scores = pred.get("spatial_distribution", None)
        spa_gt = pred.get("spatial_gt", [])
        con_scores = pred.get("contacting_distribution", None)
        con_gt = pred.get("contacting_gt", [])

        # Normalize GT formats (some may already be ints, some lists)
        # Attention: list[int]
        att_gt_norm = []
        for g in att_gt:
            if isinstance(g, (list, tuple)) and len(g) > 0:
                att_gt_norm.append(int(g[0]))
            elif g is None:
                att_gt_norm.append(None)
            else:
                att_gt_norm.append(int(g))

        # Spatial/contacting: list[list[int]]
        def _normalize_multi(gt_list):
            out = []
            for g in gt_list:
                if g is None:
                    out.append([])
                elif isinstance(g, (list, tuple)):
                    out.append([int(x) for x in g])
                else:
                    out.append([int(g)])
            return out

        spa_gt_norm = _normalize_multi(spa_gt)
        con_gt_norm = _normalize_multi(con_gt)

        # ---- Compute recalls for each branch ----
        att_rec = self._compute_branch_recall(
            att_scores,
            att_gt_norm,
            self.rel_ks,
            is_multilabel=False,
        )

        spa_rec = (
            self._compute_branch_recall(
                spa_scores,
                spa_gt_norm,
                self.rel_ks,
                is_multilabel=True,
            )
            if spa_scores is not None
            else {k: float("nan") for k in self.rel_ks}
        )

        con_rec = (
            self._compute_branch_recall(
                con_scores,
                con_gt_norm,
                self.rel_ks,
                is_multilabel=True,
            )
            if con_scores is not None
            else {k: float("nan") for k in self.rel_ks}
        )

        # For simplicity, we average available branches (attention/spatial/contacting)
        for k in self.rel_ks:
            vals = [
                x
                for x in [att_rec[k], spa_rec[k], con_rec[k]]
                if not np.isnan(x)
            ]
            if len(vals) == 0:
                continue
            avg_recall_k = float(np.mean(vals))
            self.result_dict[f"{self.mode}_recall"][k].append(avg_recall_k)

    def print_stats(self):
        key = f"{self.mode}_recall"
        print(f"======================{self.mode}============================")
        for k in self.rel_ks:
            vals = self.result_dict[key][k]
            if len(vals) == 0:
                mean_val = float("nan")
            else:
                mean_val = float(np.mean(vals))
            print(f"R@{k}: {mean_val:.3f}")

    def reset_result(self):
        key = f"{self.mode}_recall"
        for k in self.rel_ks:
            self.result_dict[key][k] = []