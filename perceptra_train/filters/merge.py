"""Cross-producer de-duplication (mask-aware NMS)."""

from __future__ import annotations

import numpy as np

from perceptra_train.core import geometry as G
from perceptra_train.core.types import Instances


def nms(inst: Instances, iou: float = 0.6, class_agnostic: bool = False, use_masks: bool = True) -> np.ndarray:
    """Greedy NMS; returns kept indices (score-descending).

    Box IoU is computed once (vectorised); mask IoU only for pairs whose boxes overlap.
    """
    n = len(inst)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(-inst.scores, kind="stable")
    box_ious = G.box_iou(inst.boxes, inst.boxes)
    areas = inst.areas() if use_masks else None
    suppressed = np.zeros(n, dtype=bool)
    keep = []
    for a in order:
        if suppressed[a]:
            continue
        keep.append(a)
        cand = np.flatnonzero((box_ious[a] > 0) & ~suppressed)
        for b in cand:
            if b == a or (not class_agnostic and inst.class_ids[a] != inst.class_ids[b]):
                continue
            ma, mb = (inst.mask_at(a), inst.mask_at(b)) if use_masks else (None, None)
            if ma is not None and mb is not None:
                inter = G.crop_crop_intersection(ma, mb)
                union = areas[a] + areas[b] - inter
                v = inter / union if union > 0 else 0.0
            else:
                v = box_ious[a, b]
            if v >= iou:
                suppressed[b] = True
    return np.asarray(keep, dtype=np.int64)
