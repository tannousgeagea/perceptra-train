"""Remove unwanted objects using another model (e.g. a crane-grab or truck-door detector).

Actions
-------
``drop_instance``  remove instances whose overlap with the filter regions >= threshold.
``carve``          subtract the filter regions from instance masks; drop the instance if
                   too little remains (box-only instances fall back to drop_instance).
``drop_image``     discard the whole image when the filter fires (runs before producers).

Overlap metrics
---------------
``ioa`` (default) share of the *instance* covered by the union of all filter regions.
                  Asymmetric on purpose: a grab overlapping a corner of a big waste blob
                  must not remove the blob, but a "waste" mask that is mostly grab must go.
``iou``           max pairwise IoU with any region.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from perceptra_train.core import geometry as G
from perceptra_train.core.registry import register
from perceptra_train.core.types import Frame, Instances
from perceptra_train.filters.base import BaseFilter, FilterOutput

ACTIONS = ("drop_instance", "carve", "drop_image")


def prepare_regions(
    det: Instances,
    allowed: np.ndarray | None,
    min_score: float,
    dilate_px: int,
    max_region_frac: float | None = None,
) -> Instances:
    """Keep the selected classes, apply score / size sanity limits and dilate."""
    keep = det.scores >= min_score
    if allowed is not None:
        keep &= np.isin(det.class_ids, allowed)
    if max_region_frac is not None:
        h, w = det.image_size
        keep &= G.box_area(det.boxes) <= max_region_frac * h * w
    det = det.select(keep)
    if dilate_px > 0 and len(det):
        det = det.copy()
        det.boxes = G.expand_boxes(det.boxes, dilate_px, det.image_size)
        if det.masks is not None:
            for i, m in enumerate(det.masks):
                if m is not None:
                    crop, x0, y0 = G.dilate_crop(m, int(det.origins[i, 0]), int(det.origins[i, 1]), dilate_px, det.image_size)
                    det.masks[i] = crop
                    det.origins[i] = (x0, y0)
    return det


def _region_masks(regions: Instances, idx: np.ndarray) -> list:
    return [regions.mask_at(int(j)) for j in idx]


def overlap_scores(inst: Instances, regions: Instances, metric: str = "ioa", use_masks: bool = True) -> np.ndarray:
    """(N,) overlap of each instance with the filter regions."""
    n = len(inst)
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or len(regions) == 0:
        return out
    cand = G.box_intersection(inst.boxes, regions.boxes) > 0
    for i in np.flatnonzero(cand.any(axis=1)):
        idx = np.flatnonzero(cand[i])
        m = inst.mask_at(i) if use_masks else None
        rmasks = _region_masks(regions, idx) if use_masks else [None] * len(idx)
        if metric == "ioa":
            if m is not None:
                crop, x0, y0 = m
                union = G.region_in_window(G.crop_extent(crop, x0, y0), regions.boxes[idx], rmasks)
                area = np.count_nonzero(crop)
                out[i] = np.count_nonzero(crop & union) / max(area, 1)
            else:
                win = G.int_box(inst.boxes[i], inst.image_size)
                if win[2] <= win[0] or win[3] <= win[1]:
                    continue
                union = G.region_in_window(win, regions.boxes[idx], rmasks)
                out[i] = union.mean()
        elif metric == "iou":
            best = 0.0
            for j, rm in zip(idx, rmasks):
                if m is not None and rm is not None:
                    inter = G.crop_crop_intersection(m, rm)
                    a, b = np.count_nonzero(m[0]), np.count_nonzero(rm[0])
                elif m is not None:
                    inter = G.crop_box_intersection(m[0], m[1], m[2], regions.boxes[j])
                    a, b = np.count_nonzero(m[0]), float(G.box_area(regions.boxes[j])[0])
                else:
                    inter = float(G.box_intersection(inst.boxes[i], regions.boxes[j])[0, 0])
                    a, b = float(G.box_area(inst.boxes[i])[0]), float(G.box_area(regions.boxes[j])[0])
                union = a + b - inter
                best = max(best, inter / union if union > 0 else 0.0)
            out[i] = best
        else:
            raise ValueError(f"unknown metric {metric!r}")
    return out


def carve_instances(
    inst: Instances, regions: Instances, min_remaining_area: float, min_remaining_frac: float
) -> tuple[Instances, np.ndarray]:
    """Subtract regions from masks. Returns (modified instances, keep flags)."""
    inst = inst.copy()
    keep = np.ones(len(inst), dtype=bool)
    if len(regions) == 0:
        return inst, keep
    cand = G.box_intersection(inst.boxes, regions.boxes) > 0
    for i in np.flatnonzero(cand.any(axis=1)):
        m = inst.mask_at(i)
        if m is None:
            continue
        crop, x0, y0 = m
        idx = np.flatnonzero(cand[i])
        union = G.region_in_window(G.crop_extent(crop, x0, y0), regions.boxes[idx], _region_masks(regions, idx))
        if not (crop & union).any():
            continue
        before = np.count_nonzero(crop)
        carved = crop & ~union
        after = np.count_nonzero(carved)
        if after < max(min_remaining_area, 1) or after < min_remaining_frac * before:
            keep[i] = False
            continue
        t = G.tighten(carved, x0, y0)
        inst.masks[i] = t[0]
        inst.origins[i] = (t[1], t[2])
        bb = G.crop_bbox(*t)
        inst.boxes[i] = bb
    return inst, keep


@register("filter", "model")
class ModelFilter(BaseFilter):
    """Filter instances with the detections of another model.

    Args:
        model: a producer instance (built from the ``model:`` config block).
        name: reason recorded in stats / visualisations.
        classes: filter-model class names that count as unwanted (default: all).
        action: drop_instance | carve | drop_image.
        metric: ioa | iou.
        threshold: overlap threshold for drop_instance (and the box-only fallback of carve).
        use_masks: use instance / region masks when available (else boxes).
        dilate_px: grow filter regions by this margin (safety band around the grab).
        min_score: extra confidence threshold on filter detections.
        max_region_frac: ignore filter detections whose box covers more than this
            fraction of the image (guards against implausible false positives).
        min_remaining_area / min_remaining_frac: carve: drop instances left too small.
        refiner: optional refiner turning filter boxes into masks (precise carving).
    """

    def __init__(
        self,
        model: Any,
        name: str = "model_filter",
        classes: list[str] | None = None,
        action: str = "drop_instance",
        metric: str = "ioa",
        threshold: float = 0.5,
        use_masks: bool = True,
        dilate_px: int = 0,
        min_score: float = 0.0,
        max_region_frac: float | None = None,
        min_remaining_area: float = 0.0,
        min_remaining_frac: float = 0.25,
        refiner: Any = None,
    ) -> None:
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {action!r}")
        if metric not in ("ioa", "iou"):
            raise ValueError("metric must be 'ioa' or 'iou'")
        self.model = model
        self.name = name
        self.action = action
        self.image_level = action == "drop_image"
        self.metric = metric
        self.threshold = threshold
        self.use_masks = use_masks
        self.dilate_px = int(dilate_px)
        self.min_score = min_score
        self.max_region_frac = max_region_frac
        self.min_remaining_area = min_remaining_area
        self.min_remaining_frac = min_remaining_frac
        self.refiner = refiner
        names = model.names
        if classes is None:
            self.allowed = None
        else:
            by_name = {v: k for k, v in names.items()}
            unknown = [c for c in classes if c not in by_name]
            if unknown:
                raise ValueError(
                    f"filter {name!r}: classes {unknown} not in filter model classes {sorted(by_name)}"
                )
            self.allowed = np.array([by_name[c] for c in classes], dtype=np.int64)

    def regions(self, frames: Sequence[Frame]) -> list[Instances]:
        dets = self.model.predict(frames)
        regions = [prepare_regions(d, self.allowed, self.min_score, 0, self.max_region_frac) for d in dets]
        if self.refiner is not None:
            regions = self.refiner.refine(frames, regions)
        if self.dilate_px:
            regions = [prepare_regions(r, None, -np.inf, self.dilate_px) for r in regions]
        return regions

    def apply(self, frames: Sequence[Frame], instances: list[Instances]) -> list[FilterOutput]:
        out: list[FilterOutput | None] = [None] * len(frames)
        # Instance-level actions only need the model on images that still have instances.
        todo = [i for i, inst in enumerate(instances) if self.image_level or len(inst) > 0]
        for i, inst in enumerate(instances):
            if i not in todo:
                out[i] = FilterOutput(inst)
        if not todo:
            return out  # type: ignore[return-value]
        regions = self.regions([frames[i] for i in todo])
        for i, reg in zip(todo, regions):
            inst = instances[i]
            if self.action == "drop_image":
                out[i] = FilterOutput(inst, None, drop_image=len(reg) > 0, overlay=reg)
                continue
            if len(reg) == 0:
                out[i] = FilterOutput(inst, overlay=reg)
                continue
            if self.action == "carve":
                carved, keep = carve_instances(inst, reg, self.min_remaining_area, self.min_remaining_frac)
                # box-only instances: fall back to drop_instance semantics
                if inst.masks is None or not inst.has_masks:
                    no_mask = np.array(
                        [inst.masks is None or inst.masks[k] is None for k in range(len(inst))]
                    )
                    if no_mask.any():
                        s = overlap_scores(inst, reg, self.metric, self.use_masks)
                        keep &= ~(no_mask & (s >= self.threshold))
                removed = inst.select(~keep)
                out[i] = FilterOutput(carved.select(keep), removed if len(removed) else None, overlay=reg)
            else:
                s = overlap_scores(inst, reg, self.metric, self.use_masks)
                k = s < self.threshold
                out[i] = FilterOutput(inst.select(k), inst.select(~k) if (~k).any() else None, overlay=reg)
        return out  # type: ignore[return-value]

    def close(self) -> None:
        self.model.close()
        if self.refiner is not None:
            self.refiner.close()
