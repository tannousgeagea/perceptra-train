"""Ground-truth boxes (from a COCO / YOLO source) as a producer.

This is the classic perceptra-train path: existing detection labels + a SAM refiner
-> segmentation labels.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from perceptra_train.core.geometry import clip_boxes
from perceptra_train.core.registry import register
from perceptra_train.core.types import Frame, Instances


@register("producer", "annotations")
class AnnotationProducer:
    """Reads ``record.meta['gt']`` written by an annotated source."""

    task = "detect"
    needs_source = True

    def __init__(self, source: object, score: float = 1.0) -> None:
        names = getattr(source, "category_names", None)
        if names is None:
            raise ValueError("'annotations' producer needs a coco or yolo source")
        self.names = dict(enumerate(names))
        self._ids = {n: i for i, n in self.names.items()}
        self.score = score

    def predict(self, frames: Sequence[Frame]) -> list[Instances]:
        out = []
        for f in frames:
            gt = f.record.meta.get("gt") or {"boxes": [], "labels": []}
            boxes = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
            if gt.get("normalized") and len(boxes):
                h, w = f.size
                boxes = boxes * np.array([w, h, w, h], dtype=np.float32)
            boxes = clip_boxes(boxes, f.size)
            ids = np.array([self._ids.get(lbl, -1) for lbl in gt["labels"]], dtype=np.int64)
            valid = (ids >= 0) & ((boxes[:, 2] - boxes[:, 0]) > 1) & ((boxes[:, 3] - boxes[:, 1]) > 1)
            out.append(
                Instances(boxes[valid], np.full(int(valid.sum()), self.score), ids[valid], f.size)
            )
        return out

    def close(self) -> None:
        pass
