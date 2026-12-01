"""PNG mask writer: instance-id maps (uint16) and optional semantic maps (uint8)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from perceptra_train.core.registry import register
from perceptra_train.core.types import ImageResult
from perceptra_train.writers.base import Writer


@register("writer", "masks")
class MaskWriter(Writer):
    """``{split}/masks/<stem>.png``: 0 = background, k = k-th instance (uint16).
    ``{split}/semantic/<stem>.png``: 0 = background, c + 1 = category index (uint8).
    (``masks/{split}/`` and ``semantic/{split}/`` with the ``images_first`` layout.)

    Larger instances are painted first so small objects stay visible on overlap.
    """

    def __init__(self, out_dir: Path, categories: list[str], task: str, shard_tag: str = "",
                 layout: str = "split_first", instance: bool = True, semantic: bool = True) -> None:
        super().__init__(out_dir, categories, task, shard_tag, layout)
        if task != "segment":
            raise ValueError("the 'masks' writer needs task: segment")
        self.instance, self.semantic = instance, semantic

    def write(self, result: ImageResult) -> None:
        h, w = result.frame.size
        inst = result.kept
        ids = np.zeros((h, w), np.uint16)
        sem = np.zeros((h, w), np.uint8)
        order = np.argsort(-inst.areas()) if len(inst) else []
        for k, i in enumerate(order, start=1):
            m = inst.mask_at(int(i))
            if m is None:
                continue
            crop, x0, y0 = m
            ids[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]][crop] = k
            sem[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]][crop] = int(inst.class_ids[i]) + 1
        stem = result.frame.record.stem
        if self.instance:
            p = self.dir(result.split, "masks") / f"{stem}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), ids)
        if self.semantic:
            p = self.dir(result.split, "semantic") / f"{stem}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), sem)
