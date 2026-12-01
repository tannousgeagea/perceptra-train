"""COCO detection annotations as a source (boxes go to ``record.meta['gt']``)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from perceptra_train.core.registry import register
from perceptra_train.core.types import ImageRecord


@register("source", "coco")
class COCOSource:
    """Images listed in a COCO json, with their boxes as ground truth.

    ``record.meta['gt']`` = ``{"boxes": [[x1, y1, x2, y2], ...], "labels": [name, ...]}``
    (absolute pixels). Images without annotations are still yielded (negatives),
    unless ``skip_empty`` is set.
    """

    def __init__(
        self,
        annotations: str | Path,
        images: str | Path,
        skip_empty: bool = False,
        include_crowd: bool = False,
    ) -> None:
        self.annotations = Path(annotations)
        self.images_root = Path(images).expanduser().resolve()
        with open(self.annotations) as f:
            data = json.load(f)
        cats = sorted(data.get("categories", []), key=lambda c: c["id"])
        self.category_names = [c["name"] for c in cats]
        cat_name = {c["id"]: c["name"] for c in cats}
        self._images = sorted(data.get("images", []), key=lambda im: im["file_name"])
        anns = defaultdict(list)
        for ann in data.get("annotations", []):
            if ann.get("iscrowd", 0) and not include_crowd:
                continue
            anns[ann["image_id"]].append(ann)
        self._anns = anns
        self._cat_name = cat_name
        self.skip_empty = skip_empty

    def __iter__(self) -> Iterator[ImageRecord]:
        for im in self._images:
            anns = self._anns.get(im["id"], [])
            if self.skip_empty and not anns:
                continue
            boxes, labels = [], []
            for a in anns:
                x, y, w, h = a["bbox"]
                if w <= 0 or h <= 0:
                    continue
                boxes.append([float(x), float(y), float(x + w), float(y + h)])
                labels.append(self._cat_name.get(a["category_id"], str(a["category_id"])))
            key = Path(im["file_name"]).as_posix()
            yield ImageRecord(
                key=key,
                path=self.images_root / key,
                meta={"gt": {"boxes": boxes, "labels": labels, "normalized": False}, "coco_id": im["id"]},
            )
