"""YOLO detection labels as a source."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import yaml

from perceptra_train.core.registry import register
from perceptra_train.core.types import ImageRecord
from perceptra_train.sources.folder import FolderSource


def load_names(names: list[str] | dict | str | Path | None) -> list[str] | None:
    """Class names from a list, an ``{id: name}`` dict, or a ``data.yaml`` path."""
    if names is None:
        return None
    if isinstance(names, (str, Path)):
        with open(names) as f:
            names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


@register("source", "yolo")
class YOLOSource:
    """Images + YOLO ``.txt`` labels (``cls cx cy w h``, normalised).

    Boxes are stored normalised in ``record.meta['gt']`` and denormalised once the
    image is decoded, so listing a dataset never opens image files.
    Segmentation labels (``cls x1 y1 ...``) are reduced to their bounding box.
    """

    def __init__(
        self,
        images: str | Path,
        labels: str | Path,
        names: list[str] | dict | str | Path | None = None,
        skip_empty: bool = False,
    ) -> None:
        self._folder = FolderSource(images)
        self.labels_root = Path(labels).expanduser().resolve()
        self.skip_empty = skip_empty
        self.category_names = load_names(names)
        if self.category_names is None:
            # No names given: derive class_0..class_K from the label files (text only, cheap).
            max_cls = -1
            for lbl in self.labels_root.rglob("*.txt"):
                for line in lbl.read_text().splitlines():
                    if line.strip():
                        max_cls = max(max_cls, int(float(line.split()[0])))
            self.category_names = [f"class_{i}" for i in range(max_cls + 1)]

    def _read(self, key: str) -> tuple[list[list[float]], list[int]]:
        lbl = self.labels_root / Path(key).with_suffix(".txt")
        if not lbl.exists():
            lbl = self.labels_root / (Path(key).stem + ".txt")
        boxes: list[list[float]] = []
        cls: list[int] = []
        if not lbl.exists():
            return boxes, cls
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            vals = list(map(float, parts[1:]))
            if len(vals) == 4:
                cx, cy, w, h = vals
                box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            else:  # polygon
                xs, ys = vals[0::2], vals[1::2]
                box = [min(xs), min(ys), max(xs), max(ys)]
            boxes.append(box)
            cls.append(c)
        return boxes, cls

    def __iter__(self) -> Iterator[ImageRecord]:
        for rec in self._folder:
            boxes, cls = self._read(rec.key)
            if self.skip_empty and not boxes:
                continue
            names = self.category_names
            labels = [names[c] if names and c < len(names) else f"class_{c}" for c in cls]
            rec.meta["gt"] = {"boxes": boxes, "labels": labels, "normalized": True}
            yield rec
