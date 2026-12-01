"""Writer protocol and helpers.

Output layouts (shared by all writers and the image links)::

    split_first (default, Roboflow-style)     images_first (Ultralytics coco8-style)
    out/train/images/<name>                   out/images/train/<name>
    out/train/labels/<stem>.txt   (yolo)      out/labels/train/<stem>.txt
    out/train/annotations.json    (coco)      out/annotations/train.json
    out/train/masks/<stem>.png    (masks)     out/masks/train/<stem>.png
    out/data.yaml                             out/data.yaml

Ultralytics finds labels by replacing ``/images/`` with ``/labels/`` in the image
path, so both layouts train out of the box.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from perceptra_train.core.types import ImageResult

LAYOUTS = ("split_first", "images_first")


def split_dir(out_dir: Path, split: str, kind: str, layout: str) -> Path:
    """Directory holding ``kind`` (images, labels, masks, ...) for ``split``."""
    if layout == "split_first":
        return Path(out_dir) / split / kind
    if layout == "images_first":
        return Path(out_dir) / kind / split
    raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class Writer:
    """Base writer. ``write`` must be thread-safe across different images."""

    def __init__(
        self, out_dir: Path, categories: list[str], task: str, shard_tag: str = "",
        layout: str = "split_first", **opts,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.categories = categories
        self.task = task
        self.shard_tag = shard_tag
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        self.layout = layout
        if opts:
            raise TypeError(f"{type(self).__name__}: unknown options {sorted(opts)}")

    def dir(self, split: str, kind: str) -> Path:
        return split_dir(self.out_dir, split, kind, self.layout)

    def write(self, result: ImageResult) -> None:
        raise NotImplementedError

    def finalize(self, splits: list[str]) -> None:
        """Called once after all shards are done (merges partial outputs)."""
