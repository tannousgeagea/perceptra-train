"""Writer protocol and helpers.

Output layout (shared by all writers)::

    out/
      images/{split}/<name>          # symlink / hardlink / copy of the source image
      labels/{split}/<stem>.txt      # yolo
      annotations/{split}.json       # coco
      masks/{split}/<stem>.png       # masks
      data.yaml                      # yolo dataset file
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from perceptra_train.core.types import ImageResult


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

    def __init__(self, out_dir: Path, categories: list[str], task: str, shard_tag: str = "", **opts) -> None:
        self.out_dir = Path(out_dir)
        self.categories = categories
        self.task = task
        self.shard_tag = shard_tag
        if opts:
            raise TypeError(f"{type(self).__name__}: unknown options {sorted(opts)}")

    def write(self, result: ImageResult) -> None:
        raise NotImplementedError

    def finalize(self, splits: list[str]) -> None:
        """Called once after all shards are done (merges partial outputs)."""
