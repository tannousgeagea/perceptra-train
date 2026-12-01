"""YOLO detection / segmentation labels + data.yaml."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from perceptra_train.core.registry import register
from perceptra_train.core.types import ImageResult
from perceptra_train.writers.base import Writer, atomic_write_text


def _fmt(v: np.ndarray) -> str:
    return " ".join(f"{x:.6f}" for x in v)


@register("writer", "yolo")
class YOLOWriter(Writer):
    """Args:
    include_empty: write an empty label file for images without instances
        (background negatives; recommended for real-world data such as empty bunkers).
    """

    def __init__(
        self, out_dir: Path, categories: list[str], task: str, shard_tag: str = "",
        layout: str = "split_first", include_empty: bool = True,
    ) -> None:
        super().__init__(out_dir, categories, task, shard_tag, layout)
        self.include_empty = include_empty

    def lines(self, result: ImageResult) -> list[str]:
        h, w = result.frame.size
        inst = result.kept
        out = []
        scale = np.array([w, h], dtype=np.float64)
        for i in range(len(inst)):
            c = int(inst.class_ids[i])
            if self.task == "segment":
                polys = result.polygons[i] if result.polygons else []
                if not polys:
                    continue
                pts = np.clip(polys[0] / scale, 0.0, 1.0).ravel()
                out.append(f"{c} {_fmt(pts)}")
            else:
                x1, y1, x2, y2 = inst.boxes[i].astype(np.float64)
                box = np.clip([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h], 0, 1)
                out.append(f"{c} {_fmt(box)}")
        return out

    def write(self, result: ImageResult) -> None:
        lines = self.lines(result)
        if not lines and not self.include_empty:
            return
        path = self.dir(result.split, "labels") / f"{result.frame.record.stem}.txt"
        atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))

    def finalize(self, splits: list[str]) -> None:
        data = {"path": str(self.out_dir.resolve())}
        for s in splits:
            data[s] = self.dir(s, "images").relative_to(self.out_dir).as_posix()
        if "val" not in data and "train" in data:
            data["val"] = data["train"]  # ultralytics requires a val split
        data["names"] = dict(enumerate(self.categories))
        atomic_write_text(self.out_dir / "data.yaml", yaml.safe_dump(data, sort_keys=False))
