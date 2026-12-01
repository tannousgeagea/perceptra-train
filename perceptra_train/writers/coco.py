"""COCO detection / instance-segmentation writer (streaming).

Each image appends one JSON line to ``_parts/coco/{split}{shard}.jsonl``.
``finalize`` merges every part (all shards, all resumed runs), de-duplicates by
file name (last write wins), assigns ids deterministically and writes
``{split}/annotations.json`` (or ``annotations/{split}.json`` with the
``images_first`` layout). Memory stays flat during the run regardless of size.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from perceptra_train.core import geometry as G
from perceptra_train.core.registry import register
from perceptra_train.core.types import ImageResult
from perceptra_train.writers.base import Writer, atomic_write_text


@register("writer", "coco")
class COCOWriter(Writer):
    """Args:
    mask_format: "polygon" (all external contours) or "rle" (exact, keeps holes).
    include_empty: list images without annotations (negatives).
    """

    def __init__(
        self,
        out_dir: Path,
        categories: list[str],
        task: str,
        shard_tag: str = "",
        layout: str = "split_first",
        mask_format: str = "polygon",
        include_empty: bool = True,
    ) -> None:
        super().__init__(out_dir, categories, task, shard_tag, layout)
        if mask_format not in ("polygon", "rle"):
            raise ValueError("mask_format must be 'polygon' or 'rle'")
        self.mask_format = mask_format
        self.include_empty = include_empty
        self.parts_dir = self.out_dir / "_parts" / "coco"
        self._lock = threading.Lock()
        self._handles: dict[str, object] = {}

    def _record(self, result: ImageResult) -> dict:
        h, w = result.frame.size
        inst = result.kept
        anns = []
        for i in range(len(inst)):
            x1, y1, x2, y2 = (float(v) for v in inst.boxes[i])
            ann = {
                "category_id": int(inst.class_ids[i]) + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(inst.scores[i]), 4),
                "iscrowd": 0,
            }
            m = inst.mask_at(i)
            if self.task == "segment" and m is not None:
                ann["area"] = int(np.count_nonzero(m[0]))
                if self.mask_format == "rle":
                    ann["segmentation"] = G.rle_encode(G.paste(m[0], m[1], m[2], (h, w)))
                else:
                    polys = result.polygons[i] if result.polygons else []
                    segs = [np.round(p, 2).ravel().tolist() for p in polys if len(p) >= 3]
                    if not segs:
                        continue
                    ann["segmentation"] = segs
            else:
                ann["area"] = round((x2 - x1) * (y2 - y1), 2)
                ann["segmentation"] = []
            anns.append(ann)
        return {"file_name": result.frame.record.flat_name, "width": w, "height": h,
                "source": result.frame.record.key, "annotations": anns}

    def write(self, result: ImageResult) -> None:
        rec = self._record(result)
        if not rec["annotations"] and not self.include_empty:
            return
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        with self._lock:
            fh = self._handles.get(result.split)
            if fh is None:
                self.parts_dir.mkdir(parents=True, exist_ok=True)
                fh = open(self.parts_dir / f"{result.split}{self.shard_tag}.jsonl", "a")
                self._handles[result.split] = fh
            fh.write(line)
            fh.flush()

    def close(self) -> None:
        with self._lock:
            for fh in self._handles.values():
                fh.close()
            self._handles.clear()

    def finalize(self, splits: list[str]) -> None:
        self.close()
        categories = [{"id": i + 1, "name": n, "supercategory": ""} for i, n in enumerate(self.categories)]
        for split in splits:
            records: dict[str, dict] = {}
            for part in sorted(self.parts_dir.glob(f"{split}*.jsonl")):
                stem = part.stem
                if stem != split and not stem.startswith(f"{split}.shard"):
                    continue  # e.g. "train" must not swallow "trainval"
                with open(part) as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue  # truncated line from an interrupted run
                        records[rec["file_name"]] = rec
            images, annotations = [], []
            for img_id, name in enumerate(sorted(records), start=1):
                rec = records[name]
                images.append({"id": img_id, "file_name": name, "width": rec["width"],
                               "height": rec["height"], "source": rec.get("source", name)})
                for ann in rec["annotations"]:
                    annotations.append({"id": len(annotations) + 1, "image_id": img_id, **ann})
            out = {
                "info": {"description": "generated by perceptra-train"},
                "licenses": [],
                "images": images,
                "annotations": annotations,
                "categories": categories,
            }
            atomic_write_text(self.annotations_path(split), json.dumps(out))

    def annotations_path(self, split: str) -> Path:
        if self.layout == "split_first":
            return self.out_dir / split / "annotations.json"  # file_name is relative to {split}/images/
        return self.out_dir / "annotations" / f"{split}.json"  # file_name is relative to images/{split}/
