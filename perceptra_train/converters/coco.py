"""Legacy COCO helper (deprecated: use ``perceptra_train.sources.coco`` / ``writers.coco``)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


class COCOConverter:
    """Read COCO detection boxes and build COCO segmentation output (legacy API)."""

    def load_annotations(self, json_path: Path, images_dir: Path) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Return ``[(image_info, [box_info, ...]), ...]`` (boxes as x1, y1, x2, y2)."""
        with open(json_path) as f:
            coco = json.load(f)
        categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
        boxes: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            x, y, w, h = ann["bbox"]
            boxes[ann["image_id"]].append(
                {
                    "box": (int(x), int(y), int(x + w), int(y + h)),
                    "category_id": ann["category_id"],
                    "class_name": categories.get(ann["category_id"], "unknown"),
                }
            )
        self.original_coco = coco
        return [(img, boxes[img["id"]]) for img in coco.get("images", []) if boxes.get(img["id"])]

    def init_output(self, *_: Any) -> dict[str, Any]:
        return {
            "images": [],
            "categories": self.original_coco.get("categories", []),
            "annotations": [],
            "info": self.original_coco.get("info", {}),
            "licenses": self.original_coco.get("licenses", []),
        }

    def add_results(self, output: dict[str, Any], img_info: dict[str, Any], results: list[dict[str, Any]]) -> None:
        if results and all(im["id"] != img_info["id"] for im in output["images"]):
            output["images"].append(img_info)
        for r in results:
            x1, y1, x2, y2 = r["bbox"]
            output["annotations"].append(
                {
                    "id": len(output["annotations"]) + 1,
                    "image_id": img_info["id"],
                    "category_id": r["category_id"],
                    "segmentation": [[c for pt in poly for c in pt] for poly in r["polygons"]],
                    "area": float(r["area"]),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "iscrowd": 0,
                }
            )

    def save_output(self, output: dict[str, Any], output_path: Path) -> None:
        with open(output_path, "w") as f:
            json.dump(output, f)
