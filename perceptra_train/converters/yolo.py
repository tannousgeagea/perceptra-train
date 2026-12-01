"""Legacy YOLO helper (deprecated: use ``perceptra_train.sources.yolo`` / ``writers.yolo``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from perceptra_train.sources.base import IMAGE_EXTENSIONS


class YOLOConverter:
    def load_annotations(self, labels_dir: Path, images_dir: Path) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Return ``[(image_info, [box_info, ...]), ...]`` with absolute x1, y1, x2, y2 boxes."""
        out = []
        for idx, label_file in enumerate(sorted(Path(labels_dir).glob("*.txt"))):
            image_path = next(
                (Path(images_dir) / f"{label_file.stem}{e}" for e in IMAGE_EXTENSIONS
                 if (Path(images_dir) / f"{label_file.stem}{e}").exists()),
                None,
            )
            if image_path is None:
                continue
            with Image.open(image_path) as im:  # reads the header only
                w, h = im.size
            boxes = []
            for line in label_file.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                c = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                boxes.append(
                    {
                        "box": (int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)),
                        "category_id": c,
                        "class_name": f"class_{c}",
                    }
                )
            out.append(({"file_name": image_path.name, "id": idx, "width": w, "height": h}, boxes))
        return out

    def save_results(self, output_path: Path, results: list[dict[str, Any]], image_shape: tuple[int, ...]) -> None:
        """Write YOLO segmentation lines (largest polygon per instance)."""
        h, w = image_shape[:2]
        with open(output_path, "w") as f:
            for r in results:
                if not r["polygons"]:
                    continue
                poly = max(r["polygons"], key=len)
                coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly)
                f.write(f"{r['category_id']} {coords}\n")
