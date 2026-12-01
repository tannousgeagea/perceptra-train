"""Audit visualisations: kept instances in class colours, removed ones in red with the
filter reason, filter-model detections as yellow boxes, dropped images with a banner."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from perceptra_train.core.types import ImageResult, Instances

# BGR, no reds: red is reserved for removed instances
_PALETTE = np.array(
    [[10, 249, 72], [187, 212, 0], [255, 194, 0], [23, 204, 146], [255, 115, 100], [134, 219, 61],
     [168, 153, 44], [255, 56, 203], [52, 147, 26], [236, 24, 0], [147, 69, 52], [133, 0, 82]],
    dtype=np.uint8,
)
RED = (0, 0, 255)
YELLOW = (0, 230, 255)


def _paint(canvas: np.ndarray, inst: Instances, colors, alpha: float, labels: list[str], thick: int) -> None:
    overlay = canvas.copy()
    for i in range(len(inst)):
        color = tuple(int(c) for c in colors[i])
        m = inst.mask_at(i)
        if m is not None:
            crop, x0, y0 = m
            region = overlay[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]]
            region[crop] = color
            cnts, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, cnts, -1, color, thick, offset=(x0, y0))
        else:
            x1, y1, x2, y2 = inst.boxes[i].astype(int)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)
    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, dst=canvas)
    for i in range(len(inst)):
        if labels[i]:
            x1, y1 = inst.boxes[i, :2].astype(int)
            cv2.putText(canvas, labels[i], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * thick, tuple(int(c) for c in colors[i]), max(1, thick - 1), cv2.LINE_AA)


def render(result: ImageResult, categories: list[str], max_side: int = 1600) -> np.ndarray:
    img = result.frame.image.copy()
    h, w = img.shape[:2]
    thick = max(1, int(round(max(h, w) / 800)))
    kept = result.kept
    colors = _PALETTE[kept.class_ids % len(_PALETTE)] if len(kept) else []
    _paint(img, kept, colors, 0.35, [categories[c] if c < len(categories) else str(c) for c in kept.class_ids], thick)
    for reason, rem in result.removed:
        if len(rem):
            _paint(img, rem, [RED] * len(rem), 0.25, [f"x {reason}"] * len(rem), thick)
    for name, ov in result.overlays:
        for b in ov.boxes.astype(int):
            cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), YELLOW, thick + 1)
            cv2.putText(img, name, (b[0], b[1] + 20 * thick), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * thick, YELLOW, thick)
    banner = f"kept {len(kept)}  removed {sum(len(r) for _, r in result.removed)}"
    if result.dropped_by:
        banner = f"IMAGE DROPPED by {result.dropped_by}"
    cv2.rectangle(img, (0, 0), (w, 34 * thick), (0, 0, 0), -1)
    cv2.putText(img, banner, (8, 26 * thick), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * thick,
                RED if result.dropped_by else (255, 255, 255), thick + 1, cv2.LINE_AA)
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def save_visualization(result: ImageResult, categories: list[str], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.frame.record.stem}.jpg"
    cv2.imwrite(str(path), render(result, categories), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path
