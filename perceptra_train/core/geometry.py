"""Vectorised box / crop-mask geometry.

All masks here are *crop masks*: ``(crop: bool[h, w], x0, y0)`` placed at
``(x0, y0)`` in image coordinates. Every operation touches only the
overlapping window of two crops, so cost scales with object size, not image size.
"""

from __future__ import annotations

import cv2
import numpy as np

CropMask = tuple[np.ndarray, int, int]


# --------------------------------------------------------------------- boxes
def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def box_intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection area, (N, M)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    return wh[..., 0] * wh[..., 1]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = box_intersection(a, b)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def box_ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over area of ``a`` (share of each ``a`` box covered by each ``b`` box)."""
    inter = box_intersection(a, b)
    area = box_area(a)[:, None]
    return np.where(area > 0, inter / np.maximum(area, 1e-9), 0.0)


def expand_boxes(boxes: np.ndarray, px: float, image_size: tuple[int, int]) -> np.ndarray:
    """Grow boxes by ``px`` on every side, clipped to the image."""
    h, w = image_size
    out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    out[:, :2] -= px
    out[:, 2:] += px
    return clip_boxes(out, image_size)


def clip_boxes(boxes: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    h, w = image_size
    out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out


def int_box(box: np.ndarray, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Outer integer pixel window of a float box, clipped to the image."""
    h, w = image_size
    x0 = int(np.clip(np.floor(box[0]), 0, w))
    y0 = int(np.clip(np.floor(box[1]), 0, h))
    x1 = int(np.clip(np.ceil(box[2]), 0, w))
    y1 = int(np.clip(np.ceil(box[3]), 0, h))
    return x0, y0, x1, y1


# --------------------------------------------------------------- crop masks
def crop_bbox(crop: np.ndarray, x0: int, y0: int) -> tuple[int, int, int, int] | None:
    """Tight xyxy box (exclusive max) of a crop mask, None when empty."""
    rows = np.flatnonzero(crop.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(crop.any(axis=0))
    return x0 + int(cols[0]), y0 + int(rows[0]), x0 + int(cols[-1]) + 1, y0 + int(rows[-1]) + 1


def tighten(crop: np.ndarray, x0: int, y0: int) -> CropMask | None:
    """Shrink a crop to its non-zero extent."""
    bb = crop_bbox(crop, x0, y0)
    if bb is None:
        return None
    bx0, by0, bx1, by1 = bb
    return crop[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0], bx0, by0


def from_full(mask: np.ndarray) -> CropMask | None:
    return tighten(np.asarray(mask, dtype=bool), 0, 0)


def paste(crop: np.ndarray, x0: int, y0: int, image_size: tuple[int, int]) -> np.ndarray:
    h, w = image_size
    full = np.zeros((h, w), dtype=bool)
    ch, cw = crop.shape
    full[y0 : y0 + ch, x0 : x0 + cw] = crop[: max(0, h - y0), : max(0, w - x0)]
    return full


def _window(a: tuple[int, int, int, int], b: tuple[int, int, int, int]):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def crop_extent(crop: np.ndarray, x0: int, y0: int) -> tuple[int, int, int, int]:
    return x0, y0, x0 + crop.shape[1], y0 + crop.shape[0]


def crop_box_intersection(crop: np.ndarray, x0: int, y0: int, box) -> int:
    """Number of mask pixels inside an (integer-rounded) box."""
    win = _window(crop_extent(crop, x0, y0), tuple(int(round(v)) for v in box))
    if win is None:
        return 0
    wx0, wy0, wx1, wy1 = win
    return int(np.count_nonzero(crop[wy0 - y0 : wy1 - y0, wx0 - x0 : wx1 - x0]))


def crop_crop_intersection(a: CropMask, b: CropMask) -> int:
    ca, ax, ay = a
    cb, bx, by = b
    win = _window(crop_extent(ca, ax, ay), crop_extent(cb, bx, by))
    if win is None:
        return 0
    x0, y0, x1, y1 = win
    return int(
        np.count_nonzero(
            ca[y0 - ay : y1 - ay, x0 - ax : x1 - ax] & cb[y0 - by : y1 - by, x0 - bx : x1 - bx]
        )
    )


def window_of(crop_or_box, x0: int | None = None, y0: int | None = None):
    if x0 is None:
        return tuple(int(round(v)) for v in crop_or_box)
    return crop_extent(crop_or_box, x0, y0)


def region_in_window(
    window: tuple[int, int, int, int],
    boxes: np.ndarray,
    masks: list[CropMask | None],
) -> np.ndarray:
    """Rasterise the union of regions (box, or mask when available) into ``window``."""
    wx0, wy0, wx1, wy1 = window
    out = np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
    for box, m in zip(boxes, masks):
        if m is None:
            win = _window(window, tuple(int(round(v)) for v in box))
            if win is not None:
                x0, y0, x1, y1 = win
                out[y0 - wy0 : y1 - wy0, x0 - wx0 : x1 - wx0] = True
        else:
            crop, mx, my = m
            win = _window(window, crop_extent(crop, mx, my))
            if win is not None:
                x0, y0, x1, y1 = win
                out[y0 - wy0 : y1 - wy0, x0 - wx0 : x1 - wx0] |= crop[
                    y0 - my : y1 - my, x0 - mx : x1 - mx
                ]
    return out


def dilate_crop(crop: np.ndarray, x0: int, y0: int, px: int, image_size: tuple[int, int]) -> CropMask:
    """Morphological dilation that grows the crop canvas (clipped to the image)."""
    if px <= 0:
        return crop, x0, y0
    h, w = image_size
    nx0, ny0 = max(0, x0 - px), max(0, y0 - px)
    nx1, ny1 = min(w, x0 + crop.shape[1] + px), min(h, y0 + crop.shape[0] + px)
    canvas = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
    canvas[y0 - ny0 : y0 - ny0 + crop.shape[0], x0 - nx0 : x0 - nx0 + crop.shape[1]] = crop
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(canvas, k).astype(bool), nx0, ny0


# ------------------------------------------------------------------ polygons
def mask_to_polygons(
    crop: np.ndarray,
    x0: int,
    y0: int,
    epsilon: float = 1.0,
    min_area: float = 4.0,
) -> list[np.ndarray]:
    """External contours as float32 (K, 2) arrays in image coordinates, largest first.

    ``epsilon`` is the Douglas-Peucker tolerance in pixels (0 disables simplification).
    """
    if crop.size == 0:
        return []
    padded = np.pad(crop.astype(np.uint8), 1)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: list[tuple[float, np.ndarray]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        if epsilon > 0:
            c = cv2.approxPolyDP(c, epsilon, True)
        if len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(np.float32)
        pts += np.array([x0 - 1, y0 - 1], dtype=np.float32)
        polys.append((area, pts))
    polys.sort(key=lambda t: -t[0])
    return [p for _, p in polys]


def polygons_to_crop(polygons: list[np.ndarray], image_size: tuple[int, int]) -> CropMask | None:
    if not polygons:
        return None
    allpts = np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for p in polygons])
    h, w = image_size
    x0 = int(np.clip(np.floor(allpts[:, 0].min()), 0, w))
    y0 = int(np.clip(np.floor(allpts[:, 1].min()), 0, h))
    x1 = int(np.clip(np.ceil(allpts[:, 0].max()) + 1, 0, w))
    y1 = int(np.clip(np.ceil(allpts[:, 1].max()) + 1, 0, h))
    if x1 <= x0 or y1 <= y0:
        return None
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(
        canvas,
        [np.round(np.asarray(p, np.float32).reshape(-1, 2) - [x0, y0]).astype(np.int32) for p in polygons],
        1,
    )
    return tighten(canvas.astype(bool), x0, y0)


def box_to_crop(box: np.ndarray, image_size: tuple[int, int]) -> CropMask | None:
    x0, y0, x1, y1 = int_box(box, image_size)
    if x1 <= x0 or y1 <= y0:
        return None
    return np.ones((y1 - y0, x1 - x0), dtype=bool), x0, y0


# ----------------------------------------------------------------------- RLE
def rle_encode(full_mask: np.ndarray) -> dict:
    """COCO RLE. Uses pycocotools (compressed) when available, else uncompressed counts."""
    try:
        from pycocotools import mask as mask_utils

        rle = mask_utils.encode(np.asfortranarray(full_mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("ascii")
        return rle
    except ImportError:
        return rle_encode_uncompressed(full_mask)


def rle_encode_uncompressed(full_mask: np.ndarray) -> dict:
    """Uncompressed COCO RLE (column-major runs, starting with a zero-run)."""
    flat = np.asarray(full_mask, dtype=np.uint8).ravel(order="F")
    counts: list[int] = []
    if flat.size:
        change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        bounds = np.concatenate([[0], change, [flat.size]])
        counts = np.diff(bounds).astype(int).tolist()
        if flat[0] == 1:
            counts = [0] + counts
    return {"size": [int(full_mask.shape[0]), int(full_mask.shape[1])], "counts": counts}
