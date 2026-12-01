"""Model-free rule filters (vectorised, per image)."""

from __future__ import annotations

import cv2
import numpy as np

from perceptra_train.core import geometry as G
from perceptra_train.core.registry import register
from perceptra_train.core.types import Frame, Instances
from perceptra_train.filters.base import BaseFilter


@register("filter", "score")
class ScoreFilter(BaseFilter):
    def __init__(self, min: float = 0.0, max: float = 1.0, name: str = "score") -> None:
        self.min, self.max, self.name = min, max, name

    def keep(self, inst: Instances, frame: Frame) -> np.ndarray:
        return (inst.scores >= self.min) & (inst.scores <= self.max)


@register("filter", "area")
class AreaFilter(BaseFilter):
    """Mask area (box area when no mask). ``relative: true`` -> fractions of the image area."""

    def __init__(
        self, min: float | None = None, max: float | None = None, relative: bool = False, name: str = "area"
    ) -> None:
        self.min, self.max, self.relative, self.name = min, max, relative, name

    def keep(self, inst: Instances, frame: Frame) -> np.ndarray:
        a = inst.areas()
        if self.relative:
            a = a / float(frame.size[0] * frame.size[1])
        k = np.ones(len(inst), dtype=bool)
        if self.min is not None:
            k &= a >= self.min
        if self.max is not None:
            k &= a <= self.max
        return k


@register("filter", "classes")
class ClassFilter(BaseFilter):
    """Keep only (``keep``) or remove (``drop``) output categories by name."""

    def __init__(self, keep: list[str] | None = None, drop: list[str] | None = None, name: str = "classes") -> None:
        if (keep is None) == (drop is None):
            raise ValueError("classes filter needs exactly one of 'keep' or 'drop'")
        self._keep, self._drop, self.name = keep, drop, name
        self._ids = np.zeros(0, np.int64)

    def bind(self, categories: list[str]) -> None:
        names = self._keep if self._keep is not None else self._drop
        unknown = [n for n in names if n not in categories]
        if unknown:
            raise ValueError(f"classes filter: {unknown} not in output categories {categories}")
        self._ids = np.array([categories.index(n) for n in names], dtype=np.int64)

    def keep(self, inst: Instances, frame: Frame) -> np.ndarray:
        hit = np.isin(inst.class_ids, self._ids)
        return hit if self._keep is not None else ~hit


@register("filter", "border")
class BorderFilter(BaseFilter):
    """Drop instances whose box touches the selected image borders (within ``margin`` px).

    Truncated objects are often poor training targets for size-sensitive tasks.
    """

    def __init__(
        self, margin: int = 2, sides: list[str] = ("left", "top", "right", "bottom"), name: str = "border"
    ) -> None:
        self.margin, self.sides, self.name = margin, set(sides), name

    def keep(self, inst: Instances, frame: Frame) -> np.ndarray:
        h, w = frame.size
        b, m = inst.boxes, self.margin
        touch = np.zeros(len(inst), dtype=bool)
        if "left" in self.sides:
            touch |= b[:, 0] <= m
        if "top" in self.sides:
            touch |= b[:, 1] <= m
        if "right" in self.sides:
            touch |= b[:, 2] >= w - m
        if "bottom" in self.sides:
            touch |= b[:, 3] >= h - m
        return ~touch


@register("filter", "aspect_ratio")
class AspectRatioFilter(BaseFilter):
    """Box width / height within [min, max]."""

    def __init__(self, min: float = 0.0, max: float = float("inf"), name: str = "aspect_ratio") -> None:
        self.min, self.max, self.name = min, max, name

    def keep(self, inst: Instances, frame: Frame) -> np.ndarray:
        w = inst.boxes[:, 2] - inst.boxes[:, 0]
        h = np.maximum(inst.boxes[:, 3] - inst.boxes[:, 1], 1e-6)
        r = w / h
        return (r >= self.min) & (r <= self.max)


@register("filter", "roi")
class ROIFilter(BaseFilter):
    """Keep instances lying inside a region of interest (static cameras: bunker area, belt, ...).

    Args:
        polygon: [[x, y], ...] vertices; normalised [0, 1] when ``normalized``.
        min_ioa: minimum share of the instance inside the ROI.
        invert: keep instances *outside* the ROI instead (exclusion zone).
    """

    def __init__(
        self,
        polygon: list[list[float]],
        normalized: bool = True,
        min_ioa: float = 0.5,
        invert: bool = False,
        name: str = "roi",
    ) -> None:
        self.polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        if len(self.polygon) < 3:
            raise ValueError("roi polygon needs at least 3 points")
        self.normalized, self.min_ioa, self.invert, self.name = normalized, min_ioa, invert, name
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def _mask(self, size: tuple[int, int]) -> np.ndarray:
        if size not in self._cache:
            h, w = size
            pts = self.polygon * ([w, h] if self.normalized else [1, 1])
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            self._cache[size] = m.astype(bool)
        return self._cache[size]

    def keep(self, inst: Instances, frame: Frame) -> np.ndarray:
        roi = self._mask(frame.size)
        ioa = np.zeros(len(inst))
        for i in range(len(inst)):
            m = inst.mask_at(i)
            if m is None:
                m = G.box_to_crop(inst.boxes[i], frame.size)
                if m is None:
                    continue
            crop, x0, y0 = m
            sub = roi[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]]
            ioa[i] = np.count_nonzero(crop & sub) / max(np.count_nonzero(crop), 1)
        inside = ioa >= self.min_ioa
        return ~inside if self.invert else inside
