"""Core data types shared by every pipeline stage.

Design notes
------------
* ``Instances`` is a struct-of-arrays container: boxes/scores/class ids are numpy
  arrays so every filter is vectorised.
* Masks are stored as **tight crops** (``masks[i]`` is a bool array whose top-left
  corner sits at ``origins[i]`` in image coordinates). A full-resolution
  ``N x H x W`` tensor for 300 instances on a 5 MP frame is ~1.5 GB; crops cost
  only the sum of the instance areas, which keeps memory flat on dense scenes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass
class ImageRecord:
    """A single image to process (cheap: nothing is decoded yet)."""

    key: str  # stable unique id: posix path relative to the source root
    path: Path
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def flat_name(self) -> str:
        """File name that is unique inside a flat output directory."""
        return self.key.replace("/", "__")

    @property
    def stem(self) -> str:
        return Path(self.flat_name).stem


@dataclass
class Frame:
    """A decoded image travelling through the pipeline (BGR, uint8, HxWx3)."""

    record: ImageRecord
    image: np.ndarray

    @property
    def size(self) -> tuple[int, int]:
        """(height, width)."""
        return self.image.shape[0], self.image.shape[1]


class Instances:
    """A set of object instances on one image.

    Attributes:
        boxes: (N, 4) float32 xyxy in absolute pixels.
        scores: (N,) float32.
        class_ids: (N,) int64. Meaning depends on context: native model ids
            inside a producer, output-category indices after class mapping.
        masks: optional list of N bool crops (entries may be ``None`` for
            instances without a mask, e.g. coming from a detector).
        origins: (N, 2) int32 (x0, y0) of every crop.
        sources: (N,) object array with the producer name of each instance.
        image_size: (height, width).
    """

    __slots__ = ("boxes", "scores", "class_ids", "masks", "origins", "sources", "image_size")

    def __init__(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        image_size: tuple[int, int],
        masks: list[np.ndarray | None] | None = None,
        origins: np.ndarray | None = None,
        sources: np.ndarray | None = None,
    ) -> None:
        n = len(boxes)
        self.boxes = np.asarray(boxes, dtype=np.float32).reshape(n, 4)
        self.scores = np.asarray(scores, dtype=np.float32).reshape(n)
        self.class_ids = np.asarray(class_ids, dtype=np.int64).reshape(n)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        if masks is not None:
            if len(masks) != n:
                raise ValueError(f"masks has {len(masks)} entries, expected {n}")
            if origins is None:
                raise ValueError("origins are required when masks are given")
            origins = np.asarray(origins, dtype=np.int32).reshape(n, 2)
        self.masks = masks
        self.origins = origins
        if sources is None:
            sources = np.full(n, "", dtype=object)
        self.sources = np.asarray(sources, dtype=object).reshape(n)

    # ------------------------------------------------------------------ basics
    @classmethod
    def empty(cls, image_size: tuple[int, int], with_masks: bool = False) -> Instances:
        return cls(
            np.zeros((0, 4), np.float32),
            np.zeros(0, np.float32),
            np.zeros(0, np.int64),
            image_size,
            masks=[] if with_masks else None,
            origins=np.zeros((0, 2), np.int32) if with_masks else None,
        )

    def __len__(self) -> int:
        return len(self.boxes)

    def __repr__(self) -> str:
        return (
            f"Instances(n={len(self)}, image_size={self.image_size}, "
            f"masks={'yes' if self.masks is not None else 'no'})"
        )

    @property
    def has_masks(self) -> bool:
        """True when *every* instance carries a mask."""
        return self.masks is not None and all(m is not None for m in self.masks)

    def mask_at(self, i: int) -> tuple[np.ndarray, int, int] | None:
        if self.masks is None or self.masks[i] is None:
            return None
        x0, y0 = self.origins[i]
        return self.masks[i], int(x0), int(y0)

    def select(self, index: np.ndarray | Sequence[int] | slice) -> Instances:
        """Subset by bool mask, integer indices or slice."""
        if isinstance(index, slice):
            idx = np.arange(len(self))[index]
        else:
            idx = np.asarray(index)
            if idx.dtype == bool:
                idx = np.flatnonzero(idx)
        idx = idx.astype(np.int64)
        masks = None if self.masks is None else [self.masks[i] for i in idx]
        origins = None if self.origins is None else self.origins[idx]
        return Instances(
            self.boxes[idx],
            self.scores[idx],
            self.class_ids[idx],
            self.image_size,
            masks=masks,
            origins=origins,
            sources=self.sources[idx],
        )

    __getitem__ = select

    @staticmethod
    def cat(items: Sequence[Instances], image_size: tuple[int, int] | None = None) -> Instances:
        items = [it for it in items if it is not None]
        if not items:
            if image_size is None:
                raise ValueError("cannot concatenate an empty list without image_size")
            return Instances.empty(image_size)
        size = items[0].image_size
        any_masks = any(it.masks is not None for it in items)
        masks: list[np.ndarray | None] | None = None
        origins = None
        if any_masks:
            masks = []
            origin_parts = []
            for it in items:
                if it.masks is None:
                    masks.extend([None] * len(it))
                    origin_parts.append(np.zeros((len(it), 2), np.int32))
                else:
                    masks.extend(it.masks)
                    origin_parts.append(it.origins)
            origins = np.concatenate(origin_parts) if origin_parts else np.zeros((0, 2), np.int32)
        return Instances(
            np.concatenate([it.boxes for it in items]),
            np.concatenate([it.scores for it in items]),
            np.concatenate([it.class_ids for it in items]),
            size,
            masks=masks,
            origins=origins,
            sources=np.concatenate([it.sources for it in items]),
        )

    # -------------------------------------------------------------- geometry
    def areas(self) -> np.ndarray:
        """Mask pixel area where a mask exists, otherwise box area."""
        w = np.clip(self.boxes[:, 2] - self.boxes[:, 0], 0, None)
        h = np.clip(self.boxes[:, 3] - self.boxes[:, 1], 0, None)
        out = (w * h).astype(np.float64)
        if self.masks is not None:
            for i, m in enumerate(self.masks):
                if m is not None:
                    out[i] = float(np.count_nonzero(m))
        return out

    def boxes_from_masks(self) -> None:
        """Replace boxes with the tight bounding box of each mask (in place)."""
        if self.masks is None:
            return
        for i, m in enumerate(self.masks):
            if m is None or not m.any():
                continue
            ys = np.flatnonzero(m.any(axis=1))
            xs = np.flatnonzero(m.any(axis=0))
            x0, y0 = self.origins[i]
            self.boxes[i] = (x0 + xs[0], y0 + ys[0], x0 + xs[-1] + 1, y0 + ys[-1] + 1)

    def copy(self) -> Instances:
        return Instances(
            self.boxes.copy(),
            self.scores.copy(),
            self.class_ids.copy(),
            self.image_size,
            masks=None if self.masks is None else list(self.masks),
            origins=None if self.origins is None else self.origins.copy(),
            sources=self.sources.copy(),
        )


@dataclass
class ImageResult:
    """Everything the writers need for one image."""

    frame: Frame
    split: str
    kept: Instances
    removed: list[tuple[str, Instances]] = field(default_factory=list)  # (reason, instances)
    overlays: list[tuple[str, Instances]] = field(default_factory=list)  # filter detections
    dropped_by: str | None = None  # name of the filter that dropped the whole image
    raw_counts: dict[str, int] = field(default_factory=dict)  # per producer
    # per kept instance: polygons (largest first) in image coords; filled for segment tasks
    polygons: list[list[np.ndarray]] | None = None

    def removed_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for reason, inst in self.removed:
            out[reason] = out.get(reason, 0) + len(inst)
        return out
