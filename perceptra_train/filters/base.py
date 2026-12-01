"""Filter protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from perceptra_train.core.types import Frame, Instances


@dataclass
class FilterOutput:
    kept: Instances
    removed: Instances | None = None
    drop_image: bool = False
    overlay: Instances | None = None  # e.g. the filter model's detections, for visualisation


class BaseFilter:
    """Base class. Subclasses implement ``apply`` (batched) or ``keep`` (per image, vectorised)."""

    name: str = "filter"
    #: image-level filters run *before* the producers so dropped images cost nothing
    image_level: bool = False

    def bind(self, categories: list[str]) -> None:
        """Called once with the output category names (for class-aware filters)."""

    def keep(self, inst: Instances, frame: Frame) -> np.ndarray:
        raise NotImplementedError

    def apply(self, frames: Sequence[Frame], instances: list[Instances]) -> list[FilterOutput]:
        out = []
        for frame, inst in zip(frames, instances):
            if len(inst) == 0:
                out.append(FilterOutput(inst))
                continue
            k = np.asarray(self.keep(inst, frame), dtype=bool)
            out.append(FilterOutput(inst.select(k), inst.select(~k) if (~k).any() else None))
        return out

    def close(self) -> None:
        pass
