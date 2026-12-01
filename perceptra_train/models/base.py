"""Model protocols and class mapping."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from perceptra_train.core.types import Frame, Instances


class Producer(Protocol):
    """Anything that turns frames into instances with *native* class ids.

    Attributes:
        names: native class id -> class name.
        task: "detect" or "segment" (whether masks are produced).
    """

    names: dict[int, str]
    task: str

    def predict(self, frames: Sequence[Frame]) -> list[Instances]: ...

    def close(self) -> None: ...


class Refiner(Protocol):
    """Adds (or replaces) masks for box-only instances."""

    def refine(self, frames: Sequence[Frame], instances: list[Instances]) -> list[Instances]: ...

    def close(self) -> None: ...


ClassSpec = list[str] | dict[str, str | None] | None


def build_class_map(native: dict[int, str], spec: ClassSpec) -> dict[int, str]:
    """Native class id -> output class name (ids absent from the result are dropped).

    ``spec`` may be:
      * ``None``: keep every class under its own name;
      * ``[a, b]``: keep only those native classes, same names;
      * ``{native: output | null}``: rename / merge classes; ``null`` drops.
        Classes not mentioned are dropped.
    """
    by_name = {v: k for k, v in native.items()}
    if spec is None:
        return dict(native)
    if isinstance(spec, (list, tuple)):
        unknown = [c for c in spec if c not in by_name]
        if unknown:
            raise ValueError(f"classes {unknown} not in model classes {sorted(by_name)}")
        return {by_name[c]: c for c in spec}
    unknown = [c for c in spec if c not in by_name]
    if unknown:
        raise ValueError(f"classes {unknown} not in model classes {sorted(by_name)}")
    return {by_name[k]: v for k, v in spec.items() if v is not None}


class MappedProducer:
    """Wraps a producer: applies the class map and tags instances with their source name."""

    def __init__(self, name: str, producer: Producer, class_map: dict[int, str], categories: list[str]):
        self.name = name
        self.producer = producer
        self.class_map = class_map
        lut_size = max(list(producer.names) + [0]) + 1
        self._lut = np.full(lut_size, -1, dtype=np.int64)
        for nid, out_name in class_map.items():
            self._lut[nid] = categories.index(out_name)

    @property
    def task(self) -> str:
        return self.producer.task

    def predict(self, frames: Sequence[Frame]) -> list[Instances]:
        out = []
        for inst in self.producer.predict(frames):
            ids = inst.class_ids
            valid = (ids >= 0) & (ids < len(self._lut))
            mapped = np.full(len(ids), -1, dtype=np.int64)
            mapped[valid] = self._lut[ids[valid]]
            inst = inst.select(mapped >= 0)
            inst.class_ids = mapped[mapped >= 0]
            inst.sources[:] = self.name
            out.append(inst)
        return out

    def close(self) -> None:
        self.producer.close()
