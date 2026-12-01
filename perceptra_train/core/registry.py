"""Tiny plugin registry so users can add backends without forking.

Example:
    >>> from perceptra_train.core.registry import register
    >>> @register("producer", "my_onnx")
    ... class MyOnnxModel: ...

Then reference it from YAML with ``type: my_onnx``.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

KINDS = ("source", "producer", "refiner", "filter", "writer")

_REGISTRY: dict[str, dict[str, Any]] = {k: {} for k in KINDS}

# Built-in components are imported lazily so optional heavy deps (ultralytics,
# torch, perceptra-seg) are only needed when actually referenced.
_BUILTINS: dict[str, dict[str, str]] = {
    "source": {
        "folder": "perceptra_train.sources.folder",
        "coco": "perceptra_train.sources.coco",
        "yolo": "perceptra_train.sources.yolo",
    },
    "producer": {
        "ultralytics": "perceptra_train.models.ultralytics",
        "annotations": "perceptra_train.models.annotations",
    },
    "refiner": {
        "ultralytics_sam": "perceptra_train.models.sam",
        "perceptra_seg": "perceptra_train.models.sam",
    },
    "filter": {
        "model": "perceptra_train.filters.model_filter",
        "score": "perceptra_train.filters.rules",
        "area": "perceptra_train.filters.rules",
        "classes": "perceptra_train.filters.rules",
        "border": "perceptra_train.filters.rules",
        "roi": "perceptra_train.filters.rules",
        "aspect_ratio": "perceptra_train.filters.rules",
    },
    "writer": {
        "yolo": "perceptra_train.writers.yolo",
        "coco": "perceptra_train.writers.coco",
        "masks": "perceptra_train.writers.masks",
    },
}


def register(kind: str, name: str) -> Callable[[Any], Any]:
    if kind not in _REGISTRY:
        raise ValueError(f"unknown component kind {kind!r}; expected one of {KINDS}")

    def deco(obj: Any) -> Any:
        _REGISTRY[kind][name] = obj
        return obj

    return deco


def get(kind: str, name: str) -> Any:
    if name not in _REGISTRY[kind] and name in _BUILTINS.get(kind, {}):
        importlib.import_module(_BUILTINS[kind][name])
    if name not in _REGISTRY[kind]:
        # allow fully-qualified "package.module:Class"
        if ":" in name:
            mod, attr = name.split(":", 1)
            return getattr(importlib.import_module(mod), attr)
        available = sorted(set(_REGISTRY[kind]) | set(_BUILTINS.get(kind, {})))
        raise KeyError(f"unknown {kind} type {name!r}; available: {available}")
    return _REGISTRY[kind][name]


def available(kind: str) -> list[str]:
    return sorted(set(_REGISTRY[kind]) | set(_BUILTINS.get(kind, {})))
