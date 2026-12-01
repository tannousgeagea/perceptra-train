"""Pipeline configuration (YAML <-> pydantic).

Component blocks (``source``, ``producers[]``, ``refiner``, ``filters[]``, filter
``model``) only fix ``type`` (+ a few structural keys); every other key is passed to
the component constructor, so plugins get their own parameters for free.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PATH_KEYS = {"path", "images", "labels", "annotations", "weights", "list_file", "names", "checkpoint_path"}


class _Component(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class SourceConfig(_Component):
    type: str = "folder"


class ModelConfig(_Component):
    type: str = "ultralytics"


class ProducerConfig(ModelConfig):
    name: str | None = None
    classes: list[str] | dict[str, str | None] | None = None


class RefinerConfig(_Component):
    type: str = "ultralytics_sam"


class FilterConfig(_Component):
    name: str | None = None
    model: ModelConfig | None = None
    refine: RefinerConfig | None = None

    @model_validator(mode="after")
    def _check(self) -> FilterConfig:
        if self.type == "model" and self.model is None:
            raise ValueError("filter of type 'model' needs a 'model:' block")
        return self


class MergeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    iou: float = Field(0.6, ge=0, le=1)
    class_agnostic: bool = False
    use_masks: bool = True


class WriterConfig(_Component):
    pass


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dir: Path
    task: Literal["detect", "segment"] = "segment"
    # split_first: train/images + train/labels (Roboflow-style)
    # images_first: images/train + labels/train (Ultralytics coco8-style)
    layout: Literal["split_first", "images_first"] = "split_first"
    formats: list[WriterConfig] = Field(default_factory=lambda: [WriterConfig(type="yolo")])
    classes: list[str] | None = None  # fixes category order; default = order of appearance
    split: dict[str, float] = Field(default_factory=lambda: {"train": 1.0})
    seed: int = 0
    link_images: Literal["symlink", "hardlink", "copy", "none"] = "symlink"
    visualize: int | bool = 0  # number of images (True = all)
    polygon_epsilon: float = Field(1.0, ge=0)  # Douglas-Peucker tolerance, pixels
    min_polygon_area: float = Field(4.0, ge=0)
    box_from_mask: bool = True  # detection boxes = tight box of the (possibly carved) mask

    @field_validator("formats", mode="before")
    @classmethod
    def _formats(cls, v: Any) -> Any:
        if isinstance(v, (str, dict)):
            v = [v]
        return [{"type": x} if isinstance(x, str) else x for x in v]

    @field_validator("split")
    @classmethod
    def _split(cls, v: dict[str, float]) -> dict[str, float]:
        if not v or any(r < 0 for r in v.values()) or sum(v.values()) <= 0:
            raise ValueError("split ratios must be non-negative and sum to > 0")
        total = sum(v.values())
        return {k: r / total for k, r in v.items()}


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device: str | int = "auto"
    batch_size: int = Field(4, ge=1)
    workers: int = Field(4, ge=1)  # image decoding threads
    write_workers: int = Field(4, ge=1)  # polygonisation / writing threads
    prefetch: int = Field(2, ge=1)  # batches decoded ahead
    resume: bool = True
    shard: str | None = None  # "i/N"
    limit: int | None = None

    @field_validator("shard")
    @classmethod
    def _shard(cls, v: str | None) -> str | None:
        if v is None:
            return v
        i, n = (int(x) for x in v.split("/"))
        if not (n >= 1 and 0 <= i < n):
            raise ValueError("shard must be 'i/N' with 0 <= i < N")
        return v

    @property
    def shard_index(self) -> tuple[int, int]:
        if not self.shard:
            return 0, 1
        i, n = (int(x) for x in self.shard.split("/"))
        return i, n


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    name: str | None = None
    source: SourceConfig
    producers: list[ProducerConfig] = Field(min_length=1)
    merge: MergeConfig | None = None
    refiner: RefinerConfig | None = None
    filters: list[FilterConfig] = Field(default_factory=list)
    output: OutputConfig
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @model_validator(mode="after")
    def _names(self) -> PipelineConfig:
        def default_name(c: _Component, fallback: str) -> str:
            w = c.params.get("weights")
            return Path(str(w)).stem if w else fallback

        seen: set[str] = set()
        for i, p in enumerate(self.producers):
            p.name = p.name or default_name(p, f"{p.type}{i}")
            if p.name in seen:
                raise ValueError(f"duplicate producer name {p.name!r}")
            seen.add(p.name)
        seen = set()
        for i, f in enumerate(self.filters):
            if f.name is None:
                f.name = default_name(f.model, f.type) if f.model is not None else f.type
                if f.name in seen:
                    f.name = f"{f.name}{i}"
            if f.name in seen:
                raise ValueError(f"duplicate filter name {f.name!r}")
            seen.add(f.name)
        if self.output.task == "segment" and self.refiner is None:
            # Detectors cannot provide masks; this is re-checked against the real model
            # tasks at build time, here we only catch the obvious 'annotations' case.
            if any(p.type == "annotations" for p in self.producers):
                raise ValueError(
                    "task 'segment' with an 'annotations' producer needs a 'refiner' (e.g. SAM)"
                )
        return self

    # ------------------------------------------------------------------ io
    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> PipelineConfig:
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        data = _resolve_paths(data, path.parent.resolve())
        for dotted, value in (overrides or {}).items():
            _set_dotted(data, dotted, value)
        return cls.model_validate(data)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self.model_dump_json())

    def fingerprint(self) -> str:
        """Hash of everything that changes the produced labels (runtime knobs excluded)."""
        d = self.to_dict()
        d.pop("runtime", None)
        d.pop("name", None)
        for k in ("dir", "visualize", "link_images"):
            d["output"].pop(k, None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _resolve_paths(data: Any, base: Path) -> Any:
    """Make input paths relative to the YAML file when they exist there."""
    if isinstance(data, dict):
        out = {}
        for k, v in data.items():
            if k in _PATH_KEYS and isinstance(v, str) and not Path(v).expanduser().is_absolute():
                cand = base / v
                out[k] = str(cand) if cand.exists() else v
            else:
                out[k] = _resolve_paths(v, base)
        return out
    if isinstance(data, list):
        return [_resolve_paths(v, base) for v in data]
    return data


def _set_dotted(data: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = data
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value
