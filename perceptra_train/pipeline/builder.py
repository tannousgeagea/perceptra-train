"""Config -> live components (models loaded once and shared)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from perceptra_train.core import registry
from perceptra_train.filters.base import BaseFilter
from perceptra_train.models.base import MappedProducer, build_class_map
from perceptra_train.pipeline.config import ModelConfig, PipelineConfig, RefinerConfig

logger = logging.getLogger(__name__)


@dataclass
class Pipeline:
    config: PipelineConfig
    source: Any
    producers: list[MappedProducer]
    categories: list[str]
    refiner: Any = None
    image_filters: list[BaseFilter] = field(default_factory=list)
    instance_filters: list[BaseFilter] = field(default_factory=list)
    _owned: list[Any] = field(default_factory=list)

    def close(self) -> None:
        for obj in self._owned:
            try:
                obj.close()
            except Exception:  # pragma: no cover
                logger.debug("error closing %s", obj, exc_info=True)
        self._owned.clear()


class _Builder:
    def __init__(self, cfg: PipelineConfig, refiner: Any = None) -> None:
        self.cfg = cfg
        self.cache: dict[str, Any] = {}
        self.owned: list[Any] = []
        self.refiner_override = refiner  # pre-built refiner, not owned (caller closes it)

    def _with_device(self, params: dict[str, Any]) -> dict[str, Any]:
        params = dict(params)
        params.setdefault("device", self.cfg.runtime.device)
        return params

    def model(self, mc: ModelConfig, extra: dict[str, Any] | None = None) -> Any:
        params = self._with_device({**mc.params, **(extra or {})})
        cls = registry.get("producer", mc.type)
        if getattr(cls, "needs_source", False):
            params.pop("device", None)
            params["source"] = self.source
        key = json.dumps([mc.type, {k: v for k, v in params.items() if k != "source"}], sort_keys=True, default=str)
        if key not in self.cache:  # same weights + settings -> one instance
            obj = cls(**params)
            self.cache[key] = obj
            self.owned.append(obj)
        return self.cache[key]

    def refiner(self, rc: RefinerConfig) -> Any:
        params = self._with_device(rc.params)
        key = json.dumps(["refiner", rc.type, params], sort_keys=True, default=str)
        if key not in self.cache:
            obj = registry.get("refiner", rc.type)(**params)
            self.cache[key] = obj
            self.owned.append(obj)
        return self.cache[key]

    def build(self) -> Pipeline:
        cfg = self.cfg
        self.source = registry.get("source", cfg.source.type)(**cfg.source.params)

        # producers + output categories
        raw = []
        for pc in cfg.producers:
            model = self.model(pc)
            cmap = build_class_map(model.names, pc.classes)
            raw.append((pc, model, cmap))
        if cfg.output.classes is not None:
            categories = list(cfg.output.classes)
            for pc, _, cmap in raw:
                missing = sorted(set(cmap.values()) - set(categories))
                if missing:
                    raise ValueError(f"producer {pc.name!r} emits {missing}, not in output.classes")
        else:
            categories = []
            for _, _, cmap in raw:
                for nid in sorted(cmap):
                    if cmap[nid] not in categories:
                        categories.append(cmap[nid])
        if not categories:
            raise ValueError("no output categories: every producer class was mapped to null")
        producers = [MappedProducer(pc.name, m, cmap, categories) for pc, m, cmap in raw]

        if self.refiner_override is not None:
            refiner = self.refiner_override
        else:
            refiner = self.refiner(cfg.refiner) if cfg.refiner is not None else None
        if cfg.output.task == "segment" and refiner is None:
            box_only = [p.name for p in producers if p.task != "segment"]
            if box_only:
                raise ValueError(
                    f"task 'segment' but producers {box_only} only output boxes; "
                    "add a 'refiner' (e.g. type: ultralytics_sam) or use task: detect"
                )

        image_filters, instance_filters = [], []
        for fc in cfg.filters:
            cls = registry.get("filter", fc.type)
            params = dict(fc.params)
            params["name"] = fc.name
            if fc.model is not None:
                params["model"] = self.model(fc.model)
            if fc.refine is not None:
                params["refiner"] = self.refiner(fc.refine)
            flt = cls(**params)
            flt.bind(categories)
            (image_filters if getattr(flt, "image_level", False) else instance_filters).append(flt)

        logger.info("Output categories: %s", categories)
        return Pipeline(cfg, self.source, producers, categories, refiner, image_filters, instance_filters, self.owned)


def build_pipeline(cfg: PipelineConfig, refiner: Any = None) -> Pipeline:
    """Instantiate every component. ``refiner`` injects an already-loaded refiner."""
    return _Builder(cfg, refiner).build()
