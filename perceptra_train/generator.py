"""Backward-compatible box -> mask API, now a thin wrapper over the pipeline.

Equivalent pipeline: ``coco|yolo source -> annotations producer -> perceptra-seg SAM
refiner -> score + area filters -> writer``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from perceptra_train.pipeline.builder import build_pipeline
from perceptra_train.pipeline.config import PipelineConfig
from perceptra_train.pipeline.runner import Runner

logger = logging.getLogger(__name__)


class DataGenerator:
    """Generate segmentation annotations from detection bounding boxes.

    Args:
        segmentor_config: kwargs for ``perceptra_seg.Segmentor``.
        min_score_threshold: minimum SAM mask score to keep a mask.
        min_area: minimum mask area in pixels.

    Example:
        >>> with DataGenerator({"model": "sam_v1", "device": "cuda"}) as gen:
        ...     stats = gen.process_dataset("images/", "annotations.json", "out/")

    For multi-model generation (producers + filter models) use
    :func:`perceptra_train.run_pipeline` with a YAML config instead.
    """

    def __init__(
        self,
        segmentor_config: dict[str, Any] | None = None,
        min_score_threshold: float = 0.5,
        min_area: int = 100,
    ) -> None:
        from perceptra_train.models.sam import PerceptraSegRefiner

        config = segmentor_config or {"model": "sam_v1", "backend": "torch", "device": "cuda", "precision": "fp16"}
        logger.info("Initializing PerceptraTrain DataGenerator...")
        self.segmentor = PerceptraSegRefiner(score_mode="replace", **config)
        self.min_score_threshold = min_score_threshold
        self.min_area = min_area

    def build_config(
        self,
        images_dir: str | Path,
        annotations_path: str | Path,
        output_dir: str | Path,
        input_format: Literal["yolo", "coco"] = "coco",
        output_format: Literal["yolo", "coco", "masks"] = "coco",
        save_visualizations: bool = True,
    ) -> PipelineConfig:
        if input_format == "coco":
            source = {"type": "coco", "annotations": str(annotations_path), "images": str(images_dir)}
        elif input_format == "yolo":
            source = {"type": "yolo", "images": str(images_dir), "labels": str(annotations_path)}
        else:
            raise ValueError(f"unsupported input_format {input_format!r}")
        return PipelineConfig.model_validate(
            {
                "source": source,
                "producers": [{"name": "annotations", "type": "annotations"}],
                "refiner": {"type": "perceptra_seg"},  # replaced by the pre-loaded segmentor
                "filters": [
                    {"type": "score", "min": self.min_score_threshold},
                    {"type": "area", "min": self.min_area},
                ],
                "output": {
                    "dir": str(output_dir),
                    "task": "segment",
                    "formats": [output_format],
                    "visualize": bool(save_visualizations),
                },
            }
        )

    def process_dataset(
        self,
        images_dir: str | Path,
        annotations_path: str | Path,
        output_dir: str | Path,
        input_format: Literal["yolo", "coco"] = "coco",
        output_format: Literal["yolo", "coco", "masks"] = "coco",
        save_visualizations: bool = True,
    ) -> dict[str, Any]:
        """Convert a detection dataset to segmentation. Returns processing statistics."""
        cfg = self.build_config(
            images_dir, annotations_path, output_dir, input_format, output_format, save_visualizations
        )
        pipeline = build_pipeline(cfg, refiner=self.segmentor)
        try:
            stats = Runner(pipeline).run()
        finally:
            pipeline.close()
        removed = stats["instances"]["removed_by"]
        return {
            "total_images": stats["images"]["total"],
            "total_boxes": sum(stats["instances"]["raw_per_producer"].values()),
            "successful_masks": stats["instances"]["kept"],
            "failed_masks": removed.get("no_mask", 0) + removed.get("degenerate", 0),
            "low_score_rejected": removed.get("score", 0),
            "small_area_rejected": removed.get("area", 0),
            "details": stats,
        }

    def close(self) -> None:
        if self.segmentor is not None:
            self.segmentor.close()
            self.segmentor = None

    def __enter__(self) -> DataGenerator:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
