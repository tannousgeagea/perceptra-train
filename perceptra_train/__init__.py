"""
PerceptraTrain - training data from combinations of models
==========================================================

Producers (segmentation / detection models, existing labels) propose instances,
filter models (e.g. a crane-grab detector) remove unwanted objects, rule filters
clean up, and writers emit YOLO / COCO / mask datasets.

Quick start:
    >>> from perceptra_train import run_pipeline
    >>> stats = run_pipeline("pipeline.yaml")

Legacy box -> mask API:
    >>> from perceptra_train import DataGenerator
"""

from perceptra_train.__version__ import (
    __author__,
    __description__,
    __email__,
    __license__,
    __url__,
    __version__,
)
from perceptra_train.core import Frame, ImageRecord, ImageResult, Instances, register
from perceptra_train.generator import DataGenerator  # perceptra-seg is imported on instantiation
from perceptra_train.pipeline import PipelineConfig, build_pipeline, finalize, run_pipeline

__all__ = [
    "DataGenerator",
    "Frame",
    "ImageRecord",
    "ImageResult",
    "Instances",
    "PipelineConfig",
    "build_pipeline",
    "finalize",
    "register",
    "run_pipeline",
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    "__url__",
    "__description__",
]
