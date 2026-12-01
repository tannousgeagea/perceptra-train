"""Core types, geometry and plugin registry."""

from perceptra_train.core.registry import register
from perceptra_train.core.types import Frame, ImageRecord, ImageResult, Instances

__all__ = ["Frame", "ImageRecord", "ImageResult", "Instances", "register"]
