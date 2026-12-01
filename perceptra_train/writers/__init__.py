"""Output writers."""

from perceptra_train.writers.base import Writer
from perceptra_train.writers.coco import COCOWriter
from perceptra_train.writers.masks import MaskWriter
from perceptra_train.writers.yolo import YOLOWriter

__all__ = ["COCOWriter", "MaskWriter", "Writer", "YOLOWriter"]
