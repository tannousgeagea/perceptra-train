"""
PerceptraTrain - From Boxes to Masks, Automatically
================================================

Convert object detection annotations to segmentation format for training.

Quick Start:
    >>> from perceptra_train import DataGenerator
    >>> 
    >>> generator = DataGenerator()
    >>> generator.process_dataset(
    ...     images_dir="data/images",
    ...     annotations_path="data/annotations.json",
    ...     output_dir="data/segmentation",
    ...     input_format="coco",
    ...     output_format="coco"
    ... )
    >>> generator.close()

Supports:
    - Input: YOLO, COCO detection formats
    - Output: YOLO segmentation, COCO segmentation, binary masks
    - Powered by SAM (Segment Anything Model)
"""

from perceptra_train.__version__ import (
    __author__,
    __description__,
    __email__,
    __license__,
    __url__,
    __version__,
)
from perceptra_train.generator import DataGenerator

__all__ = [
    "DataGenerator",
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    "__url__",
    "__description__",
]