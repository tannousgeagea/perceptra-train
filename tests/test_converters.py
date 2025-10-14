"""Tests for format converters."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from perceptra_train.converters.coco import COCOConverter
from perceptra_train.converters.yolo import YOLOConverter


def test_coco_converter_load():
    """Test COCO converter loading."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create test annotation
        coco_data = {
            "images": [
                {"id": 1, "file_name": "test.jpg", "height": 480, "width": 640}
            ],
            "categories": [
                {"id": 1, "name": "cat"}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [100, 100, 200, 200],
                    "area": 40000,
                    "iscrowd": 0
                }
            ]
        }
        
        ann_path = tmpdir / "annotations.json"
        with open(ann_path, "w") as f:
            json.dump(coco_data, f)
        
        # Create test image
        images_dir = tmpdir / "images"
        images_dir.mkdir()
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        Image.fromarray(img).save(images_dir / "test.jpg")
        
        # Test loading
        converter = COCOConverter()
        grouped = converter.load_annotations(ann_path, images_dir)
        
        assert len(grouped) == 1
        for img_info, boxes in grouped.items():
            assert img_info["file_name"] == "test.jpg"
            assert len(boxes) == 1
            assert boxes[0]["box"] == (100, 100, 300, 300)  # Converted to x1,y1,x2,y2


def test_yolo_converter_save():
    """Test YOLO converter saving."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create test results
        results = [
            {
                "category_id": 0,
                "polygons": [[(100, 100), (200, 100), (200, 200), (100, 200)]],
                "mask": np.zeros((480, 640), dtype=np.uint8),
                "score": 0.9,
                "area": 10000,
                "bbox": (100, 100, 200, 200),
                "class_name": "object"
            }
        ]
        
        output_path = tmpdir / "test.txt"
        image_shape = (480, 640, 3)
        
        converter = YOLOConverter()
        converter.save_results(output_path, results, image_shape)
        
        # Check file exists and has content
        assert output_path.exists()
        
        with open(output_path) as f:
            content = f.read()
            assert content.startswith("0 ")  # Class ID
            parts = content.split()
            assert len(parts) >= 5  # Class + at least 2 points


# ============================================================================
# File: tests/conftest.py
# ============================================================================

"""Pytest configuration and fixtures."""

import pytest


def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU"
    )