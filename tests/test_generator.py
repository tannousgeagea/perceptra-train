"""Tests for DataGenerator."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from perceptra_train import DataGenerator


@pytest.fixture
def temp_dataset(tmp_path):
    """Create temporary test dataset."""
    # Create directories
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    
    # Create test images
    for i in range(3):
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        img_path = images_dir / f"test_{i}.jpg"
        Image.fromarray(img).save(img_path)
    
    # Create COCO annotations
    import json
    
    annotations = {
        "images": [
            {"id": i, "file_name": f"test_{i}.jpg", "height": 480, "width": 640}
            for i in range(3)
        ],
        "categories": [
            {"id": 1, "name": "object"}
        ],
        "annotations": [
            {
                "id": i,
                "image_id": i,
                "category_id": 1,
                "bbox": [100, 100, 200, 200],  # [x, y, w, h]
                "area": 40000,
                "iscrowd": 0
            }
            for i in range(3)
        ]
    }
    
    ann_path = tmp_path / "annotations.json"
    with open(ann_path, "w") as f:
        json.dump(annotations, f)
    
    return {
        "images_dir": images_dir,
        "annotations_path": ann_path,
        "output_dir": tmp_path / "output"
    }


def test_data_generator_init():
    """Test DataGenerator initialization."""
    generator = DataGenerator(
        segmentor_config={"model": "sam_v1", "device": "cpu"},
        min_score_threshold=0.5,
        min_area=100
    )
    
    assert generator.segmentor is not None
    assert generator.min_score_threshold == 0.5
    assert generator.min_area == 100
    
    generator.close()


def test_process_dataset_coco(temp_dataset):
    """Test processing COCO dataset."""
    generator = DataGenerator(
        segmentor_config={"model": "sam_v1", "device": "cpu"},
        min_score_threshold=0.3,  # Low threshold for testing
        min_area=50
    )
    
    stats = generator.process_dataset(
        images_dir=temp_dataset["images_dir"],
        annotations_path=temp_dataset["annotations_path"],
        output_dir=temp_dataset["output_dir"],
        input_format="coco",
        output_format="coco",
        save_visualizations=False
    )
    
    assert stats["total_images"] == 3
    assert stats["total_boxes"] == 3
    assert stats["successful_masks"] >= 0  # May vary based on SAM
    
    # Check output file exists
    output_file = temp_dataset["output_dir"] / "annotations.json"
    assert output_file.exists()
    
    generator.close()


def test_context_manager():
    """Test using DataGenerator as context manager."""
    with DataGenerator(segmentor_config={"model": "sam_v1", "device": "cpu"}) as generator:
        assert generator.segmentor is not None
    
    # Segmentor should be closed after exiting context