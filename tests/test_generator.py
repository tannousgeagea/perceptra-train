"""Legacy DataGenerator API (needs perceptra-seg + SAM weights: slow, skipped otherwise)."""

import json

import numpy as np
import pytest
from PIL import Image

from perceptra_train import DataGenerator

pytest.importorskip("perceptra_seg")


@pytest.fixture
def temp_dataset(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for i in range(3):
        Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)).save(images_dir / f"test_{i}.jpg")
    annotations = {
        "images": [{"id": i, "file_name": f"test_{i}.jpg", "height": 480, "width": 640} for i in range(3)],
        "categories": [{"id": 1, "name": "object"}],
        "annotations": [
            {"id": i, "image_id": i, "category_id": 1, "bbox": [100, 100, 200, 200], "area": 40000, "iscrowd": 0}
            for i in range(3)
        ],
    }
    ann_path = tmp_path / "annotations.json"
    ann_path.write_text(json.dumps(annotations))
    return {"images_dir": images_dir, "annotations_path": ann_path, "output_dir": tmp_path / "output"}


@pytest.mark.slow
def test_process_dataset_coco(temp_dataset):
    with DataGenerator(segmentor_config={"model": "sam_v1", "device": "cpu"}, min_score_threshold=0.3,
                       min_area=50) as generator:
        assert generator.segmentor is not None
        stats = generator.process_dataset(
            images_dir=temp_dataset["images_dir"],
            annotations_path=temp_dataset["annotations_path"],
            output_dir=temp_dataset["output_dir"],
            input_format="coco",
            output_format="coco",
            save_visualizations=False,
        )
    assert stats["total_images"] == 3
    assert stats["total_boxes"] == 3
    assert (temp_dataset["output_dir"] / "train" / "annotations.json").exists()
