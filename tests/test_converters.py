"""Sources (COCO / YOLO ground truth) and legacy converter helpers."""

import json

import cv2
import numpy as np
import pytest

from perceptra_train.converters.coco import COCOConverter
from perceptra_train.converters.yolo import YOLOConverter
from perceptra_train.core.types import Frame
from perceptra_train.models.annotations import AnnotationProducer
from perceptra_train.sources.coco import COCOSource
from perceptra_train.sources.yolo import YOLOSource


@pytest.fixture
def coco_dataset(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "a.jpg"), np.zeros((480, 640, 3), np.uint8))
    cv2.imwrite(str(images / "b.jpg"), np.zeros((480, 640, 3), np.uint8))
    data = {
        "images": [{"id": 1, "file_name": "a.jpg", "height": 480, "width": 640},
                   {"id": 2, "file_name": "b.jpg", "height": 480, "width": 640}],
        "categories": [{"id": 3, "name": "cat"}, {"id": 7, "name": "dog"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [100, 100, 200, 200],
                         "area": 40000, "iscrowd": 0}],
    }
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps(data))
    return images, ann


def test_coco_source_and_annotation_producer(coco_dataset):
    images, ann = coco_dataset
    src = COCOSource(ann, images)
    recs = list(src)
    assert [r.key for r in recs] == ["a.jpg", "b.jpg"]
    assert src.category_names == ["cat", "dog"]
    prod = AnnotationProducer(src)
    out = prod.predict([Frame(r, cv2.imread(str(r.path))) for r in recs])
    np.testing.assert_array_equal(out[0].boxes, [[100, 100, 300, 300]])
    assert out[0].class_ids.tolist() == [1] and len(out[1]) == 0


def test_yolo_source_denormalised_by_producer(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    cv2.imwrite(str(images / "x.png"), np.zeros((100, 200, 3), np.uint8))
    (labels / "x.txt").write_text("2 0.5 0.5 0.5 0.2\n")
    src = YOLOSource(images, labels)
    assert src.category_names == ["class_0", "class_1", "class_2"]
    rec = next(iter(src))
    inst = AnnotationProducer(src).predict([Frame(rec, cv2.imread(str(rec.path)))])[0]
    np.testing.assert_allclose(inst.boxes, [[50, 40, 150, 60]])
    assert inst.class_ids.tolist() == [2]


def test_legacy_coco_converter(coco_dataset):
    images, ann = coco_dataset
    grouped = COCOConverter().load_annotations(ann, images)
    assert len(grouped) == 1
    img_info, boxes = grouped[0]
    assert img_info["file_name"] == "a.jpg"
    assert boxes[0]["box"] == (100, 100, 300, 300) and boxes[0]["class_name"] == "dog"


def test_legacy_yolo_converter_save(tmp_path):
    results = [{"category_id": 0, "polygons": [[(100, 100), (200, 100), (200, 200), (100, 200)]]}]
    out = tmp_path / "t.txt"
    YOLOConverter().save_results(out, results, (480, 640, 3))
    parts = out.read_text().split()
    assert parts[0] == "0" and len(parts) == 9
