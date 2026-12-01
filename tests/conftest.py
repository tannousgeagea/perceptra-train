"""Shared fixtures: fake models (registered as plugins) and a synthetic dataset.

Synthetic scene (H=120, W=160):
  * "waste" square objects at fixed positions -> fake segmenter returns them as masks
  * images whose name contains "crane" get a crane box over object A
  * images whose name contains "door" trigger the image-level door detector
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from perceptra_train.core.registry import register
from perceptra_train.core.types import Instances

H, W = 120, 160
OBJECTS = {  # name -> xyxy
    "A": (10, 10, 40, 40),
    "B": (60, 20, 100, 60),
    "C": (110, 70, 150, 110),
}
CRANE_BOX = (5, 5, 45, 45)  # fully covers A, nothing else
DOOR_BOX = (0, 0, 160, 30)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line("markers", "gpu: marks tests that require GPU")


def square_instances(size, boxes, ids=None, scores=None, masks=True) -> Instances:
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    n = len(boxes)
    ids = np.zeros(n, np.int64) if ids is None else np.asarray(ids)
    scores = np.full(n, 0.9, np.float32) if scores is None else np.asarray(scores, np.float32)
    if not masks:
        return Instances(boxes, scores, ids, size)
    crops = [np.ones((int(b[3] - b[1]), int(b[2] - b[0])), bool) for b in boxes]
    origins = boxes[:, :2].astype(np.int32)
    return Instances(boxes, scores, ids, size, masks=crops, origins=origins)


@register("producer", "fake_seg")
class FakeSegmenter:
    task = "segment"
    names = {0: "waste", 1: "junk"}

    def __init__(self, device=None, with_masks: bool = True):
        self.with_masks = with_masks
        self.calls = 0

    def predict(self, frames):
        self.calls += len(frames)
        if self.with_masks is False:
            self.task = "detect"
        return [square_instances(f.size, list(OBJECTS.values()), masks=self.with_masks) for f in frames]

    def close(self):
        pass


@register("producer", "fake_det")
class FakeDetector:
    """Fires 'crane' on *crane* images and 'door' on *door* images."""

    task = "detect"
    names = {0: "crane", 1: "door"}

    def __init__(self, device=None):
        pass

    def predict(self, frames):
        out = []
        for f in frames:
            boxes, ids = [], []
            if "crane" in f.record.key:
                boxes.append(CRANE_BOX)
                ids.append(0)
            if "door" in f.record.key:
                boxes.append(DOOR_BOX)
                ids.append(1)
            out.append(square_instances(f.size, boxes or np.zeros((0, 4)), ids=ids, masks=False))
        return out

    def close(self):
        pass


@pytest.fixture
def image_dir(tmp_path: Path) -> Path:
    d = tmp_path / "images"
    d.mkdir()
    rng = np.random.default_rng(0)
    names = ["plain_0.jpg", "plain_1.jpg", "crane_0.jpg", "door_0.jpg", "sub/plain_2.png"]
    for n in names:
        p = d / n
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    return d


def base_config(image_dir: Path, out: Path, **output) -> dict:
    return {
        "source": {"type": "folder", "path": str(image_dir)},
        "producers": [{"name": "seg", "type": "fake_seg", "classes": ["waste"]}],
        "filters": [
            {"name": "door", "type": "model", "model": {"type": "fake_det"}, "classes": ["door"],
             "action": "drop_image"},
            {"name": "crane", "type": "model", "model": {"type": "fake_det"}, "classes": ["crane"],
             "action": "drop_instance", "threshold": 0.5},
        ],
        "output": {"dir": str(out), "task": "segment", "formats": ["yolo", "coco"],
                   "split": {"train": 1.0}, **output},
        "runtime": {"batch_size": 2, "workers": 2, "write_workers": 2},
    }
