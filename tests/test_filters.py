from pathlib import Path

import numpy as np
import pytest

from perceptra_train.core.types import Frame, ImageRecord, Instances
from perceptra_train.filters import (
    AreaFilter,
    BorderFilter,
    ClassFilter,
    ModelFilter,
    ROIFilter,
    ScoreFilter,
    carve_instances,
    nms,
    overlap_scores,
)
from tests.conftest import CRANE_BOX, FakeDetector, square_instances

SIZE = (100, 100)


def frame(name="img.jpg"):
    return Frame(ImageRecord(name, Path(name)), np.zeros((*SIZE, 3), np.uint8))


def test_overlap_ioa_is_asymmetric_and_mask_aware():
    inst = square_instances(SIZE, [[0, 0, 10, 10], [0, 0, 40, 40]])
    region = square_instances(SIZE, [[0, 0, 10, 10]], masks=False)
    s = overlap_scores(inst, region, "ioa")
    np.testing.assert_allclose(s, [1.0, 100 / 1600])
    s_iou = overlap_scores(inst, region, "iou")
    np.testing.assert_allclose(s_iou, [1.0, 100 / 1600])


def test_overlap_uses_region_mask_not_box():
    # region box covers the instance, but the region *mask* is only a thin bar
    inst = square_instances(SIZE, [[0, 0, 10, 10]])
    bar = np.zeros((20, 20), bool)
    bar[:, :2] = True
    region = Instances([[0, 0, 20, 20]], [1.0], [0], SIZE, masks=[bar], origins=[[0, 0]])
    assert overlap_scores(inst, region, "ioa")[0] == pytest.approx(0.2)
    assert overlap_scores(inst, region, "ioa", use_masks=False)[0] == pytest.approx(1.0)


def test_union_of_regions_counts_once():
    inst = square_instances(SIZE, [[0, 0, 10, 10]])
    regions = square_instances(SIZE, [[0, 0, 6, 10], [4, 0, 10, 10]], masks=False)
    assert overlap_scores(inst, regions, "ioa")[0] == pytest.approx(1.0)


def test_carve_subtracts_and_drops_small_remainders():
    inst = square_instances(SIZE, [[0, 0, 20, 20], [30, 30, 40, 40]])
    region = square_instances(SIZE, [[0, 0, 10, 20], [30, 30, 39, 40]], masks=False)
    carved, keep = carve_instances(inst, region, min_remaining_area=0, min_remaining_frac=0.25)
    assert keep.tolist() == [True, False]  # second keeps only 10 % -> dropped
    assert np.count_nonzero(carved.masks[0]) == 200
    np.testing.assert_array_equal(carved.boxes[0], [10, 0, 20, 20])


def test_model_filter_actions():
    inst = square_instances(SIZE, [[10, 10, 40, 40], [60, 60, 90, 90]])
    det = FakeDetector()
    fr = frame("crane.jpg")
    out = ModelFilter(det, name="crane", classes=["crane"]).apply([fr], [inst])[0]
    assert len(out.kept) == 1 and len(out.removed) == 1 and len(out.overlay) == 1
    np.testing.assert_array_equal(out.removed.boxes[0], [10, 10, 40, 40])

    out = ModelFilter(det, name="crane", classes=["crane"], action="drop_image").apply([fr], [inst])[0]
    assert out.drop_image
    out = ModelFilter(det, name="door", classes=["door"], action="drop_image").apply([fr], [inst])[0]
    assert not out.drop_image


def test_model_filter_max_region_frac_and_unknown_class():
    inst = square_instances(SIZE, [[10, 10, 40, 40]])
    flt = ModelFilter(FakeDetector(), classes=["crane"], max_region_frac=0.05)
    out = flt.apply([frame("crane.jpg")], [inst])[0]
    assert len(out.kept) == 1  # crane box covers 16 % of the image -> ignored
    with pytest.raises(ValueError, match="not in filter model classes"):
        ModelFilter(FakeDetector(), classes=["truck"])


def test_model_filter_skips_model_on_empty_images():
    calls = []

    class Spy(FakeDetector):
        def predict(self, frames):
            calls.append(len(frames))
            return super().predict(frames)

    flt = ModelFilter(Spy(), classes=["crane"])
    flt.apply([frame("a.jpg"), frame("b.jpg")], [Instances.empty(SIZE), square_instances(SIZE, [CRANE_BOX])])
    assert calls == [1]


def test_rule_filters():
    fr = frame()
    inst = square_instances(SIZE, [[0, 0, 10, 10], [40, 40, 60, 60], [80, 80, 100, 100]],
                            ids=[0, 1, 0], scores=[0.2, 0.8, 0.9])
    assert ScoreFilter(min=0.5).keep(inst, fr).tolist() == [False, True, True]
    assert AreaFilter(min=150).keep(inst, fr).tolist() == [False, True, True]
    assert AreaFilter(max=0.02, relative=True).keep(inst, fr).tolist() == [True, False, False]
    assert BorderFilter(margin=1).keep(inst, fr).tolist() == [False, True, False]
    cf = ClassFilter(drop=["b"])
    cf.bind(["a", "b"])
    assert cf.keep(inst, fr).tolist() == [True, False, True]
    roi = ROIFilter([[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]])
    assert roi.keep(inst, fr).tolist() == [False, True, False]
    assert ROIFilter([[0.3, 0.3], [0.7, 0.3], [0.7, 0.7]], invert=True, min_ioa=0.01).keep(inst, fr)[0]


def test_nms_mask_aware_and_class_aware():
    inst = square_instances(SIZE, [[0, 0, 10, 10], [0, 0, 10, 11], [0, 0, 10, 10]],
                            ids=[0, 0, 1], scores=[0.9, 0.8, 0.7])
    assert sorted(nms(inst, 0.6).tolist()) == [0, 2]
    assert nms(inst, 0.6, class_agnostic=True).tolist() == [0]
