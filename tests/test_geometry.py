import numpy as np
import pytest

from perceptra_train.core import geometry as G
from perceptra_train.core.types import Instances


def test_box_iou_ioa():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    np.testing.assert_allclose(G.box_iou(a, b), [[50 / 150, 0]])
    np.testing.assert_allclose(G.box_ioa(a, b), [[0.5, 0]])
    np.testing.assert_allclose(G.box_ioa(b[:1], a), [[0.5]])


def test_crop_intersections():
    a = (np.ones((10, 10), bool), 0, 0)
    b = (np.ones((10, 10), bool), 5, 5)
    assert G.crop_crop_intersection(a, b) == 25
    assert G.crop_box_intersection(*a, (5, 5, 20, 20)) == 25
    assert G.crop_box_intersection(*a, (50, 50, 60, 60)) == 0


def test_region_in_window_union():
    win = (0, 0, 10, 10)
    boxes = np.array([[0, 0, 5, 10], [5, 0, 10, 5]], np.float32)
    u = G.region_in_window(win, boxes, [None, None])
    assert u.sum() == 50 + 25


def test_tighten_and_paste_roundtrip():
    full = np.zeros((20, 30), bool)
    full[5:9, 10:20] = True
    crop, x0, y0 = G.from_full(full)
    assert (x0, y0) == (10, 5) and crop.shape == (4, 10)
    np.testing.assert_array_equal(G.paste(crop, x0, y0, full.shape), full)
    assert G.from_full(np.zeros((3, 3))) is None


def test_polygons_roundtrip():
    full = np.zeros((50, 60), bool)
    full[10:30, 15:45] = True
    crop, x0, y0 = G.from_full(full)
    polys = G.mask_to_polygons(crop, x0, y0, epsilon=0)
    assert len(polys) == 1
    xs, ys = polys[0][:, 0], polys[0][:, 1]
    assert (xs.min(), ys.min(), xs.max(), ys.max()) == (15, 10, 44, 29)
    back = G.polygons_to_crop(polys, full.shape)
    assert abs(int(back[0].sum()) - int(full.sum())) == 0


def test_polygons_drop_tiny_fragments():
    crop = np.zeros((20, 20), bool)
    crop[2:12, 2:12] = True
    crop[18, 18] = True  # 1 px speck
    polys = G.mask_to_polygons(crop, 0, 0, min_area=4)
    assert len(polys) == 1


def test_rle_uncompressed_matches_pycocotools():
    mask_utils = pytest.importorskip("pycocotools.mask")
    rng = np.random.default_rng(0)
    full = rng.random((17, 23)) > 0.6
    ours = G.rle_encode_uncompressed(full)
    decoded = mask_utils.decode(mask_utils.frPyObjects(ours, *ours["size"]))
    np.testing.assert_array_equal(decoded.astype(bool), full)
    full[0, 0] = True
    ours = G.rle_encode_uncompressed(full)
    assert ours["counts"][0] == 0


def test_dilate_crop_grows_and_clips():
    crop = np.ones((2, 2), bool)
    c, x0, y0 = G.dilate_crop(crop, 0, 0, 3, (10, 10))
    assert (x0, y0) == (0, 0) and c.shape == (5, 5)


def test_instances_select_cat_and_boxes_from_masks():
    size = (50, 50)
    a = Instances([[0, 0, 10, 10]], [0.5], [0], size, masks=[np.ones((10, 10), bool)], origins=[[0, 0]])
    b = Instances([[20, 20, 30, 30]], [0.9], [1], size)
    c = Instances.cat([a, b])
    assert len(c) == 2 and c.masks[1] is None and not c.has_masks
    assert len(c[np.array([False, True])]) == 1
    m = np.zeros((10, 10), bool)
    m[2:5, 3:6] = True
    a.masks[0] = m
    a.boxes_from_masks()
    np.testing.assert_array_equal(a.boxes[0], [3, 2, 6, 5])
    np.testing.assert_allclose(c.areas(), [100, 100])
