"""End-to-end pipeline tests with fake models (no GPU / ultralytics needed)."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from perceptra_train.pipeline import PipelineConfig, build_pipeline, finalize, run_pipeline
from perceptra_train.pipeline.manifest import Manifest, assign_split
from tests.conftest import OBJECTS, base_config


def run(cfg: dict) -> dict:
    return run_pipeline(PipelineConfig.model_validate(cfg))


def read_labels(out: Path, split="train") -> dict[str, list[str]]:
    return {p.stem: p.read_text().splitlines() for p in (out / split / "labels").glob("*.txt")}


def test_segment_yolo_coco_with_filters(image_dir, tmp_path):
    out = tmp_path / "out"
    stats = run(base_config(image_dir, out, visualize=True))

    assert stats["images"] == {
        "total": 5, "ok": 4, "dropped": 1, "errors": 0, "without_instances": 0,
        "per_split": {"train": 4}, "dropped_by": {"door": 1},
    }
    assert stats["instances"]["removed_by"] == {"crane": 1}
    assert stats["instances"]["kept"] == 3 * 4 - 1

    labels = read_labels(out)
    assert set(labels) == {"plain_0", "plain_1", "crane_0", "sub__plain_2"}  # door image dropped
    assert len(labels["crane_0"]) == 2 and len(labels["plain_0"]) == 3
    first = labels["plain_0"][0].split()
    assert first[0] == "0" and len(first) >= 7  # cls + >= 3 points
    vals = np.array(first[1:], float)
    assert vals.min() >= 0 and vals.max() <= 1

    coco = json.loads((out / "train" / "annotations.json").read_text())
    assert [c["name"] for c in coco["categories"]] == ["waste"]
    assert len(coco["images"]) == 4 and len(coco["annotations"]) == 11
    ann = coco["annotations"][0]
    assert ann["segmentation"] and ann["area"] > 0 and ann["category_id"] == 1
    assert {i["id"] for i in coco["images"]} == {a["image_id"] for a in coco["annotations"]}

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == {0: "waste"} and data["train"] == "train/images"
    assert (out / "train" / "images" / "sub__plain_2.png").is_symlink()
    assert len(list((out / "visualizations").glob("*.jpg"))) == 5
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["categories"] == ["waste"] and meta["task"] == "segment"


def test_detect_task_boxes(image_dir, tmp_path):
    out = tmp_path / "det"
    run(base_config(image_dir, out, task="detect", formats=["yolo"]))
    line = read_labels(out)["plain_0"][0].split()
    x1, y1, x2, y2 = OBJECTS["A"]
    np.testing.assert_allclose(
        [float(v) for v in line[1:]],
        [(x1 + x2) / 2 / 160, (y1 + y2) / 2 / 120, (x2 - x1) / 160, (y2 - y1) / 120], atol=1e-5,
    )


def test_carve_action(image_dir, tmp_path):
    cfg = base_config(image_dir, tmp_path / "carve")
    cfg["filters"][1].update(action="carve")
    stats = run(cfg)
    # crane box fully covers A -> nothing remains -> removed
    assert stats["instances"]["removed_by"] == {"crane": 1}


def test_resume_skips_done_images(image_dir, tmp_path):
    out = tmp_path / "out"
    run(base_config(image_dir, out))
    cfg = PipelineConfig.model_validate(base_config(image_dir, out))
    p = build_pipeline(cfg)
    try:
        from perceptra_train.pipeline.runner import Runner

        r = Runner(p)
        assert r._records() == []
        stats = r.run()
    finally:
        p.close()
    assert stats["images"]["total"] == 5
    assert p.producers[0].producer.calls == 0
    coco = json.loads((out / "train" / "annotations.json").read_text())
    assert len(coco["images"]) == 4  # no duplicates after a resumed run


def test_shards_then_finalize_equal_single_run(image_dir, tmp_path):
    single = tmp_path / "single"
    run(base_config(image_dir, single))
    sharded = tmp_path / "sharded"
    for i in range(2):
        cfg = base_config(image_dir, sharded)
        cfg["runtime"]["shard"] = f"{i}/2"
        run(cfg)
    assert sorted(p.name for p in sharded.glob("manifest*.jsonl")) == [
        "manifest.shard0of2.jsonl", "manifest.shard1of2.jsonl"]
    stats = finalize(sharded)
    assert stats == json.loads((single / "stats.json").read_text())
    a = json.loads((single / "train" / "annotations.json").read_text())
    b = json.loads((sharded / "train" / "annotations.json").read_text())
    assert a["images"] == b["images"] and a["annotations"] == b["annotations"]
    assert read_labels(single) == read_labels(sharded)


def test_config_change_in_same_dir_is_refused(image_dir, tmp_path):
    out = tmp_path / "out"
    run(base_config(image_dir, out))
    with pytest.raises(RuntimeError, match="different configuration"):
        run(base_config(image_dir, out, task="detect"))


def test_corrupt_image_is_isolated(image_dir, tmp_path):
    (image_dir / "broken.jpg").write_bytes(b"not an image")
    stats = run(base_config(image_dir, tmp_path / "out"))
    assert stats["images"]["errors"] == 1 and stats["images"]["ok"] == 4
    recs = Manifest.load_all(tmp_path / "out")
    assert recs["broken.jpg"]["status"] == "error"


def test_segment_with_box_only_producer_requires_refiner(image_dir, tmp_path):
    cfg = base_config(image_dir, tmp_path / "out")
    cfg["producers"] = [{"name": "det", "type": "fake_det"}]
    with pytest.raises(ValueError, match="only output boxes"):
        build_pipeline(PipelineConfig.model_validate(cfg))


def test_class_mapping_and_unknown_class(image_dir, tmp_path):
    cfg = base_config(image_dir, tmp_path / "out")
    cfg["producers"][0]["classes"] = {"waste": "trash", "junk": None}
    p = build_pipeline(PipelineConfig.model_validate(cfg))
    assert p.categories == ["trash"]
    p.close()
    cfg["producers"][0]["classes"] = ["nope"]
    with pytest.raises(ValueError, match="not in model classes"):
        build_pipeline(PipelineConfig.model_validate(cfg))


def test_split_is_deterministic_and_balanced():
    keys = [f"img_{i}.jpg" for i in range(2000)]
    splits = {"train": 0.8, "val": 0.2}
    a = [assign_split(k, splits, 0) for k in keys]
    assert a == [assign_split(k, splits, 0) for k in keys]
    assert 0.75 < a.count("train") / len(a) < 0.85


def test_yaml_paths_and_overrides(image_dir, tmp_path):
    cfg = base_config(image_dir, tmp_path / "out")
    cfg["source"]["path"] = "images"  # relative to the YAML file
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(cfg))
    c = PipelineConfig.from_yaml(path, {"output.task": "detect", "runtime.limit": 2})
    assert c.source.params["path"] == str(image_dir)
    assert c.output.task == "detect" and c.runtime.limit == 2
    assert c.filters[0].name == "door"
    moved = PipelineConfig.from_yaml(path, {"output.task": "detect", "output.dir": "/elsewhere",
                                            "runtime.batch_size": 16, "output.visualize": 3})
    assert moved.fingerprint() == c.fingerprint()  # location / runtime knobs don't change labels
    assert PipelineConfig.from_yaml(path).fingerprint() != c.fingerprint()


@pytest.mark.parametrize("layout", ["split_first", "images_first"])
def test_layouts_train_ready(image_dir, tmp_path, layout):
    out = tmp_path / layout
    cfg = base_config(image_dir, out, layout=layout, formats=["yolo", "coco", "masks"],
                      split={"train": 0.5, "val": 0.5}, seed=1)
    run(cfg)
    data = yaml.safe_load((out / "data.yaml").read_text())
    for split in ("train", "val"):
        rel = f"{split}/images" if layout == "split_first" else f"images/{split}"
        assert data[split] == rel
        imgs = sorted((out / rel).iterdir())
        assert imgs
        for img in imgs:  # Ultralytics' rule: label path = image path with /images/ -> /labels/
            lbl = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
            assert lbl.exists(), lbl
        coco = out / (f"{split}/annotations.json" if layout == "split_first" else f"annotations/{split}.json")
        names = {i["file_name"] for i in json.loads(coco.read_text())["images"]}
        assert names == {i.name for i in imgs}  # file_name resolves inside the images dir
        masks = out / (f"{split}/masks" if layout == "split_first" else f"masks/{split}")
        assert len(list(masks.glob("*.png"))) == len(imgs)
