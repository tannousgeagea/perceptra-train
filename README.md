# 🎯 PerceptraTrain

**Training data from combinations of models**

PerceptraTrain builds detection and segmentation datasets in YOLO, COCO or PNG-mask format from a stack of models.

- **Producers** propose instances: a segmentation or detection model, or existing labels.
- **Filter models** remove what must not be in the data, for example a crane grab or a truck door that the segmenter also "finds".
- **Rule filters** clean up the rest.
- **Writers** emit the dataset.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

```
images ─► decode (threads) ─► image-level filters (drop_image) ─► producers ─► merge (NMS)
       ─► refiner (SAM: box → mask) ─► filters (model / rules, in order) ─► task adapt ─► writers
```

## ✨ Features

- **Model combinations.** Stack any number of producers and filter models. Each filter chooses an action:
  - `drop_instance`: remove instances whose overlap (`ioa`/`iou`) with the filter's regions exceeds a threshold.
  - `carve`: subtract the filter regions from the masks.
  - `drop_image`: discard the whole frame.
- **Precise filtering.** Filter boxes can be turned into masks with SAM (`refine:`). A crane box contains real waste between the grab tines; the grab's own mask does not.
- **Tasks and formats.** `task: detect | segment`. Formats are `yolo`, `coco` (polygon or RLE) and `masks` (instance and semantic PNG). Detection boxes are re-derived from carved masks.
- **Efficient.** Images are decoded once by a thread pool, and inference is batched. Masks are stored as tight per-instance crops, never `N×H×W`. Polygons are extracted and files written on a separate thread pool. COCO is streamed to JSONL parts and merged at the end, so memory stays flat.
- **Robust.**
  - A corrupt image or model failure is isolated to that image and recorded.
  - Writes are atomic, and an interrupted run resumes where it stopped.
  - `--shard i/N` enables multi-GPU and multi-node runs.
  - Splits are deterministic and hash-based.
  - A config fingerprint prevents mixing datasets in one directory.
- **Auditable.** Visualisations show kept instances in class colours, removed ones in red with the reason, and filter detections in yellow. `stats.json` reports removals per filter. `run_meta.json` stores the config, the model sha256s and package versions.
- **Pluggable.** Register your own source, producer, refiner, filter or writer with `@register(kind, name)` and reference it from YAML.

## 📦 Installation

```bash
pip install "perceptra-train[ultralytics]"   # YOLO producers/filters + SAM refiner via Ultralytics (AGPL-3.0)
pip install "perceptra-train[sam]"           # perceptra-seg SAM backend (legacy box → mask path)
pip install "perceptra-train[coco]"          # pycocotools for compressed RLE
pip install "perceptra-train[all]"
```

> **Breaking change (0.3):** the default output is now split-first (`train/images`, `train/labels`, `train/annotations.json`). To keep the 0.2 layout (`images/train`, `labels/train`, `annotations/train.json`), set `output.layout: images_first`.
>
> **Breaking change (0.2):** `perceptra-seg` is no longer a core dependency. Install the `[sam]` extra for `DataGenerator`.

## ⚡ Quick start

```yaml
# pipeline.yaml
source: {type: folder, path: data/bunker_images}

producers:
  - {name: waste, type: ultralytics, weights: models/base.segment.pt, conf: 0.25, imgsz: 1024}

filters:
  - name: crane
    type: model
    model: {type: ultralytics, weights: models/CraneDetectionBunker_V11.pt, conf: 0.3}
    classes: [crane]
    refine: {type: ultralytics_sam, weights: mobile_sam.pt}   # grab box -> grab mask
    max_region_frac: 0.5          # ignore implausible giant detections
    action: drop_instance         # drop_instance | carve | drop_image
    metric: ioa                   # share of the instance inside the crane region
    threshold: 0.5
    dilate_px: 10
  - {type: area, min: 400}

output:
  dir: runs/waste_seg
  task: segment                   # detect | segment
  formats: [yolo, {type: coco, mask_format: polygon}]
  split: {train: 0.8, val: 0.2}
  visualize: 50

runtime: {device: auto, batch_size: 8, workers: 4}
```

```bash
perceptra-train inspect models/*.pt                     # task + class names of each model
perceptra-train validate pipeline.yaml --load-models    # checks classes, task feasibility
perceptra-train run pipeline.yaml                       # resumable
perceptra-train run pipeline.yaml --set output.task=detect --output runs/waste_det
```

Python:

```python
from perceptra_train import run_pipeline
stats = run_pipeline("pipeline.yaml", **{"runtime.limit": 100})
```

A complete example is in [`examples/pipelines/bunker_waste_seg.yaml`](examples/pipelines/bunker_waste_seg.yaml).

## 🧩 Building blocks

| Kind | `type` | Notes |
|---|---|---|
| source | `folder` | recursive; `list_file` restricts it to a subset |
| source | `coco`, `yolo` | existing detection labels, used by the `annotations` producer |
| producer | `ultralytics` | YOLO detect / segment / OBB. `classes:` selects (`[a, b]`) or renames (`{a: x, b: null}`) classes |
| producer | `annotations` | ground-truth boxes from a `coco`/`yolo` source |
| refiner | `ultralytics_sam` | SAM / MobileSAM / SAM2. Each image is encoded once and all boxes are decoded together |
| refiner | `perceptra_seg` | perceptra-seg `Segmentor` |
| filter | `model` | `action`, `metric`, `threshold`, `classes`, `dilate_px`, `max_region_frac`, `min_score`, `refine`, `min_remaining_area/frac` |
| filter | `score`, `area`, `classes`, `border`, `roi`, `aspect_ratio` | rule filters |
| writer | `yolo`, `coco`, `masks` | `include_empty` keeps negative images (default on) |

Further notes:
- When there are several producers, add `merge: {iou: 0.6, class_agnostic: false}` for mask-aware NMS across them.
- `task: segment` with a box-only producer requires a top-level `refiner:`. This is checked at build time.

**Choosing a filter metric.** IoA is the fraction of the *instance* that lies inside the filter region. It is asymmetric on purpose: a grab touching the corner of a large object must not remove the object, but a "waste" mask that is mostly grab must go. Use `carve` when instances partly overlap the unwanted object and the rest is worth keeping.

### Custom components

```python
from perceptra_train import register, Instances

@register("producer", "my_onnx")
class MyModel:
    task = "segment"
    names = {0: "waste"}
    def __init__(self, weights, device="auto"): ...
    def predict(self, frames) -> list[Instances]: ...   # frames[i].image is BGR uint8
    def close(self): ...
```

## 📁 Output

```
runs/waste_seg/                # output.layout: split_first (default)
├── train/
│   ├── images/                # symlinks (link_images: symlink|hardlink|copy|none)
│   ├── labels/*.txt           # yolo
│   ├── annotations.json       # coco (file_name relative to train/images/)
│   └── masks/ semantic/       # masks writer
├── val/ ...
├── data.yaml                  # train: train/images, val: val/images -> `yolo train data=...`
├── visualizations/            # audit images
├── _parts/                    # streaming COCO shards (merged by finalize)
├── manifest*.jsonl            # per-image status (resume / shards)
├── stats.json                 # counts per producer / filter / class / split
└── run_meta.json              # config, fingerprint, model sha256, versions
```

`output.layout: images_first` gives the Ultralytics coco8-style tree instead:
`images/train`, `labels/train`, `annotations/train.json`, `masks/train`. Ultralytics trains on both
layouts, because it finds each label file by replacing `/images/` with `/labels/` in the image path.

## 🚀 Scaling out

```bash
# 4 GPUs, one shard each
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i perceptra-train run p.yaml --shard $i/4 & done; wait
perceptra-train finalize runs/waste_seg    # merges COCO parts + stats
```

## 🔁 Legacy box → mask API

```python
from perceptra_train import DataGenerator
with DataGenerator({"model": "sam_v1", "device": "cuda"}, min_score_threshold=0.5, min_area=100) as gen:
    stats = gen.process_dataset("images/", "annotations.json", "out/", input_format="coco", output_format="yolo")
```

`perceptra-train --images ... --annotations ... --output ...` still works and is routed to `perceptra-train convert`. Both now run on the pipeline: annotations producer → SAM refiner → score and area filters. The output uses the layout above.

## 📄 License

Apache 2.0. See [LICENSE](LICENSE). The optional Ultralytics backend is AGPL-3.0.
