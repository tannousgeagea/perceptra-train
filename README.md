# 🎯 PerceptraTrain

**From Boxes to Masks, Automatically**

Convert object detection annotations to segmentation format for training

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

[Quick Start](#quick-start) •
[Installation](#installation) •
[Examples](#examples) •
[Documentation](#documentation)



---

## ✨ Features

- 🔄 **Multi-Format Support**: YOLO ↔ COCO ↔ Binary Masks
- 🚀 **Powered by SAM**: High-quality segmentation using Meta's Segment Anything
- ⚡ **GPU Accelerated**: Process thousands of images quickly
- 📊 **Quality Filtering**: Automatic confidence and area-based filtering
- 🎨 **Visualizations**: See results immediately
- 🔧 **Flexible API**: Both CLI and Python API

## 🎯 Use Cases

- ✅ Train YOLO segmentation models from detection datasets
- ✅ Enhance COCO datasets with segmentation masks
- ✅ Convert detection model predictions to segmentation
- ✅ Generate pseudo-labels for semi-supervised learning
- ✅ Data augmentation pipelines

## 📦 Installation

```bash
pip install perceptra-train
```

This automatically installs `segmentor[torch]` as a dependency.

## ⚡ Quick Start

### Command Line

```bash
# COCO to COCO
perceptra-train --images data/coco/train2017 \
           --annotations data/coco/annotations/instances_train2017.json \
           --output data/coco_seg/train2017 \
           --input-format coco \
           --output-format coco

# YOLO to YOLO
perceptra-train --images data/yolo/images/train \
           --annotations data/yolo/labels/train \
           --output data/yolo_seg/train \
           --input-format yolo \
           --output-format yolo
```

### Python API

```python
from perceptra_train import DataGenerator

# Initialize
generator = DataGenerator(
    segmentor_config={"model": "sam_v1", "device": "cuda"},
    min_score_threshold=0.7,
)

# Process dataset
stats = generator.process_dataset(
    images_dir="data/images",
    annotations_path="data/annotations.json",
    output_dir="data/segmentation",
    input_format="coco",
    output_format="coco",
)

print(f"Generated {stats['successful_masks']} masks!")
generator.close()
```

### Context Manager (Recommended)

```python
from perceptra_train import DataGenerator

with DataGenerator() as generator:
    generator.process_dataset(
        images_dir="data/images",
        annotations_path="data/annotations.json",
        output_dir="data/segmentation",
        input_format="coco",
        output_format="coco",
    )
```

## 📚 Examples

### Train YOLOv8 Segmentation

```bash
# Step 1: Convert detection to segmentation
perceptra-train --images datasets/train/images \
           --annotations datasets/train/labels \
           --output datasets/train_seg \
           --input-format yolo \
           --output-format yolo

# Step 2: Train YOLO segmentation model
yolo segment train data=datasets/train_seg/data.yaml model=yolov8n-seg.pt
```

### From Detection Model to Segmentation

```python
from ultralytics import YOLO
from perceptra_train import DataGenerator

# Run detection model
detector = YOLO("yolov8n.pt")
detector.predict("unlabeled_images/", save_txt=True)

# Convert to segmentation
with DataGenerator() as generator:
    generator.process_dataset(
        images_dir="unlabeled_images",
        annotations_path="runs/detect/predict/labels",
        output_dir="segmentation_dataset",
        input_format="yolo",
        output_format="yolo",
    )
```

### Batch Processing Multiple Datasets

```python
from perceptra_train import DataGenerator

datasets = ["train", "val", "test"]

with DataGenerator(
    segmentor_config={"model": "sam_v1", "device": "cuda"}
) as generator:
    for split in datasets:
        print(f"Processing {split}...")
        generator.process_dataset(
            images_dir=f"data/{split}/images",
            annotations_path=f"data/{split}/annotations.json",
            output_dir=f"data_seg/{split}",
            input_format="coco",
            output_format="coco",
        )
```

## 🔧 Configuration

### perceptra-train Configuration

```python
generator = DataGenerator(
    segmentor_config={
        "model": "sam_v1",        # or "sam_v2"
        "device": "cuda",         # or "cpu"
        "precision": "fp16",      # "fp16", "bf16", or "fp32"
        "encoder_variant": "vit_h",  # "vit_h", "vit_l", or "vit_b"
    }
)
```

### Quality Thresholds

```python
generator = DataGenerator(
    min_score_threshold=0.7,  # Minimum mask confidence (0-1)
    min_area=200,             # Minimum mask area in pixels
)
```

## 📊 Input/Output Formats

### COCO Format

**Input (Detection):**
- JSON file with bounding boxes
- Format: `{"images": [...], "annotations": [{"bbox": [x, y, w, h], ...}]}`

**Output (Segmentation):**
- JSON file with polygon segmentation
- Format: `{"annotations": [{"segmentation": [[x1, y1, x2, y2, ...]], ...}]}`

### YOLO Format

**Input (Detection):**
- Text files with normalized coordinates
- Format: `class_id x_center y_center width height`

**Output (Segmentation):**
- Text files with normalized polygon points
- Format: `class_id x1 y1 x2 y2 x3 y3 ...`

### Binary Masks

**Output:**
- PNG files for each object
- Grayscale: 0 = background, 255 = object
- Naming: `{image_name}_{object_index}.png`

## 🚀 Performance

Approximate speeds on RTX 4090 with SAM v1 (vit_h):

| Image Size | Objects/Image | Speed (img/sec) |
|------------|---------------|-----------------|
| 640x480    | 5             | 6.5             |
| 1280x720   | 10            | 3.2             |
| 1920x1080  | 15            | 1.8             |

**Tips for Speed:**
- Use GPU: `device="cuda"`
- Enable FP16: `precision="fp16"`
- Use smaller model: `encoder_variant="vit_b"`
- Disable visualizations: `save_visualizations=False`

## 📁 Output Structure

```
output_dir/
├── annotations.json          # COCO segmentation (if output_format="coco")
├── labels/                   # YOLO segmentation (if output_format="yolo")
│   ├── image1.txt
│   └── image2.txt
├── masks/                    # Binary masks (if output_format="masks")
│   ├── image1_0.png
│   └── image1_1.png
└── visualizations/           # Visual inspection
    ├── image1_seg.jpg
    └── image2_seg.jpg
```

## 🔍 Quality Control

PerceptraTrain automatically:
- ✅ Filters masks by confidence score
- ✅ Removes tiny masks (noise)
- ✅ Validates polygon coordinates
- ✅ Generates visualizations for inspection

## 🛠️ Command Line Options

```bash
PerceptraTrain --help

Options:
  --images DIR              Directory containing images (required)
  --annotations PATH        Path to annotations (required)
  --output DIR              Output directory (required)
  --input-format FORMAT     Input format: yolo, coco (default: coco)
  --output-format FORMAT    Output format: yolo, coco, masks (default: coco)
  --model MODEL             SAM model: sam_v1, sam_v2 (default: sam_v1)
  --device DEVICE           Device: cuda, cpu (default: cuda)
  --min-score FLOAT         Min confidence score (default: 0.5)
  --min-area INT            Min mask area in pixels (default: 100)
  --no-vis                  Don't save visualizations
```

## 📖 Documentation

- [Quick Start Guide](docs/quickstart.md)
- [API Reference](docs/api.md)
- [Examples](examples/)
- [Troubleshooting](docs/troubleshooting.md)

## 🤝 Contributing

Contributions welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md)

## 📄 License

Apache 2.0 - See [LICENSE](LICENSE)

## 🙏 Acknowledgments

- Built on [Segmentor](https://github.com/tannousgeagea/segmentor)
- Powered by Meta's [Segment Anything Model (SAM)](https://segment-anything.com/)
- Inspired by the need for easier segmentation dataset creation

## 📞 Support

- 🐛 Issues: [GitHub Issues](https://github.com/tannousgeagea/PerceptraTrain/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/tannousgeagea/PerceptraTrain/discussions)
- 📧 Email: support@example.com

---

<div align="center">

**Made with ❤️ for the Computer Vision community**

[⭐ Star on GitHub](https://github.com/tannousgeagea/PerceptraTrain) • [📦 PyPI](https://pypi.org/project/PerceptraTrain/)

</div>
```
