# Quick Start Guide

## Installation

```bash
pip install segmentany
```

## Basic Usage

### 1. Command Line

```bash
segmentany --images data/images \\
           --annotations data/annotations.json \\
           --output output \\
           --input-format coco \\
           --output-format coco
```

### 2. Python API

```python
from segmentany import DataGenerator

with DataGenerator() as generator:
    stats = generator.process_dataset(
        images_dir="data/images",
        annotations_path="data/annotations.json",
        output_dir="output",
        input_format="coco",
        output_format="coco",
    )
    
print(f"Generated {stats['successful_masks']} masks!")
```

## Examples

See the `examples/` directory for more detailed usage examples.