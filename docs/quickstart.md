# Quick Start Guide

## Installation

```bash
pip install "perceptra-train[ultralytics]"   # multi-model pipelines
pip install "perceptra-train[sam]"           # legacy box -> mask (DataGenerator)
```

## Multi-model pipeline

1. Inspect your models: `perceptra-train inspect models/*.pt`.
2. Write a pipeline YAML. Start from `examples/pipelines/bunker_waste_seg.yaml` or `multi_model_template.yaml`.
3. Validate it: `perceptra-train validate pipeline.yaml --load-models`.
4. Try a small sample and look at the visualisations: `perceptra-train run pipeline.yaml --limit 20`. Removed instances are drawn in red, labelled with the filter that removed them, and filter detections are drawn as yellow boxes. Tune the thresholds and run again into a new `output.dir`.
5. Run the full dataset: `perceptra-train run pipeline.yaml`. The run is resumable. On several GPUs, run with `--shard i/N` on each and finish with `perceptra-train finalize`.

## Legacy box -> mask usage

### 1. Command Line

```bash
perceptra-train --images data/images \\
           --annotations data/annotations.json \\
           --output output \\
           --input-format coco \\
           --output-format coco
```

### 2. Python API

```python
from perceptra_train import DataGenerator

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