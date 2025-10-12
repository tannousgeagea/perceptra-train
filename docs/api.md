# API Reference

## DataGenerator

Main class for converting detection annotations to segmentation.

### Constructor

```python
DataGenerator(
    segmentor_config: dict | None = None,
    min_score_threshold: float = 0.5,
    min_area: int = 100,
)
```

**Parameters:**
- `segmentor_config`: Configuration for Segmentor instance
- `min_score_threshold`: Minimum mask confidence (0-1)
- `min_area`: Minimum mask area in pixels

### Methods

#### process_dataset

```python
def process_dataset(
    images_dir: str | Path,
    annotations_path: str | Path,
    output_dir: str | Path,
    input_format: Literal["yolo", "coco"] = "coco",
    output_format: Literal["yolo", "coco", "masks"] = "coco",
    save_visualizations: bool = True,
) -> dict[str, Any]
```

Process entire dataset from detection to segmentation.

**Returns:** Dictionary with statistics

#### close

```python
def close() -> None
```

Clean up resources.

## Converters

### COCOConverter

Handle COCO format conversions.

### YOLOConverter

Handle YOLO format conversions.