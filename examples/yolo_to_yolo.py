"""Convert YOLO detection to YOLO segmentation."""

from pathlib import Path
from perceptra_train import DataGenerator

def main():
    """Convert YOLO format."""
    
    # Dataset paths
    dataset_root = Path("datasets/yolo_detection")
    output_root = Path("datasets/yolo_segmentation")
    
    splits = ["train", "val"]
    
    # Initialize generator
    with DataGenerator(
        segmentor_config={
            "model": "sam_v1",
            "device": "cuda",
        },
        min_score_threshold=0.6,
    ) as generator:
        
        for split in splits:
            print(f"\nProcessing {split} split...")
            
            generator.process_dataset(
                images_dir=dataset_root / "images" / split,
                annotations_path=dataset_root / "labels" / split,
                output_dir=output_root / split,
                input_format="yolo",
                output_format="yolo",
                save_visualizations=True,
            )
    
    # Create data.yaml for training
    import yaml
    
    data_yaml = {
        "path": str(output_root.absolute()),
        "train": "train/images",
        "val": "val/images",
        "names": {
            0: "person",
            1: "car",
            2: "dog",
            # Add your classes
        }
    }
    
    with open(output_root / "data.yaml", "w") as f:
        yaml.dump(data_yaml, f)
    
    print(f"\n✓ Ready to train!")
    print(f"   yolo segment train data={output_root}/data.yaml model=yolov8n-seg.pt")


if __name__ == "__main__":
    main()