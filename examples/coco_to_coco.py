"""Convert COCO detection to COCO segmentation."""

from pathlib import Path
from perceptra_train import DataGenerator

def main():
    """Convert COCO format."""
    
    # COCO dataset paths
    coco_root = Path("datasets/coco")
    output_root = Path("datasets/coco_segmentation")
    
    splits = {
        "train2017": "instances_train2017.json",
        "val2017": "instances_val2017.json",
    }
    
    # Initialize with high-quality settings
    with DataGenerator(
        segmentor_config={
            "model": "sam_v2",  # Use SAM v2 for best quality
            "device": "cuda",
            "precision": "fp16",
        },
        min_score_threshold=0.8,  # High confidence
        min_area=300,  # Larger objects
    ) as generator:
        
        for split, ann_file in splits.items():
            print(f"\nProcessing {split}...")
            
            stats = generator.process_dataset(
                images_dir=coco_root / split,
                annotations_path=coco_root / "annotations" / ann_file,
                output_dir=output_root / split,
                input_format="coco",
                output_format="coco",
                save_visualizations=True,
            )
            
            print(f"✓ {split}: Generated {stats['successful_masks']} masks")
    
    print("\n✓ COCO segmentation dataset ready!")


if __name__ == "__main__":
    main()