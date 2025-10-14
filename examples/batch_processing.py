"""Batch processing with custom settings."""

from pathlib import Path
from perceptra_train import DataGenerator

def process_custom_dataset(
    name: str,
    images_dir: Path,
    annotations_path: Path,
    output_dir: Path,
    generator: DataGenerator,
) -> dict:
    """Process a single dataset split."""
    
    print(f"\nProcessing {name}...")
    
    stats = generator.process_dataset(
        images_dir=images_dir,
        annotations_path=annotations_path,
        output_dir=output_dir,
        input_format="coco",
        output_format="coco",
        save_visualizations=True,
    )
    
    return stats


def main():
    """Batch process multiple datasets."""
    
    datasets = [
        {
            "name": "Training Set",
            "images": "data/train/images",
            "annotations": "data/train/annotations.json",
            "output": "output/train",
        },
        {
            "name": "Validation Set",
            "images": "data/val/images",
            "annotations": "data/val/annotations.json",
            "output": "output/val",
        },
        {
            "name": "Test Set",
            "images": "data/test/images",
            "annotations": "data/test/annotations.json",
            "output": "output/test",
        },
    ]
    
    # Process all datasets with one generator instance
    with DataGenerator(
        segmentor_config={
            "model": "sam_v1",
            "device": "cuda",
            "precision": "fp16",
            "cache.enabled": True,  # Enable caching
        },
        min_score_threshold=0.75,
        min_area=150,
    ) as generator:
        
        all_stats = {}
        
        for dataset in datasets:
            stats = process_custom_dataset(
                name=dataset["name"],
                images_dir=Path(dataset["images"]),
                annotations_path=Path(dataset["annotations"]),
                output_dir=Path(dataset["output"]),
                generator=generator,
            )
            
            all_stats[dataset["name"]] = stats
        
        # Print summary
        print("\n" + "=" * 70)
        print("Overall Summary")
        print("=" * 70)
        
        total_images = sum(s["total_images"] for s in all_stats.values())
        total_masks = sum(s["successful_masks"] for s in all_stats.values())
        
        for name, stats in all_stats.items():
            success_rate = (
                stats["successful_masks"] / stats["total_boxes"] * 100
                if stats["total_boxes"] > 0 else 0
            )
            print(f"\n{name}:")
            print(f"  Images: {stats['total_images']}")
            print(f"  Masks: {stats['successful_masks']}")
            print(f"  Success rate: {success_rate:.1f}%")
        
        print(f"\nTotal: {total_images} images, {total_masks} masks")
        print("=" * 70)


if __name__ == "__main__":
    main()