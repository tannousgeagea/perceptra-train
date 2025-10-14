"""Basic usage example for PerceptraTrain."""

from perceptra_train import DataGenerator

def main():
    """Basic example."""
    
    print("PerceptraTrain - Basic Usage Example")
    print("=" * 60)
    
    # Initialize generator
    print("\n1. Initializing generator...")
    generator = DataGenerator(
        segmentor_config={
            "model": "sam_v1",
            "device": "cuda",
            "precision": "fp16",
        },
        min_score_threshold=0.7,
        min_area=200,
    )
    
    # Process dataset
    print("\n2. Processing dataset...")
    stats = generator.process_dataset(
        images_dir="data/images",
        annotations_path="data/annotations.json",
        output_dir="output/segmentation",
        input_format="coco",
        output_format="coco",
        save_visualizations=True,
    )
    
    # Print results
    print("\n3. Results:")
    print(f"   Total images: {stats['total_images']}")
    print(f"   Successful masks: {stats['successful_masks']}")
    print(f"   Success rate: {stats['successful_masks']/stats['total_boxes']*100:.1f}%")
    
    # Cleanup
    generator.close()
    print("\n✓ Done!")


if __name__ == "__main__":
    main()