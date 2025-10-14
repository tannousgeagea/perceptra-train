"""Command-line interface for PerceptraTrain."""

import argparse
import logging

from perceptra_train import DataGenerator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="PerceptraTrain: Convert detection annotations to segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # COCO to COCO
  PerceptraTrain --images data/coco/train2017 \\
             --annotations data/coco/annotations/instances_train2017.json \\
             --output data/coco_seg/train2017 \\
             --input-format coco --output-format coco

  # YOLO to YOLO
  PerceptraTrain --images data/yolo/images/train \\
             --annotations data/yolo/labels/train \\
             --output data/yolo_seg/train \\
             --input-format yolo --output-format yolo
        """
    )
    
    parser.add_argument(
        "--images", required=True,
        help="Directory containing images"
    )
    parser.add_argument(
        "--annotations", required=True,
        help="Path to annotations (COCO json or YOLO labels dir)"
    )
    parser.add_argument(
        "--output", required=True,
        help="Output directory for segmentation data"
    )
    parser.add_argument(
        "--input-format", choices=["yolo", "coco"], default="coco",
        help="Input annotation format"
    )
    parser.add_argument(
        "--output-format", choices=["yolo", "coco", "masks"], default="coco",
        help="Output format"
    )
    parser.add_argument(
        "--model", default="sam_v1",
        help="SAM model (sam_v1 or sam_v2)"
    )
    parser.add_argument(
        "--device", default="cuda",
        help="Device (cuda or cpu)"
    )
    parser.add_argument(
        "--min-score", type=float, default=0.5,
        help="Minimum confidence score"
    )
    parser.add_argument(
        "--min-area", type=int, default=100,
        help="Minimum mask area in pixels"
    )
    parser.add_argument(
        "--no-vis", action="store_true",
        help="Don't save visualizations"
    )
    
    args = parser.parse_args()
    
    # Create and run generator
    with DataGenerator(
        segmentor_config={
            "model": args.model,
            "device": args.device,
            "backend": "torch",
            "precision": "fp16" if args.device == "cuda" else "fp32",
        },
        min_score_threshold=args.min_score,
        min_area=args.min_area,
    ) as generator:
        generator.process_dataset(
            images_dir=args.images,
            annotations_path=args.annotations,
            output_dir=args.output,
            input_format=args.input_format,
            output_format=args.output_format,
            save_visualizations=not args.no_vis,
        )


if __name__ == "__main__":
    main()