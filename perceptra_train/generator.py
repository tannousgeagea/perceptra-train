"""Main data generator for PerceptraTrain."""

import json
import logging
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from perceptra_seg import Segmentor

logger = logging.getLogger(__name__)


class DataGenerator:
    """Generate segmentation annotations from detection bounding boxes.
    
    This is the main class for converting detection datasets to segmentation format.
    
    Args:
        segmentor_config: Configuration dict for Segmentor instance
        min_score_threshold: Minimum confidence score to keep masks (0-1)
        min_area: Minimum mask area in pixels
        
    Example:
        >>> generator = DataGenerator(
        ...     segmentor_config={"model": "sam_v1", "device": "cuda"},
        ...     min_score_threshold=0.7,
        ...     min_area=200
        ... )
        >>> 
        >>> stats = generator.process_dataset(
        ...     images_dir="images/",
        ...     annotations_path="annotations.json",
        ...     output_dir="output/",
        ...     input_format="coco",
        ...     output_format="coco"
        ... )
        >>> 
        >>> generator.close()
    """
    
    def __init__(
        self,
        segmentor_config: dict[str, Any] | None = None,
        min_score_threshold: float = 0.5,
        min_area: int = 100,
    ) -> None:
        """Initialize the data generator."""
        config = segmentor_config or {
            "model": "sam_v1",
            "backend": "torch",
            "device": "cuda",
            "precision": "fp16",
        }
        
        logger.info("Initializing PerceptraTrain DataGenerator...")
        self.segmentor = Segmentor(**config)
        self.segmentor.warmup()
        
        self.min_score_threshold = min_score_threshold
        self.min_area = min_area
        
        logger.info("✓ DataGenerator ready")
    
    def process_dataset(
        self,
        images_dir: str | Path,
        annotations_path: str | Path,
        output_dir: str | Path,
        input_format: Literal["yolo", "coco"] = "coco",
        output_format: Literal["yolo", "coco", "masks"] = "coco",
        save_visualizations: bool = True,
    ) -> dict[str, Any]:
        """Process entire dataset from detection to segmentation.
        
        Args:
            images_dir: Directory containing images
            annotations_path: Path to detection annotations
            output_dir: Directory to save segmentation data
            input_format: Input annotation format ('yolo' or 'coco')
            output_format: Output format ('yolo', 'coco', or 'masks')
            save_visualizations: Whether to save visualization images
            
        Returns:
            Dictionary with processing statistics
            
        Example:
            >>> stats = generator.process_dataset(
            ...     images_dir="coco/train2017",
            ...     annotations_path="coco/annotations/instances_train2017.json",
            ...     output_dir="coco_seg/train2017",
            ...     input_format="coco",
            ...     output_format="coco"
            ... )
            >>> print(f"Processed {stats['total_images']} images")
            >>> print(f"Generated {stats['successful_masks']} masks")
        """
        from perceptra_train.converters.coco import COCOConverter
        from perceptra_train.converters.yolo import YOLOConverter
        
        images_dir = Path(images_dir)
        annotations_path = Path(annotations_path)
        output_dir = Path(output_dir)
        
        # Create output directories
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if save_visualizations:
            vis_dir = output_dir / "visualizations"
            vis_dir.mkdir(exist_ok=True)
        
        # Select converter based on format
        if input_format == "coco":
            converter = COCOConverter()
            image_annotations = converter.load_annotations(annotations_path, images_dir)
        else:
            converter = YOLOConverter()
            image_annotations = converter.load_annotations(annotations_path, images_dir)
        
        # Initialize statistics
        stats = {
            "total_images": 0,
            "total_boxes": 0,
            "successful_masks": 0,
            "failed_masks": 0,
            "low_score_rejected": 0,
            "small_area_rejected": 0,
        }
        
        # Prepare output structure
        if output_format == "coco":
            output_data = converter.init_output(image_annotations)
        elif output_format == "yolo":
            labels_dir = output_dir / "labels"
            labels_dir.mkdir(exist_ok=True)
        else:  # masks
            masks_dir = output_dir / "masks"
            masks_dir.mkdir(exist_ok=True)
        
        logger.info(f"Processing {len(image_annotations)} images...")
        
        # Process each image
        for img_info, boxes in tqdm(image_annotations.items(), desc="Generating masks"):
            stats["total_images"] += 1
            stats["total_boxes"] += len(boxes)
            
            # Load image
            image_path = images_dir / img_info["file_name"]
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
            
            image = np.array(Image.open(image_path))
            
            # Process each box
            image_results = []
            for box_info in boxes:
                result = self._process_box(image, box_info, stats)
                if result is not None:
                    image_results.append(result)
            
            # Save results
            if image_results:
                if output_format == "coco":
                    converter.add_results(output_data, img_info, image_results)
                elif output_format == "yolo":
                    converter.save_results(
                        labels_dir / f"{image_path.stem}.txt",
                        image_results,
                        image.shape
                    )
                else:  # masks
                    for idx, result in enumerate(image_results):
                        mask_path = masks_dir / f"{image_path.stem}_{idx}.png"
                        cv2.imwrite(str(mask_path), result["mask"] * 255)
                
                # Save visualization
                if save_visualizations:
                    from perceptra_train.utils.visualization import save_visualization
                    
                    vis_path = vis_dir / f"{image_path.stem}_seg.jpg"
                    save_visualization(image, image_results, vis_path)
        
        # Save final output
        if output_format == "coco":
            output_file = output_dir / "annotations.json"
            converter.save_output(output_data, output_file)
            logger.info(f"Saved COCO annotations to {output_file}")
        
        # Log statistics
        self._log_stats(stats)
        
        return stats
    
    def _process_box(
        self,
        image: np.ndarray,
        box_info: dict[str, Any],
        stats: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Process a single bounding box."""
        try:
            box = box_info["box"]
            
            result = self.segmentor.segment_from_box(
                image,
                box=box,
                output_formats=["numpy", "polygons", "rle"],
            )
            
            # Quality filters
            if result.score < self.min_score_threshold:
                stats["low_score_rejected"] += 1
                return None
            
            if result.area < self.min_area:
                stats["small_area_rejected"] += 1
                return None
            
            stats["successful_masks"] += 1
            
            return {
                "mask": result.mask,
                "polygons": result.polygons,
                "rle": result.rle,
                "score": result.score,
                "area": result.area,
                "bbox": result.bbox,
                "category_id": box_info.get("category_id", 0),
                "class_name": box_info.get("class_name", "object"),
            }
            
        except Exception as e:
            logger.warning(f"Failed to process box: {e}")
            stats["failed_masks"] += 1
            return None
    
    def _log_stats(self, stats: dict[str, Any]) -> None:
        """Log processing statistics."""
        logger.info("\n" + "=" * 60)
        logger.info("Processing Complete!")
        logger.info("=" * 60)
        logger.info(f"Images processed: {stats['total_images']}")
        logger.info(f"Total boxes: {stats['total_boxes']}")
        logger.info(f"Successful masks: {stats['successful_masks']}")
        logger.info(f"Failed masks: {stats['failed_masks']}")
        logger.info(f"Rejected (low score): {stats['low_score_rejected']}")
        logger.info(f"Rejected (small area): {stats['small_area_rejected']}")
        
        if stats['total_boxes'] > 0:
            success_rate = stats['successful_masks'] / stats['total_boxes'] * 100
            logger.info(f"Success rate: {success_rate:.1f}%")
        
        logger.info("=" * 60)
    
    def close(self) -> None:
        """Clean up resources."""
        if self.segmentor:
            self.segmentor.close()
    
    def __enter__(self) -> "DataGenerator":
        """Context manager entry."""
        return self
    
    def __exit__(self, *args: Any) -> None:
        """Context manager exit."""
        self.close()