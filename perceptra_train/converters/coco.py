"""COCO format converter."""

import json
from pathlib import Path
from typing import Any


class COCOConverter:
    """Handle COCO format conversions."""
    
    def load_annotations(
        self, json_path: Path, images_dir: Path
    ) -> dict[dict[str, Any], list[dict[str, Any]]]:
        """Load COCO detection annotations and group by image."""
        with open(json_path) as f:
            coco_data = json.load(f)
        
        images = {img["id"]: img for img in coco_data["images"]}
        categories = {cat["id"]: cat["name"] for cat in coco_data["categories"]}
        
        grouped = {}
        for ann in coco_data["annotations"]:
            img_id = ann["image_id"]
            img_info = images[img_id]
            
            if img_info not in grouped:
                grouped[img_info] = []
            
            # Convert COCO bbox [x, y, w, h] to [x1, y1, x2, y2]
            x, y, w, h = ann["bbox"]
            box = (int(x), int(y), int(x + w), int(y + h))
            
            grouped[img_info].append({
                "box": box,
                "category_id": ann["category_id"],
                "class_name": categories.get(ann["category_id"], "unknown"),
            })
        
        self.original_coco = coco_data
        return grouped
    
    def init_output(self, image_annotations: dict) -> dict[str, Any]:
        """Initialize COCO output structure."""
        return {
            "images": self.original_coco.get("images", []),
            "categories": self.original_coco.get("categories", []),
            "annotations": [],
            "info": self.original_coco.get("info", {}),
            "licenses": self.original_coco.get("licenses", []),
        }
    
    def add_results(
        self,
        output_data: dict[str, Any],
        img_info: dict[str, Any],
        results: list[dict[str, Any]],
    ) -> None:
        """Add segmentation results to COCO output."""
        for result in results:
            polygons = result["polygons"]
            
            # Flatten polygons for COCO format
            segmentation = []
            for poly in polygons:
                flat_poly = [coord for point in poly for coord in point]
                segmentation.append(flat_poly)
            
            x1, y1, x2, y2 = result["bbox"]
            
            output_data["annotations"].append({
                "id": len(output_data["annotations"]) + 1,
                "image_id": img_info["id"],
                "category_id": result["category_id"],
                "segmentation": segmentation,
                "area": float(result["area"]),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "iscrowd": 0,
            })
    
    def save_output(self, output_data: dict[str, Any], output_path: Path) -> None:
        """Save COCO annotations to file."""
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)