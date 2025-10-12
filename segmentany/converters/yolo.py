"""YOLO format converter."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class YOLOConverter:
    """Handle YOLO format conversions."""
    
    def load_annotations(
        self, labels_dir: Path, images_dir: Path
    ) -> dict[str, list[dict[str, Any]]]:
        """Load YOLO detection annotations."""
        grouped = {}
        
        for label_file in labels_dir.glob("*.txt"):
            image_name = label_file.stem
            
            # Find corresponding image
            image_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                candidate = images_dir / f"{image_name}{ext}"
                if candidate.exists():
                    image_path = candidate
                    break
            
            if image_path is None:
                continue
            
            # Load image dimensions
            image = Image.open(image_path)
            img_w, img_h = image.size
            
            # Parse YOLO annotations
            boxes = []
            with open(label_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    
                    class_id = int(parts[0])
                    x_center, y_center, w, h = map(float, parts[1:5])
                    
                    # Convert to absolute coordinates
                    x1 = int((x_center - w / 2) * img_w)
                    y1 = int((y_center - h / 2) * img_h)
                    x2 = int((x_center + w / 2) * img_w)
                    y2 = int((y_center + h / 2) * img_h)
                    
                    boxes.append({
                        "box": (x1, y1, x2, y2),
                        "category_id": class_id,
                        "class_name": f"class_{class_id}",
                    })
            
            grouped[{"file_name": image_path.name, "id": len(grouped)}] = boxes
        
        return grouped
    
    def save_results(
        self,
        output_path: Path,
        results: list[dict[str, Any]],
        image_shape: tuple[int, int, int],
    ) -> None:
        """Save YOLO segmentation format."""
        h, w = image_shape[:2]
        
        with open(output_path, "w") as f:
            for result in results:
                class_id = result["category_id"]
                polygons = result["polygons"]
                
                if not polygons:
                    continue
                
                # Use largest polygon
                largest_poly = max(polygons, key=len)
                
                # Normalize coordinates
                normalized = []
                for x, y in largest_poly:
                    normalized.extend([x / w, y / h])
                
                # Write: class_id x1 y1 x2 y2 ... xn yn
                f.write(f"{class_id} " + " ".join(map(str, normalized)) + "\n")