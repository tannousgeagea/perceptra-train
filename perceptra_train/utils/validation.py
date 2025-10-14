"""Validation utilities for PerceptraTrain."""

from pathlib import Path
from typing import Any

import numpy as np


def validate_image_path(image_path: Path) -> bool:
    """Validate that image path exists and is readable.
    
    Args:
        image_path: Path to image file
        
    Returns:
        True if valid, False otherwise
    """
    if not image_path.exists():
        return False
    
    if not image_path.is_file():
        return False
    
    # Check if it has a valid image extension
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    if image_path.suffix.lower() not in valid_extensions:
        return False
    
    return True


def validate_box(
    box: tuple[int, int, int, int],
    image_shape: tuple[int, int, int]
) -> bool:
    """Validate bounding box coordinates.
    
    Args:
        box: Bounding box as (x1, y1, x2, y2)
        image_shape: Image shape as (H, W, C)
        
    Returns:
        True if valid, False otherwise
    """
    x1, y1, x2, y2 = box
    h, w = image_shape[:2]
    
    # Check if coordinates are within bounds
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False
    
    # Check if box has positive area
    if x2 <= x1 or y2 <= y1:
        return False
    
    return True


def validate_polygon(polygon: list[tuple[float, float]]) -> bool:
    """Validate polygon coordinates.
    
    Args:
        polygon: List of (x, y) coordinate tuples
        
    Returns:
        True if valid, False otherwise
    """
    if len(polygon) < 3:
        return False
    
    # Check if all coordinates are numbers
    try:
        for x, y in polygon:
            float(x)
            float(y)
    except (TypeError, ValueError):
        return False
    
    return True


def validate_coco_annotation(annotation: dict[str, Any]) -> bool:
    """Validate COCO annotation structure.
    
    Args:
        annotation: COCO annotation dictionary
        
    Returns:
        True if valid, False otherwise
    """
    required_keys = {"id", "image_id", "category_id", "bbox"}
    
    if not all(key in annotation for key in required_keys):
        return False
    
    # Validate bbox format [x, y, width, height]
    bbox = annotation["bbox"]
    if len(bbox) != 4:
        return False
    
    if any(v < 0 for v in bbox):
        return False
    
    return True


def validate_yolo_annotation(line: str) -> bool:
    """Validate YOLO annotation line.
    
    Args:
        line: YOLO annotation line
        
    Returns:
        True if valid, False otherwise
    """
    parts = line.strip().split()
    
    # Detection format: class x_center y_center width height
    if len(parts) < 5:
        return False
    
    try:
        class_id = int(parts[0])
        coords = [float(x) for x in parts[1:5]]
        
        # Check if class_id is non-negative
        if class_id < 0:
            return False
        
        # Check if coordinates are in [0, 1] range
        if not all(0 <= c <= 1 for c in coords):
            return False
        
        return True
        
    except (ValueError, IndexError):
        return False