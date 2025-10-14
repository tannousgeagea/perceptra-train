"""Visualization utilities."""

import cv2
import numpy as np
from pathlib import Path


def save_visualization(
    image: np.ndarray,
    results: list[dict],
    output_path: Path,
) -> None:
    """Save visualization with masks overlaid."""
    vis_image = image.copy()
    
    # Random colors for each mask
    colors = np.random.randint(0, 255, size=(len(results), 3), dtype=np.uint8)
    
    for idx, result in enumerate(results):
        mask = result["mask"]
        color = colors[idx]
        
        # Create colored overlay
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color
        
        # Blend
        vis_image = cv2.addWeighted(vis_image, 1.0, colored_mask, 0.5, 0)
        
        # Draw bbox and label
        if result["bbox"]:
            x1, y1, x2, y2 = result["bbox"]
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color.tolist(), 2)
            
            label = f"{result['class_name']} {result['score']:.2f}"
            cv2.putText(
                vis_image, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color.tolist(), 2
            )
    
    cv2.imwrite(str(output_path), cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))