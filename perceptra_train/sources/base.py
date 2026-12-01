"""Source protocol."""

from __future__ import annotations

from typing import Iterator, Protocol

from perceptra_train.core.types import ImageRecord

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


class Source(Protocol):
    """Yields records in a deterministic order.

    Sources that carry ground-truth annotations (COCO / YOLO) expose
    ``category_names`` and store per-image boxes in ``record.meta["gt"]``.
    """

    def __iter__(self) -> Iterator[ImageRecord]: ...
