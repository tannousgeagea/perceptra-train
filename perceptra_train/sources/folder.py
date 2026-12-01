"""Plain image folder source."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from perceptra_train.core.registry import register
from perceptra_train.core.types import ImageRecord
from perceptra_train.sources.base import IMAGE_EXTENSIONS


@register("source", "folder")
class FolderSource:
    """All images below ``path`` (recursively by default), sorted by relative path.

    Args:
        path: Root directory.
        recursive: Descend into sub-directories.
        extensions: Accepted file extensions (case-insensitive).
        list_file: Optional text file with one relative path per line; restricts
            the source to those images (handy for curated subsets).
    """

    def __init__(
        self,
        path: str | Path,
        recursive: bool = True,
        extensions: list[str] | tuple[str, ...] = IMAGE_EXTENSIONS,
        list_file: str | Path | None = None,
    ) -> None:
        self.root = Path(path).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"image folder not found: {self.root}")
        self.recursive = recursive
        self.extensions = tuple(e.lower() for e in extensions)
        self.list_file = Path(list_file) if list_file else None

    def _scan(self) -> list[str]:
        if self.list_file is not None:
            keys = [ln.strip() for ln in self.list_file.read_text().splitlines() if ln.strip()]
            return sorted(k for k in keys if (self.root / k).is_file())
        keys: list[str] = []
        if self.recursive:
            for dirpath, dirnames, filenames in os.walk(self.root, followlinks=True):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                rel = Path(dirpath).relative_to(self.root)
                for fn in filenames:
                    if fn.lower().endswith(self.extensions) and not fn.startswith("."):
                        keys.append((rel / fn).as_posix())
        else:
            with os.scandir(self.root) as it:
                for e in it:
                    if e.is_file() and e.name.lower().endswith(self.extensions):
                        keys.append(e.name)
        return sorted(keys)

    def __iter__(self) -> Iterator[ImageRecord]:
        for key in self._scan():
            yield ImageRecord(key=key, path=self.root / key)
