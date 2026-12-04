"""Image thumbnail loading and thread-safe LRU caching."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading

from PIL import Image, ImageOps


def load_pil_thumbnail(path: Path, max_w: int, max_h: int) -> Image.Image:
    """Open an image, apply EXIF orientation, and fit within (max_w, max_h)."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        copy = img.copy()
    copy.thumbnail((max(32, max_w), max(32, max_h)), Image.Resampling.LANCZOS)
    return copy


class ThumbnailCache:
    """Thread-safe LRU cache for resized PIL images."""

    def __init__(self, max_items: int = 72) -> None:
        self._max_items = max_items
        self._cache: OrderedDict[tuple[Path, int, int], Image.Image] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[Path, int, int]) -> Image.Image | None:
        with self._lock:
            img = self._cache.get(key)
            if img is not None:
                self._cache.move_to_end(key)
            return img

    def put(self, key: tuple[Path, int, int], img: Image.Image) -> None:
        with self._lock:
            self._cache[key] = img
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_items:
                self._cache.popitem(last=False)
