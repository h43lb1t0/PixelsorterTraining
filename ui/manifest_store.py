"""Scanning sorted image variations and managing manifest.jsonl records."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import random
import re
from typing import Any

VARIANT_JSON_RE = re.compile(r"^(.*)_var(\d+)\.json$", re.IGNORECASE)
METADATA_KEYS = {"sourceImage", "outputImage", "variationIndex"}


@dataclass
class VariantMetadata:
    variation_index: int
    json_path: Path
    image_path: Path
    source_image_name: str
    params: dict[str, Any]


@dataclass
class ImageGroup:
    stem: str
    variant_json_files: list[tuple[int, Path]]
    _loaded_variants: list[VariantMetadata] | None = field(default=None, repr=False)
    _source_image_rel: str | None = field(default=None, repr=False)

    def load(
        self, sorted_dir: Path, original_dir: Path
    ) -> tuple[str, Path | None, list[VariantMetadata]]:
        """Lazily load and cache variant JSON metadata for this image group."""
        if self._loaded_variants is None:
            variants: list[VariantMetadata] = []
            source_name = ""
            for fallback_idx, json_path in self.variant_json_files:
                with json_path.open("r", encoding="utf-8") as fh:
                    raw: dict[str, Any] = json.load(fh)

                var_idx = int(raw.get("variationIndex", fallback_idx))
                if not source_name and raw.get("sourceImage"):
                    source_name = str(raw["sourceImage"])

                output_name = raw.get("outputImage")
                if output_name:
                    image_path = sorted_dir / str(output_name)
                else:
                    image_path = json_path.with_suffix(".png")

                params = {k: v for k, v in raw.items() if k not in METADATA_KEYS}
                variants.append(
                    VariantMetadata(
                        variation_index=var_idx,
                        json_path=json_path,
                        image_path=image_path,
                        source_image_name=str(raw.get("sourceImage", source_name)),
                        params=params,
                    )
                )

            variants.sort(key=lambda v: v.variation_index)
            self._loaded_variants = variants
            if source_name:
                # Match manifest.example.jsonl format: "original/<filename>"
                clean_name = source_name.replace("\\", "/")
                if clean_name.startswith(f"{original_dir.name}/"):
                    self._source_image_rel = clean_name
                else:
                    self._source_image_rel = f"{original_dir.name}/{clean_name}"
            else:
                self._source_image_rel = f"{original_dir.name}/{self.stem}"

        assert self._source_image_rel is not None
        assert self._loaded_variants is not None
        source_filename = Path(self._source_image_rel).name
        original_path = original_dir / source_filename
        return (
            self._source_image_rel,
            (original_path if original_path.exists() else None),
            self._loaded_variants,
        )


def scan_image_groups(sorted_dir: Path) -> list[ImageGroup]:
    """Scan sorted_dir for <stem>_var<NN>.json files and group by image stem."""
    grouped: dict[str, list[tuple[int, Path]]] = {}
    if not sorted_dir.exists():
        return []

    with os.scandir(sorted_dir) as entries:
        for entry in entries:
            if not entry.is_file():
                continue
            name = entry.name
            if not name.endswith(".json"):
                continue
            match = VARIANT_JSON_RE.match(name)
            if not match:
                continue
            stem = match.group(1)
            var_idx = int(match.group(2))
            grouped.setdefault(stem, []).append((var_idx, Path(entry.path)))

    groups: list[ImageGroup] = []
    for stem in sorted(grouped.keys(), key=lambda s: s.lower()):
        items = sorted(grouped[stem], key=lambda item: item[0])
        groups.append(ImageGroup(stem=stem, variant_json_files=items))
    return groups


def format_params_short(params: dict[str, Any]) -> str:
    """Create a concise one-line summary of pixelsorter parameters for card labels."""
    parts: list[str] = []
    sort_by = params.get("sortBy")
    if sort_by:
        parts.append(str(sort_by))

    direction = params.get("direction")
    if direction:
        if direction == "ArbitraryAngle" and "arbitraryAngle" in params:
            try:
                angle = float(params["arbitraryAngle"])
                parts.append(f"Angle {angle:.1f}°")
            except (TypeError, ValueError):
                parts.append(str(direction))
        else:
            parts.append(str(direction))

    masks = params.get("masks")
    if isinstance(masks, dict):
        active: list[str] = []
        if masks.get("useSubjectMask"):
            active.append("Subject")
        if masks.get("useCannyMask"):
            canny = masks.get("canny") or {}
            pct = canny.get("thresholdPercent")
            active.append(f"Canny({pct})" if pct is not None else "Canny")
        if masks.get("useLuminanceMask"):
            lum = masks.get("luminance") or {}
            pct = lum.get("thresholdPercent")
            inv = " inv" if lum.get("inverted") else ""
            active.append(f"Lum({pct}{inv})" if pct is not None else "Lum")

        if active:
            combo = masks.get("combinationMode")
            mask_text = "+".join(active)
            if combo and len(active) > 1:
                mask_text = f"{mask_text} [{combo}]"
            parts.append(mask_text)
        else:
            parts.append("NoMask")

    return " · ".join(parts)


class ManifestStore:
    """Reads and atomically writes JSONL manifest records keyed by sourceImage."""

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path
        self._records: dict[str, dict[str, Any]] = {}
        self._stem_index: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self.manifest_path.exists():
            return

        text = self.manifest_path.read_text(encoding="utf-8").strip()
        if not text:
            return

        decoder = json.JSONDecoder()
        pos = 0
        length = len(text)
        while pos < length:
            while pos < length and text[pos].isspace():
                pos += 1
            if pos >= length:
                break
            obj, next_pos = decoder.raw_decode(text, pos)
            pos = next_pos
            if isinstance(obj, dict) and "sourceImage" in obj:
                source_image = str(obj["sourceImage"])
                self._records[source_image] = obj
                self._stem_index[Path(source_image).stem] = source_image

    @property
    def count(self) -> int:
        return len(self._records)

    def has_stem(self, stem: str) -> bool:
        return stem in self._stem_index

    def get(self, source_image: str) -> dict[str, Any] | None:
        return self._records.get(source_image)

    def upsert(
        self,
        source_image: str,
        split: str,
        variants: list[VariantMetadata],
        tiers: dict[int, int],
    ) -> dict[str, Any]:
        """Build a manifest record, store it, and atomically rewrite the JSONL file."""
        variant_entries: list[dict[str, Any]] = []
        for var in sorted(variants, key=lambda v: v.variation_index):
            if var.variation_index not in tiers:
                continue
            tier = int(tiers[var.variation_index])
            if tier not in (0, 1, 2, 3):
                raise ValueError(f"Tier must be between 0 and 3, got {tier}")
            variant_entries.append(
                {
                    "variationIndex": var.variation_index,
                    "tier": tier,
                    "params": var.params,
                }
            )

        record = {
            "sourceImage": source_image,
            "split": split,
            "variants": variant_entries,
        }
        self._records[source_image] = record
        self._stem_index[Path(source_image).stem] = source_image
        self._save_atomic()
        return record

    def remove(self, source_image: str) -> bool:
        if source_image not in self._records:
            return False
        del self._records[source_image]
        stem = Path(source_image).stem
        if self._stem_index.get(stem) == source_image:
            del self._stem_index[stem]
            for remaining_src in self._records:
                if Path(remaining_src).stem == stem:
                    self._stem_index[stem] = remaining_src
                    break
        self._save_atomic()
        return True

    def random_split(
        self,
        train_ratio: float = 0.85,
        train_label: str = "train",
        val_label: str = "val",
        seed: int | None = None,
    ) -> tuple[int, int]:
        """Randomly assign all stored records to train/val using the given train ratio."""
        keys = list(self._records.keys())
        if not keys:
            return 0, 0

        rng = random.Random(seed)
        rng.shuffle(keys)
        train_count = round(len(keys) * train_ratio)
        train_keys = set(keys[:train_count])

        for key, record in self._records.items():
            record["split"] = train_label if key in train_keys else val_label

        self._save_atomic()
        val_count = len(keys) - train_count
        return train_count, val_count

    def _save_atomic(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            for record in self._records.values():
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_path, self.manifest_path)
