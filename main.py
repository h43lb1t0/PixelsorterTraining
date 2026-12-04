"""CLI entrypoint for the Pixelsorter tier rating desktop UI."""

from __future__ import annotations

import argparse
from pathlib import Path
import tkinter as tk

from ui import RatingApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Einfache UI zum Bewerten von Pixelsorter-Variationen (Tier 0–3) für manifest.jsonl."
    )
    parser.add_argument(
        "--sorted-dir",
        type=Path,
        default=Path("sorted"),
        help="Ordner mit sortierten PNG/JSON-Dateien",
    )
    parser.add_argument(
        "--original-dir",
        type=Path,
        default=Path("original"),
        help="Ordner mit Originalbildern",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifest.jsonl"),
        help="Ziel-Manifestdatei (.jsonl)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    RatingApp(
        root=root,
        sorted_dir=args.sorted_dir,
        original_dir=args.original_dir,
        manifest_path=args.manifest,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
