"""Color palette, UI constants, and shared widget helpers for the rating app."""

from __future__ import annotations

import tkinter as tk
from typing import Callable

# Dark UI palette
BG_APP = "#14161b"
BG_BAR = "#1b1f27"
BG_CARD = "#1f242e"
BG_IMAGE = "#101217"
BG_BTN = "#2b3240"
BG_BTN_HOVER = "#394254"
BORDER_DEFAULT = "#2f3747"
FG_PRIMARY = "#f3f4f6"
FG_MUTED = "#9ca3af"
FG_DIM = "#6b7280"

TIER_COLORS: dict[int, tuple[str, str]] = {
    0: ("#64748b", "#ffffff"),  # Slate / Tier 0
    1: ("#d97706", "#ffffff"),  # Amber / Tier 1
    2: ("#2563eb", "#ffffff"),  # Blue / Tier 2
    3: ("#16a34a", "#ffffff"),  # Green / Tier 3
}

SPLIT_OPTIONS = ("train", "val", "test")


def make_button(
    parent: tk.Misc,
    text: str,
    command: Callable[[], object],
    *,
    bg: str = BG_BTN,
    hover: str = BG_BTN_HOVER,
    fg: str = FG_PRIMARY,
    bold: bool = False,
    padx: int = 12,
    pady: int = 6,
) -> tk.Button:
    """Create a flat dark-themed button."""
    font = ("Segoe UI", 9, "bold") if bold else ("Segoe UI", 9)
    return tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=hover,
        activeforeground=FG_PRIMARY,
        relief="flat",
        font=font,
        padx=padx,
        pady=pady,
        cursor="hand2",
    )
