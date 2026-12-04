"""Full-size image preview modal with keyboard navigation and direct tier rating."""

from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from typing import TYPE_CHECKING, Any

from PIL import ImageTk

from .theme import (
    BG_APP,
    BG_BAR,
    BG_BTN,
    BG_BTN_HOVER,
    BG_CARD,
    BG_IMAGE,
    BORDER_DEFAULT,
    FG_DIM,
    FG_MUTED,
    FG_PRIMARY,
    TIER_COLORS,
    make_button,
)
from .thumbnails import load_pil_thumbnail

if TYPE_CHECKING:
    from .app import RatingApp


class LightboxDialog(tk.Toplevel):
    """Full-size image preview modal with keyboard navigation and direct tier rating."""

    def __init__(
        self,
        parent: RatingApp,
        items: list[dict[str, Any]],
        start_index: int,
    ) -> None:
        super().__init__(parent.root)
        self.app = parent
        self.items = items
        self.current_pos = start_index
        self._photo: ImageTk.PhotoImage | None = None
        self._tier_buttons: dict[int, tk.Button] = {}
        self._resize_after_id: str | None = None

        self.title("Vorschau")
        self.configure(bg=BG_APP)
        self.transient(parent.root)
        self.grab_set()

        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        win_w = min(int(screen_w * 0.9), 1500)
        win_h = min(int(screen_h * 0.9), 960)
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")

        self._build_ui()
        self._bind_keys()
        self.update_idletasks()
        self.focus_set()
        self._render_current()

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg=BG_BAR, padx=12, pady=8)
        top.pack(fill="x")

        self.lbl_title = tk.Label(
            top, text="", bg=BG_BAR, fg=FG_PRIMARY, font=("Segoe UI", 12, "bold")
        )
        self.lbl_title.pack(side="left")

        make_button(top, "Schließen (Esc)", self.destroy, padx=10, pady=4).pack(side="right")

        body = tk.Frame(self, bg=BG_APP)
        body.pack(fill="both", expand=True, padx=12, pady=10)
        body.columnconfigure(0, weight=4)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self.image_container = tk.Frame(
            body, bg=BG_IMAGE, highlightthickness=1, highlightbackground=BORDER_DEFAULT
        )
        self.image_container.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.image_container.bind("<Configure>", self._on_resize)

        self.lbl_image = tk.Label(self.image_container, bg=BG_IMAGE, fg=FG_MUTED, text="Lade…")
        self.lbl_image.pack(fill="both", expand=True)

        side = tk.Frame(
            body,
            bg=BG_CARD,
            padx=10,
            pady=10,
            highlightthickness=1,
            highlightbackground=BORDER_DEFAULT,
        )
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(1, weight=1)
        side.columnconfigure(0, weight=1)

        tk.Label(
            side, text="Parameter (JSON)", bg=BG_CARD, fg=FG_PRIMARY, font=("Segoe UI", 10, "bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.txt_params = tk.Text(
            side,
            bg=BG_IMAGE,
            fg=FG_PRIMARY,
            font=("Consolas", 9),
            relief="flat",
            wrap="word",
            width=32,
            state="disabled",
            padx=8,
            pady=8,
        )
        self.txt_params.grid(row=1, column=0, sticky="nsew")

        bottom = tk.Frame(self, bg=BG_BAR, padx=12, pady=10)
        bottom.pack(fill="x")

        make_button(
            bottom, "◀ Vorheriges Bild (←)", lambda: self._step_image(-1), padx=10, pady=6
        ).pack(side="left")
        make_button(
            bottom, "Nächstes Bild (→) ▶", lambda: self._step_image(1), padx=10, pady=6
        ).pack(side="left", padx=(6, 0))
        make_button(
            bottom, "◀ Variation (A)", lambda: self._step_variant(-1), fg=FG_MUTED, padx=10, pady=6
        ).pack(side="left", padx=(16, 0))
        make_button(
            bottom, "Variation (D) ▶", lambda: self._step_variant(1), fg=FG_MUTED, padx=10, pady=6
        ).pack(side="left", padx=(6, 0))

        self.tier_frame = tk.Frame(bottom, bg=BG_BAR)
        self.tier_frame.pack(side="right")

        tk.Label(
            self.tier_frame,
            text="Tier:",
            bg=BG_BAR,
            fg=FG_MUTED,
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left", padx=(0, 8))

        for tier in (0, 1, 2, 3):
            btn = tk.Button(
                self.tier_frame,
                text=f"Tier {tier}",
                command=lambda t=tier: self._set_tier(t),
                bg=BG_BTN,
                fg=FG_PRIMARY,
                relief="flat",
                font=("Segoe UI", 10, "bold"),
                padx=14,
                pady=6,
                cursor="hand2",
            )
            btn.pack(side="left", padx=3)
            self._tier_buttons[tier] = btn

    def _bind_keys(self) -> None:
        self.bind("<Escape>", lambda _e: self.destroy())
        self.bind("<Left>", lambda _e: self._step_image(-1))
        self.bind("<Right>", lambda _e: self._step_image(1))
        self.bind("a", lambda _e: self._step_variant(-1))
        self.bind("A", lambda _e: self._step_variant(-1))
        self.bind("d", lambda _e: self._step_variant(1))
        self.bind("D", lambda _e: self._step_variant(1))
        for tier in (0, 1, 2, 3):
            self.bind(str(tier), lambda _e, t=tier: self._set_tier(t))

    def _on_resize(self, _event: tk.Event[tk.Misc]) -> None:
        if self._resize_after_id is not None:
            self.after_cancel(self._resize_after_id)
        self._resize_after_id = self.after(100, self._render_current)

    def _step_variant(self, delta: int) -> None:
        self.current_pos = (self.current_pos + delta) % len(self.items)
        self._render_current()

    def _step_image(self, delta: int) -> None:
        if delta < 0:
            self.app.prev_group()
        else:
            self.app.next_group()
        if not self.app.current_variants:
            self.destroy()
            return
        self.items = self.app.build_lightbox_items()
        self.current_pos = min(self.current_pos, len(self.items) - 1)
        self._render_current()

    def _set_tier(self, tier: int) -> None:
        item = self.items[self.current_pos]
        var_idx = item.get("variation_index")
        if var_idx is None:
            return
        self.app.set_variant_tier(var_idx, tier)
        self._refresh_tier_buttons()

    def _refresh_tier_buttons(self) -> None:
        item = self.items[self.current_pos]
        var_idx = item.get("variation_index")
        if var_idx is None:
            for btn in self._tier_buttons.values():
                btn.configure(state="disabled", bg=BG_BAR, fg=FG_DIM)
            return

        selected = self.app.current_tiers.get(var_idx)
        for tier, btn in self._tier_buttons.items():
            if selected == tier:
                bg, fg = TIER_COLORS[tier]
                btn.configure(state="normal", bg=bg, fg=fg, activebackground=bg, activeforeground=fg)
            else:
                btn.configure(
                    state="normal",
                    bg=BG_BTN,
                    fg=FG_PRIMARY,
                    activebackground=BG_BTN_HOVER,
                    activeforeground=FG_PRIMARY,
                )

    def _render_current(self) -> None:
        self._resize_after_id = None
        item = self.items[self.current_pos]
        self.lbl_title.configure(
            text=f"{item['title']}   ({self.current_pos + 1} / {len(self.items)})"
        )

        params = item.get("params")
        self.txt_params.configure(state="normal")
        self.txt_params.delete("1.0", "end")
        if params is not None:
            self.txt_params.insert("1.0", json.dumps(params, indent=2, ensure_ascii=False))
        else:
            self.txt_params.insert("1.0", f"Originalbild:\n{item.get('path', 'Nicht gefunden')}")
        self.txt_params.configure(state="disabled")

        self._refresh_tier_buttons()

        img_path: Path | None = item.get("path")
        if img_path is None or not img_path.exists():
            self._photo = None
            self.lbl_image.configure(image="", text="Bilddatei nicht gefunden")
            return

        max_w = max(200, self.image_container.winfo_width() - 16)
        max_h = max(200, self.image_container.winfo_height() - 16)
        try:
            pil_img = load_pil_thumbnail(img_path, max_w, max_h)
            self._photo = ImageTk.PhotoImage(pil_img)
            self.lbl_image.configure(image=self._photo, text="")
        except Exception as exc:
            self._photo = None
            self.lbl_image.configure(image="", text=f"Fehler beim Laden:\n{exc}")
