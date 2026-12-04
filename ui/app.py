"""Main Tkinter desktop UI for rating Pixelsorter variations (Tier 0-3)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from PIL import Image, ImageTk

from .lightbox import LightboxDialog
from .manifest_store import (
    ImageGroup,
    ManifestStore,
    VariantMetadata,
    format_params_short,
    scan_image_groups,
)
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
    SPLIT_OPTIONS,
    TIER_COLORS,
    make_button,
)
from .thumbnails import ThumbnailCache, load_pil_thumbnail


class RatingApp:
    """Tkinter desktop UI for rating Pixelsorter variations (Tier 0-3) into manifest.jsonl."""

    def __init__(
        self,
        root: tk.Tk,
        sorted_dir: Path,
        original_dir: Path,
        manifest_path: Path,
    ) -> None:
        self.root = root
        self.sorted_dir = sorted_dir
        self.original_dir = original_dir
        self.manifest = ManifestStore(manifest_path)
        self.groups: list[ImageGroup] = scan_image_groups(sorted_dir)

        self.current_index: int = 0
        self.current_source_rel: str = ""
        self.current_original_path: Path | None = None
        self.current_variants: list[VariantMetadata] = []
        self.current_tiers: dict[int, int] = {}
        self.last_split: str = "train"
        self.has_unsaved_changes: bool = False

        self._executor = ThreadPoolExecutor(max_workers=4)
        self._thumb_cache = ThumbnailCache(max_items=72)
        self._render_token: int = 0
        self._resize_after_id: str | None = None
        self._photo_refs: dict[str, ImageTk.PhotoImage] = {}
        self._card_widgets: dict[str, dict[str, Any]] = {}

        self.split_var = tk.StringVar(value=self.last_split)
        self.jump_var = tk.StringVar()
        self.status_var = tk.StringVar(value="")
        self.only_unrated_var = tk.BooleanVar(value=False)

        self._configure_window()
        self._build_layout()
        self._bind_shortcuts()

        if not self.groups:
            messagebox.showwarning(
                "Keine Dateien gefunden",
                f"Im Ordner '{self.sorted_dir}' wurden keine '*_varNN.json' Dateien gefunden.",
            )
            return

        # Start at the first unrated image for seamless resuming
        first_unrated = self._find_next_unrated(start_index=0)
        self.current_index = first_unrated if first_unrated is not None else 0
        self.root.after(60, lambda: self._load_group(self.current_index))

    def _configure_window(self) -> None:
        self.root.title("Pixelsorter Tier Rating")
        self.root.configure(bg=BG_APP)
        self.root.minsize(1024, 680)
        try:
            self.root.state("zoomed")
        except tk.TclError:
            self.root.geometry("1440x880")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self) -> None:
        # --- Top Navigation & Status Bar ---
        top = tk.Frame(self.root, bg=BG_BAR, padx=14, pady=10)
        top.pack(fill="x")

        nav_left = tk.Frame(top, bg=BG_BAR)
        nav_left.pack(side="left")

        make_button(nav_left, "◀ Zurück", self.prev_group).pack(side="left")
        make_button(nav_left, "Weiter ▶", self.next_group).pack(side="left", padx=(6, 0))
        make_button(nav_left, "Nächstes offenes (N)", self.jump_next_unrated).pack(
            side="left", padx=(10, 0)
        )

        self.chk_only_unrated = tk.Checkbutton(
            nav_left,
            text="Nur unbewertete",
            variable=self.only_unrated_var,
            command=self._on_filter_toggled,
            bg=BG_BAR,
            fg=FG_PRIMARY,
            selectcolor=BG_IMAGE,
            activebackground=BG_BAR,
            activeforeground=FG_PRIMARY,
            font=("Segoe UI", 9),
            cursor="hand2",
            highlightthickness=0,
            bd=0,
        )
        self.chk_only_unrated.pack(side="left", padx=(10, 0))

        # Jump / search box
        jump_frame = tk.Frame(nav_left, bg=BG_BAR)
        jump_frame.pack(side="left", padx=(14, 0))
        tk.Label(jump_frame, text="Gehe zu:", bg=BG_BAR, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side="left", padx=(0, 4)
        )
        self.entry_jump = tk.Entry(
            jump_frame,
            textvariable=self.jump_var,
            width=14,
            bg=BG_IMAGE,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief="flat",
            font=("Segoe UI", 9),
        )
        self.entry_jump.pack(side="left", ipady=3)
        self.entry_jump.bind("<Return>", self._on_jump_submit)
        self.entry_jump.bind("<Escape>", lambda _e: self.root.focus_set())

        # Center title + saved badge
        center = tk.Frame(top, bg=BG_BAR)
        center.pack(side="left", fill="x", expand=True, padx=16)

        self.lbl_image_info = tk.Label(
            center,
            text="Lade…",
            bg=BG_BAR,
            fg=FG_PRIMARY,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        )
        self.lbl_image_info.pack(side="left")

        self.lbl_saved_badge = tk.Label(
            center,
            text="",
            bg=BG_BAR,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
        )
        self.lbl_saved_badge.pack(side="left", padx=(10, 0))

        # Right side: split selector + overall progress
        nav_right = tk.Frame(top, bg=BG_BAR)
        nav_right.pack(side="right")

        tk.Label(nav_right, text="Split:", bg=BG_BAR, fg=FG_MUTED, font=("Segoe UI", 9)).pack(
            side="left", padx=(0, 5)
        )
        self.combo_split = ttk.Combobox(
            nav_right,
            textvariable=self.split_var,
            values=SPLIT_OPTIONS,
            state="readonly",
            width=7,
        )
        self.combo_split.pack(side="left", padx=(0, 8))
        self.combo_split.bind("<<ComboboxSelected>>", lambda _e: self._on_split_changed())

        make_button(nav_right, "Split 85/15", self.apply_random_split).pack(
            side="left", padx=(0, 14)
        )

        self.lbl_progress = tk.Label(
            nav_right,
            text="",
            bg=BG_BAR,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_progress.pack(side="left")

        # --- Main Grid Area ---
        self.grid_frame = tk.Frame(self.root, bg=BG_APP, padx=12, pady=10)
        self.grid_frame.pack(fill="both", expand=True)
        self.grid_frame.bind("<Configure>", self._on_grid_resize)

        # --- Bottom Action Bar ---
        bottom = tk.Frame(self.root, bg=BG_BAR, padx=14, pady=10)
        bottom.pack(fill="x")

        left_actions = tk.Frame(bottom, bg=BG_BAR)
        left_actions.pack(side="left")

        make_button(left_actions, "Rest → Tier 0 (R)", self.fill_remaining_zero).pack(side="left")
        make_button(left_actions, "Auswahl leeren", self.clear_current_ratings).pack(
            side="left", padx=(8, 0)
        )

        self.lbl_status = tk.Label(
            bottom,
            textvariable=self.status_var,
            bg=BG_BAR,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        )
        self.lbl_status.pack(side="left", padx=18)

        right_actions = tk.Frame(bottom, bg=BG_BAR)
        right_actions.pack(side="right")

        make_button(
            right_actions,
            "Speichern (Ctrl+S)",
            lambda: self.save_current(advance=False),
            bg="#2b4c7e",
            hover="#365f9e",
        ).pack(side="left")

        make_button(
            right_actions,
            "Speichern & Weiter (Enter)",
            lambda: self.save_current(advance=True),
            bg="#15803d",
            hover="#16a34a",
            bold=True,
        ).pack(side="left", padx=(8, 0))

        # Subtle shortcut legend
        hint = tk.Label(
            self.root,
            text=(
                "←/→ = Speichern & Bild wechseln  |  "
                "Klick auf Bild = Großansicht (dort ←/→ = Bild, A/D = Variation, 0-3 = Tier)  |  "
                "R = Rest auf Tier 0  |  Enter = Speichern & Weiter  |  N = Nächstes offenes"
            ),
            bg=BG_APP,
            fg=FG_DIM,
            font=("Segoe UI", 8),
            pady=4,
        )
        hint.pack(fill="x")

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Button-1>", self._on_root_click, add="+")
        self.root.bind("<Left>", lambda e: self._guard_shortcut(e, self.prev_group))
        self.root.bind("<Right>", lambda e: self._guard_shortcut(e, self.next_group))
        self.root.bind("<Prior>", lambda e: self._guard_shortcut(e, self.prev_group))
        self.root.bind("<Next>", lambda e: self._guard_shortcut(e, self.next_group))
        self.root.bind("r", lambda e: self._guard_shortcut(e, self.fill_remaining_zero))
        self.root.bind("R", lambda e: self._guard_shortcut(e, self.fill_remaining_zero))
        self.root.bind("n", lambda e: self._guard_shortcut(e, self.jump_next_unrated))
        self.root.bind("N", lambda e: self._guard_shortcut(e, self.jump_next_unrated))
        self.root.bind(
            "<Control-s>",
            lambda e: self._guard_shortcut(e, lambda: self.save_current(advance=False)),
        )
        self.root.bind(
            "<Control-S>",
            lambda e: self._guard_shortcut(e, lambda: self.save_current(advance=False)),
        )
        self.root.bind(
            "<Return>",
            lambda e: self._guard_shortcut(e, lambda: self.save_current(advance=True)),
        )
        self.root.focus_set()

    def _on_root_click(self, event: tk.Event[tk.Misc]) -> None:
        if event.widget not in (self.entry_jump, self.combo_split):
            self.root.focus_set()

    def _guard_shortcut(self, _event: tk.Event[tk.Misc], callback: Any) -> str | None:
        if self.root.focus_get() is self.entry_jump:
            return None
        callback()
        return "break"

    def _on_split_changed(self) -> None:
        self.last_split = self.split_var.get()
        self.has_unsaved_changes = True
        self._update_header_badges()
        self.root.focus_set()

    def apply_random_split(self) -> None:
        if self.current_variants and self.has_unsaved_changes:
            self.save_current(advance=False, silent=True)

        total = self.manifest.count
        if total == 0:
            messagebox.showinfo(
                "Keine Einträge",
                "Es sind noch keine bewerteten Bilder im Manifest gespeichert.",
                parent=self.root,
            )
            return

        answer = messagebox.askyesno(
            "85/15 Split anwenden",
            f"Alle {total} gespeicherten Bilder zufällig 85/15 in 'train' und 'val' aufteilen?\n\n"
            "Bestehende Split-Zuordnungen werden dabei überschrieben.",
            parent=self.root,
        )
        if not answer:
            return

        train_count, val_count = self.manifest.random_split(
            train_ratio=0.85, train_label="train", val_label="val"
        )
        existing = self.manifest.get(self.current_source_rel)
        if existing:
            self.split_var.set(str(existing.get("split", self.last_split)))
        self.has_unsaved_changes = False
        self._update_header_badges()
        msg = f"85/15 Split gespeichert: {train_count} train / {val_count} val."
        self.status_var.set(msg)
        messagebox.showinfo("85/15 Split abgeschlossen", msg, parent=self.root)
        self.root.focus_set()

    def _is_group_unrated(self, index: int) -> bool:
        return not self.manifest.has_stem(self.groups[index].stem)

    def _visible_indices(self) -> list[int]:
        if not self.only_unrated_var.get():
            return list(range(len(self.groups)))
        return [i for i in range(len(self.groups)) if self._is_group_unrated(i)]

    def _find_adjacent_visible(self, delta: int) -> int | None:
        total = len(self.groups)
        if total == 0:
            return None
        if not self.only_unrated_var.get():
            return (self.current_index + delta) % total
        for step in range(1, total + 1):
            idx = (self.current_index + delta * step) % total
            if self._is_group_unrated(idx):
                return idx
        return None

    def _on_filter_toggled(self) -> None:
        self.root.focus_set()
        if not self.groups:
            return

        if self.only_unrated_var.get():
            if self.current_variants and self._is_group_unrated(self.current_index):
                self._update_header_badges()
                self._prefetch_next_group()
                self.status_var.set("Filter aktiv: Nur unbewertete Bilder.")
                return

            saved_msg = ""
            if self.current_variants and self.has_unsaved_changes:
                saved_msg = self.save_current(advance=False, silent=True) or ""

            nxt = self._find_next_unrated(self.current_index)
            if nxt is None:
                msg = (
                    f"{saved_msg} — alle Bilder sind bereits bewertet!"
                    if saved_msg
                    else "Alle Bilder sind bereits bewertet!"
                )
                self._show_empty_filtered_state(status_msg=msg)
                return

            self.current_index = nxt
            status = (
                f"{saved_msg} · Filter aktiv: Nur unbewertete Bilder."
                if saved_msg
                else "Filter aktiv: Nur unbewertete Bilder."
            )
            self._load_group(nxt, status_msg=status)
        else:
            if not self.current_variants:
                self.current_index = max(0, min(self.current_index, len(self.groups) - 1))
                self._load_group(self.current_index, status_msg="Filter deaktiviert: Alle Bilder.")
            else:
                self._update_header_badges()
                self._prefetch_next_group()
                self.status_var.set("Filter deaktiviert: Alle Bilder.")

    def _disable_filter(self) -> None:
        if self.only_unrated_var.get():
            self.only_unrated_var.set(False)
            self._on_filter_toggled()

    def _show_empty_filtered_state(self, status_msg: str = "") -> None:
        self._render_token += 1
        self.current_source_rel = ""
        self.current_original_path = None
        self.current_variants = []
        self.current_tiers = {}
        self.has_unsaved_changes = False

        for child in self.grid_frame.winfo_children():
            child.destroy()
        self._card_widgets.clear()
        self._photo_refs.clear()

        self.grid_frame.rowconfigure(0, weight=1, uniform="")
        self.grid_frame.columnconfigure(0, weight=1, uniform="")

        empty = tk.Frame(self.grid_frame, bg=BG_APP)
        empty.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(
            empty,
            text="Alle Bilder sind bereits bewertet.",
            bg=BG_APP,
            fg=FG_PRIMARY,
            font=("Segoe UI", 14, "bold"),
        ).pack(pady=(0, 8))

        tk.Label(
            empty,
            text="Deaktiviere den Filter 'Nur unbewertete', um alle Bilder anzuzeigen.",
            bg=BG_APP,
            fg=FG_MUTED,
            font=("Segoe UI", 10),
        ).pack(pady=(0, 14))

        make_button(empty, "Alle Bilder anzeigen", self._disable_filter).pack()

        self._update_header_badges()
        self.status_var.set(status_msg)

    def _on_jump_submit(self, _event: tk.Event[tk.Misc]) -> str:
        query = self.jump_var.get().strip()
        self.root.focus_set()
        if not query or not self.groups:
            return "break"

        visible = self._visible_indices()
        if not visible:
            self.status_var.set("Keine unbewerteten Bilder vorhanden.")
            return "break"

        if query.isdigit():
            pos = max(1, min(len(visible), int(query))) - 1
            self._switch_to(visible[pos])
            return "break"

        lower_q = query.lower()
        try:
            start_pos = visible.index(self.current_index)
        except ValueError:
            start_pos = -1

        for offset in range(1, len(visible) + 1):
            idx = visible[(start_pos + offset) % len(visible)]
            if lower_q in self.groups[idx].stem.lower():
                self._switch_to(idx)
                return "break"

        if self.only_unrated_var.get():
            self.status_var.set(f"Kein unbewertetes Bild passend zu '{query}' gefunden.")
        else:
            self.status_var.set(f"Kein Bild passend zu '{query}' gefunden.")
        return "break"

    def _find_next_unrated(self, start_index: int) -> int | None:
        total = len(self.groups)
        for offset in range(total):
            idx = (start_index + offset) % total
            if not self.manifest.has_stem(self.groups[idx].stem):
                return idx
        return None

    def jump_next_unrated(self) -> None:
        if not self.groups:
            return
        saved_msg = self._auto_save_on_leave()
        nxt = self._find_next_unrated((self.current_index + 1) % len(self.groups))
        if nxt is None:
            if self.only_unrated_var.get():
                self._show_empty_filtered_state("Alle Bilder sind bereits im Manifest gespeichert!")
            else:
                self._update_header_badges()
                self.status_var.set("Alle Bilder sind bereits im Manifest gespeichert!")
            return
        self.current_index = nxt
        self._load_group(nxt, status_msg=saved_msg or "")

    def prev_group(self) -> None:
        self._step_group(-1)

    def next_group(self) -> None:
        self._step_group(1)

    def _step_group(self, delta: int) -> None:
        if not self.groups:
            return
        saved_msg = self._auto_save_on_leave()
        target = self._find_adjacent_visible(delta)
        if target is None:
            msg = (
                f"{saved_msg} — alle Bilder sind bewertet!"
                if saved_msg
                else "Alle Bilder sind bereits bewertet!"
            )
            self._show_empty_filtered_state(status_msg=msg)
            return
        if target == self.current_index and self.current_variants:
            if saved_msg:
                self._update_header_badges()
                self.status_var.set(saved_msg)
            return
        self.current_index = target
        self._load_group(target, status_msg=saved_msg or "")

    def _auto_save_on_leave(self) -> str | None:
        if not self.current_variants:
            return None
        already_saved = self.manifest.get(self.current_source_rel) is not None
        all_rated = all(v.variation_index in self.current_tiers for v in self.current_variants)
        if already_saved and not self.has_unsaved_changes and all_rated:
            return None
        return self.save_current(advance=False, silent=True)

    def _switch_to(self, target_index: int) -> None:
        if target_index == self.current_index and self.current_variants:
            return
        saved_msg = self._auto_save_on_leave()
        self.current_index = target_index
        self._load_group(target_index, status_msg=saved_msg or "")

    def _load_group(self, index: int, status_msg: str = "") -> None:
        group = self.groups[index]
        source_rel, orig_path, variants = group.load(self.sorted_dir, self.original_dir)
        self.current_source_rel = source_rel
        self.current_original_path = orig_path
        self.current_variants = variants
        self.current_tiers = {}
        self.has_unsaved_changes = False

        existing = self.manifest.get(source_rel)
        if existing:
            self.split_var.set(str(existing.get("split", self.last_split)))
            for var_entry in existing.get("variants", []):
                try:
                    v_idx = int(var_entry["variationIndex"])
                    tier = int(var_entry["tier"])
                    if tier in (0, 1, 2, 3):
                        self.current_tiers[v_idx] = tier
                except (KeyError, TypeError, ValueError):
                    continue
        else:
            self.split_var.set(self.last_split)

        self._update_header_badges()
        self.status_var.set(status_msg)
        self._rebuild_grid_cards()
        self._schedule_image_renders()
        self._prefetch_next_group()

    def _update_header_badges(self) -> None:
        total = len(self.groups)
        img_name = Path(self.current_source_rel).name if self.current_source_rel else ""
        self.lbl_progress.configure(text=f"Gespeichert: {self.manifest.count} / {total}")

        if not self.current_variants:
            self.lbl_image_info.configure(text="Keine unbewerteten Bilder")
            self.lbl_saved_badge.configure(text="Alle bewertet", bg="#14532d", fg="#bbf7d0")
            return

        if self.only_unrated_var.get():
            visible = self._visible_indices()
            if self.current_index in visible:
                pos = visible.index(self.current_index) + 1
                self.lbl_image_info.configure(text=f"Offen {pos} / {len(visible)}   —   {img_name}")
            else:
                self.lbl_image_info.configure(
                    text=f"Offen ({len(visible)} übrig)   —   {img_name}"
                )
        else:
            self.lbl_image_info.configure(
                text=f"Bild {self.current_index + 1} / {total}   —   {img_name}"
            )

        is_saved = self.manifest.get(self.current_source_rel) is not None
        if is_saved and not self.has_unsaved_changes:
            self.lbl_saved_badge.configure(text="Gespeichert", bg="#14532d", fg="#bbf7d0")
        elif is_saved and self.has_unsaved_changes:
            self.lbl_saved_badge.configure(
                text="Geändert (ungespeichert)", bg="#78350f", fg="#fde68a"
            )
        else:
            rated_count = len(self.current_tiers)
            total_vars = len(self.current_variants)
            self.lbl_saved_badge.configure(
                text=f"Offen ({rated_count}/{total_vars} bewertet)",
                bg=BG_BTN,
                fg=FG_MUTED,
            )

    def _grid_dimensions(self) -> tuple[int, int]:
        total_cards = 1 + len(self.current_variants)
        cols = 4 if total_cards > 4 else max(2, total_cards)
        rows = (total_cards + cols - 1) // cols
        return rows, cols

    def _card_image_target_size(self) -> tuple[int, int]:
        rows, cols = self._grid_dimensions()
        grid_w = max(800, self.grid_frame.winfo_width() - 24)
        grid_h = max(480, self.grid_frame.winfo_height() - 20)
        card_w = (grid_w // cols) - 20
        card_h = (grid_h // rows) - 108  # Reserve room for card header, params line, and tier buttons
        return max(120, card_w), max(100, card_h)

    def _rebuild_grid_cards(self) -> None:
        for child in self.grid_frame.winfo_children():
            child.destroy()
        self._card_widgets.clear()
        self._photo_refs.clear()

        rows, cols = self._grid_dimensions()
        for r in range(rows):
            self.grid_frame.rowconfigure(r, weight=1, uniform="row")
        for c in range(cols):
            self.grid_frame.columnconfigure(c, weight=1, uniform="col")

        self._create_original_card(row=0, col=0)

        for idx, var in enumerate(self.current_variants, start=1):
            r, c = divmod(idx, cols)
            self._create_variant_card(var, row=r, col=c, lightbox_idx=idx)

    def _create_original_card(self, row: int, col: int) -> None:
        card = tk.Frame(
            self.grid_frame,
            bg=BG_CARD,
            highlightthickness=2,
            highlightbackground="#475569",
            padx=6,
            pady=6,
        )
        card.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, weight=1)

        header = tk.Frame(card, bg=BG_CARD)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        tk.Label(
            header,
            text="ORIGINAL",
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=1,
        ).pack(side="left")
        orig_name = Path(self.current_source_rel).name
        tk.Label(
            header, text=orig_name, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8), anchor="e"
        ).pack(side="right", fill="x", expand=True, padx=(6, 0))

        img_lbl = tk.Label(card, bg=BG_IMAGE, fg=FG_MUTED, text="Lade…", cursor="hand2")
        img_lbl.grid(row=1, column=0, sticky="nsew")
        img_lbl.bind("<Button-1>", lambda _e: self._open_lightbox(0))

        tk.Label(
            card,
            text="Klick zum Vergrößern",
            bg=BG_CARD,
            fg=FG_DIM,
            font=("Segoe UI", 8),
            pady=4,
        ).grid(row=2, column=0, sticky="ew")

        self._card_widgets["original"] = {
            "card": card,
            "img_lbl": img_lbl,
            "path": self.current_original_path,
        }

    def _create_variant_card(
        self, var: VariantMetadata, row: int, col: int, lightbox_idx: int
    ) -> None:
        key = f"var_{var.variation_index}"
        card = tk.Frame(
            self.grid_frame,
            bg=BG_CARD,
            highlightthickness=2,
            highlightbackground=BORDER_DEFAULT,
            padx=6,
            pady=6,
        )
        card.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, weight=1)

        header = tk.Frame(card, bg=BG_CARD)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        tk.Label(
            header,
            text=f"var{var.variation_index:02d}",
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

        badge = tk.Label(
            header,
            text="Unbewertet",
            bg=BG_BTN,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=1,
        )
        badge.pack(side="right")

        img_lbl = tk.Label(card, bg=BG_IMAGE, fg=FG_MUTED, text="Lade…", cursor="hand2")
        img_lbl.grid(row=1, column=0, sticky="nsew")
        img_lbl.bind("<Button-1>", lambda _e, i=lightbox_idx: self._open_lightbox(i))

        summary = format_params_short(var.params)
        tk.Label(
            card,
            text=summary,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        ).grid(row=2, column=0, sticky="ew", pady=(4, 4))

        btn_row = tk.Frame(card, bg=BG_CARD)
        btn_row.grid(row=3, column=0, sticky="ew")
        for c_idx in range(4):
            btn_row.columnconfigure(c_idx, weight=1)

        tier_buttons: dict[int, tk.Button] = {}
        for tier in (0, 1, 2, 3):
            btn = tk.Button(
                btn_row,
                text=str(tier),
                command=lambda v_idx=var.variation_index, t=tier: self.set_variant_tier(v_idx, t),
                bg=BG_BTN,
                fg=FG_PRIMARY,
                activebackground=BG_BTN_HOVER,
                activeforeground=FG_PRIMARY,
                relief="flat",
                font=("Segoe UI", 9, "bold"),
                pady=4,
                cursor="hand2",
            )
            btn.grid(row=0, column=tier, sticky="ew", padx=2)
            tier_buttons[tier] = btn

        self._card_widgets[key] = {
            "card": card,
            "img_lbl": img_lbl,
            "badge": badge,
            "buttons": tier_buttons,
            "path": var.image_path,
        }
        self._refresh_variant_card_style(var.variation_index)

    def _refresh_variant_card_style(self, variation_index: int) -> None:
        widget_info = self._card_widgets.get(f"var_{variation_index}")
        if not widget_info:
            return
        selected = self.current_tiers.get(variation_index)
        card: tk.Frame = widget_info["card"]
        badge: tk.Label = widget_info["badge"]
        buttons: dict[int, tk.Button] = widget_info["buttons"]

        if selected is None:
            card.configure(highlightbackground=BORDER_DEFAULT)
            badge.configure(text="Unbewertet", bg=BG_BTN, fg=FG_MUTED)
        else:
            bg, fg = TIER_COLORS[selected]
            card.configure(highlightbackground=bg)
            badge.configure(text=f"Tier {selected}", bg=bg, fg=fg)

        for tier, btn in buttons.items():
            if selected == tier:
                bg, fg = TIER_COLORS[tier]
                btn.configure(bg=bg, fg=fg, activebackground=bg, activeforeground=fg)
            else:
                btn.configure(
                    bg=BG_BTN,
                    fg=FG_PRIMARY,
                    activebackground=BG_BTN_HOVER,
                    activeforeground=FG_PRIMARY,
                )

    def set_variant_tier(self, variation_index: int, tier: int) -> None:
        self.current_tiers[variation_index] = tier
        self.has_unsaved_changes = True
        self._refresh_variant_card_style(variation_index)
        self._update_header_badges()

    def fill_remaining_zero(self) -> None:
        changed = False
        for var in self.current_variants:
            if var.variation_index not in self.current_tiers:
                self.current_tiers[var.variation_index] = 0
                self._refresh_variant_card_style(var.variation_index)
                changed = True
        if changed:
            self.has_unsaved_changes = True
            self._update_header_badges()
            self.status_var.set("Alle unbewerteten Variationen auf Tier 0 gesetzt.")

    def clear_current_ratings(self) -> None:
        if not self.current_tiers:
            return
        self.current_tiers.clear()
        self.has_unsaved_changes = True
        for var in self.current_variants:
            self._refresh_variant_card_style(var.variation_index)
        self._update_header_badges()
        self.status_var.set("Bewertungen für dieses Bild zurückgesetzt.")

    def save_current(self, advance: bool = False, silent: bool = False) -> str | None:
        if not self.current_variants:
            return None

        for var in self.current_variants:
            if var.variation_index not in self.current_tiers:
                self.current_tiers[var.variation_index] = 0
                if not silent:
                    self._refresh_variant_card_style(var.variation_index)

        split = self.split_var.get() or "train"
        self.last_split = split
        self.manifest.upsert(
            source_image=self.current_source_rel,
            split=split,
            variants=self.current_variants,
            tiers=self.current_tiers,
        )
        self.has_unsaved_changes = False
        msg = f"Gespeichert: {Path(self.current_source_rel).name}"
        if not silent:
            self._update_header_badges()
            self.status_var.set(msg)

        if advance:
            if self.only_unrated_var.get():
                nxt = self._find_next_unrated((self.current_index + 1) % len(self.groups))
                if nxt is not None:
                    self.current_index = nxt
                    self._load_group(self.current_index, status_msg=msg)
                else:
                    self._show_empty_filtered_state(status_msg=f"{msg} — alle Bilder sind bewertet!")
            elif self.current_index + 1 < len(self.groups):
                self.current_index += 1
                self._load_group(self.current_index, status_msg=msg)
            else:
                self.status_var.set(f"{msg} — letztes Bild erreicht!")
        return msg

    def build_lightbox_items(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [
            {
                "title": f"Original — {Path(self.current_source_rel).name}",
                "path": self.current_original_path,
                "variation_index": None,
                "params": None,
            }
        ]
        for var in self.current_variants:
            items.append(
                {
                    "title": f"var{var.variation_index:02d} — {var.image_path.name}",
                    "path": var.image_path,
                    "variation_index": var.variation_index,
                    "params": var.params,
                }
            )
        return items

    def _open_lightbox(self, start_index: int) -> None:
        LightboxDialog(self, self.build_lightbox_items(), start_index)

    def _on_grid_resize(self, _event: tk.Event[tk.Misc]) -> None:
        if not self._card_widgets:
            return
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(140, self._schedule_image_renders)

    def _schedule_image_renders(self) -> None:
        self._resize_after_id = None
        self._render_token += 1
        token = self._render_token
        target_w, target_h = self._card_image_target_size()

        for key, info in self._card_widgets.items():
            img_path: Path | None = info["path"]
            img_lbl: tk.Label = info["img_lbl"]
            if img_path is None or not img_path.exists():
                img_lbl.configure(image="", text="Datei nicht gefunden")
                continue

            cache_key = (img_path, target_w, target_h)
            cached = self._thumb_cache.get(cache_key)
            if cached is not None:
                self._apply_thumbnail(token, key, cached)
                continue

            self._executor.submit(
                self._load_thumbnail_worker, token, key, img_path, target_w, target_h
            )

    def _load_thumbnail_worker(
        self, token: int, key: str, path: Path, target_w: int, target_h: int
    ) -> None:
        try:
            pil_img = load_pil_thumbnail(path, target_w, target_h)
            self._thumb_cache.put((path, target_w, target_h), pil_img)
            self.root.after(0, lambda: self._apply_thumbnail(token, key, pil_img))
        except Exception as exc:
            err_text = f"Fehler:\n{exc}"
            self.root.after(0, lambda: self._apply_error(token, key, err_text))

    def _apply_thumbnail(self, token: int, key: str, pil_img: Image.Image) -> None:
        if token != self._render_token:
            return
        info = self._card_widgets.get(key)
        if not info:
            return
        photo = ImageTk.PhotoImage(pil_img)
        self._photo_refs[key] = photo
        info["img_lbl"].configure(image=photo, text="")

    def _apply_error(self, token: int, key: str, text: str) -> None:
        if token != self._render_token:
            return
        info = self._card_widgets.get(key)
        if not info:
            return
        info["img_lbl"].configure(image="", text=text)

    def _prefetch_next_group(self) -> None:
        if len(self.groups) <= 1:
            return
        next_idx = self._find_adjacent_visible(1)
        if next_idx is None or next_idx == self.current_index:
            return
        target_w, target_h = self._card_image_target_size()

        def worker() -> None:
            try:
                _, orig_path, variants = self.groups[next_idx].load(
                    self.sorted_dir, self.original_dir
                )
                paths: list[Path] = []
                if orig_path is not None and orig_path.exists():
                    paths.append(orig_path)
                paths.extend(v.image_path for v in variants if v.image_path.exists())
                for path in paths:
                    cache_key = (path, target_w, target_h)
                    if self._thumb_cache.get(cache_key) is None:
                        self._thumb_cache.put(cache_key, load_pil_thumbnail(path, target_w, target_h))
            except Exception:
                pass

        self._executor.submit(worker)

    def _on_close(self) -> None:
        if self.current_variants and self.has_unsaved_changes:
            self.save_current(advance=False, silent=True)
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()
