"""
Face Image Sorter — Desktop GUI
================================
A four-stage workflow built with CustomTkinter:

  1. Scan     – Select a folder, detect faces, cache embeddings.
  2. Cluster  – Group faces using HDBSCAN / DBSCAN.
  3. Review   – Preview representative faces, rename clusters, merge.
  4. Sort     – Copy / Hardlink / Move images into labelled folders.
"""

import cv2
import os
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

try:
    import customtkinter as ctk
except ImportError:
    print(
        "customtkinter is required.\n"
        "Install it with:  pip install customtkinter"
    )
    sys.exit(1)

from PIL import Image, ImageTk

from db import FaceDatabase
from scanner import Scanner
from clusterer import cluster_faces, HDBSCAN_AVAILABLE
from organizer import organize_files, organize_family_archive, preview_family_archive


# ---------------------------------------------------------------------------
# Colour palette & constants
# ---------------------------------------------------------------------------

BG_DARK   = "#0f0f14"
BG_CARD   = "#1a1a24"
BG_HOVER  = "#252535"
ACCENT    = "#7c5cfc"
ACCENT2   = "#a78bfa"
TEXT      = "#e4e4ec"
TEXT_DIM  = "#8888a0"
SUCCESS   = "#34d399"
WARNING   = "#fbbf24"
DANGER    = "#f87171"

THUMB_SIZE = (72, 72)
STAGES     = ["① Scan", "② Cluster", "③ Review", "④ Sort"]


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class FaceSorterApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Face Image Sorter")
        self.geometry("1100x720")
        self.minsize(900, 600)

        # State
        self.db: FaceDatabase | None = None
        self.scanner: Scanner | None = None
        self.source_dir: str = ""
        self.output_dir: str = ""
        self.current_stage = 0
        self._worker_thread: threading.Thread | None = None
        self._cancel_cluster_event = threading.Event()
        self._cancel_sort_event = threading.Event()
        self._cluster_name_entries: dict[int, ctk.CTkEntry] = {}
        self._cluster_thumb_images: list = []  # prevent GC

        self._build_ui()

    # ==================================================================
    # UI Construction
    # ==================================================================

    def _build_ui(self):
        # ---- Sidebar ----
        self.sidebar = ctk.CTkFrame(self, width=180, corner_radius=0,
                                     fg_color=BG_CARD)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        title_lbl = ctk.CTkLabel(
            self.sidebar, text="🧑 Face Sorter",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=ACCENT2,
        )
        title_lbl.pack(pady=(24, 8), padx=12)

        subtitle = ctk.CTkLabel(
            self.sidebar, text="100 % local & private",
            font=ctk.CTkFont(size=11), text_color=TEXT_DIM,
        )
        subtitle.pack(pady=(0, 20), padx=12)

        self.stage_btns: list[ctk.CTkButton] = []
        for i, label in enumerate(STAGES):
            btn = ctk.CTkButton(
                self.sidebar, text=label, anchor="w",
                font=ctk.CTkFont(size=13),
                fg_color="transparent", hover_color=BG_HOVER,
                text_color=TEXT_DIM, height=38,
                command=lambda idx=i: self._go_to_stage(idx),
            )
            btn.pack(fill="x", padx=8, pady=2)
            self.stage_btns.append(btn)

        # ---- Main area ----
        self.main = ctk.CTkFrame(self, fg_color=BG_DARK, corner_radius=0)
        self.main.pack(side="left", fill="both", expand=True)

        # Content area (top)
        self.content = ctk.CTkFrame(self.main, fg_color=BG_DARK)
        self.content.pack(fill="both", expand=True, padx=16, pady=(16, 4))

        # Log area (bottom)
        log_frame = ctk.CTkFrame(self.main, fg_color=BG_CARD,
                                  corner_radius=10, height=180)
        log_frame.pack(fill="x", padx=16, pady=(4, 16))
        log_frame.pack_propagate(False)

        log_header = ctk.CTkLabel(log_frame, text="Activity Log",
                                   font=ctk.CTkFont(size=12, weight="bold"),
                                   text_color=TEXT_DIM)
        log_header.pack(anchor="w", padx=12, pady=(8, 2))

        self.log_box = ctk.CTkTextbox(
            log_frame, font=ctk.CTkFont(family="Consolas", size=11),
            fg_color=BG_DARK, text_color=TEXT_DIM,
            activate_scrollbars=True, wrap="word",
        )
        self.log_box.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Progress bar
        self.progress = ctk.CTkProgressBar(
            self.main, progress_color=ACCENT, fg_color=BG_CARD, height=4
        )
        self.progress.pack(fill="x", padx=16, pady=(0, 2))
        self.progress.set(0)

        # Build stage frames
        self.stage_frames: list[ctk.CTkFrame] = []
        self._build_stage_scan()
        self._build_stage_cluster()
        self._build_stage_review()
        self._build_stage_sort()

        self._go_to_stage(0)

    # ------------------------------------------------------------------
    # Stage 1: Scan
    # ------------------------------------------------------------------

    def _build_stage_scan(self):
        f = ctk.CTkFrame(self.content, fg_color="transparent")
        self.stage_frames.append(f)

        header = ctk.CTkLabel(f, text="Step 1 — Scan & Detect Faces",
                               font=ctk.CTkFont(size=20, weight="bold"),
                               text_color=TEXT)
        header.pack(anchor="w", pady=(0, 4))

        desc = ctk.CTkLabel(
            f, text="Select a folder of photos.  The scanner will detect every face "
                    "and cache the embeddings for instant re-clustering later.",
            font=ctk.CTkFont(size=12), text_color=TEXT_DIM, wraplength=700,
            justify="left",
        )
        desc.pack(anchor="w", pady=(0, 16))

        # Folder picker
        row = ctk.CTkFrame(f, fg_color="transparent")
        row.pack(fill="x", pady=4)

        self.source_var = ctk.StringVar()
        entry = ctk.CTkEntry(row, textvariable=self.source_var,
                              placeholder_text="Source folder…", height=36)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        browse_btn = ctk.CTkButton(
            row, text="Browse", width=90, height=36,
            fg_color=ACCENT, hover_color=ACCENT2,
            command=self._browse_source,
        )
        browse_btn.pack(side="left")

        # Buttons
        btn_row = ctk.CTkFrame(f, fg_color="transparent")
        btn_row.pack(fill="x", pady=(16, 0))

        self.scan_btn = ctk.CTkButton(
            btn_row, text="▶  Start Scan", height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT2,
            command=self._start_scan,
        )
        self.scan_btn.pack(side="left", padx=(0, 8))

        self.cancel_scan_btn = ctk.CTkButton(
            btn_row, text="✕  Cancel", height=42,
            font=ctk.CTkFont(size=14),
            fg_color=DANGER, hover_color="#ef4444",
            command=self._cancel_scan, state="disabled",
        )
        self.cancel_scan_btn.pack(side="left")

    # ------------------------------------------------------------------
    # Stage 2: Cluster
    # ------------------------------------------------------------------

    def _build_stage_cluster(self):
        f = ctk.CTkFrame(self.content, fg_color="transparent")
        self.stage_frames.append(f)

        header = ctk.CTkLabel(f, text="Step 2 — Cluster Faces",
                               font=ctk.CTkFont(size=20, weight="bold"),
                               text_color=TEXT)
        header.pack(anchor="w", pady=(0, 4))

        desc = ctk.CTkLabel(
            f,
            text="Group detected faces by identity using machine learning.  "
                 "Adjust parameters and re-cluster instantly — embeddings are cached.",
            font=ctk.CTkFont(size=12), text_color=TEXT_DIM, wraplength=700,
            justify="left",
        )
        desc.pack(anchor="w", pady=(0, 16))

        # Method selector
        method_row = ctk.CTkFrame(f, fg_color="transparent")
        method_row.pack(fill="x", pady=4)

        ctk.CTkLabel(method_row, text="Algorithm:", text_color=TEXT,
                      font=ctk.CTkFont(size=13)).pack(side="left", padx=(0, 8))

        default_method = "HDBSCAN (recommended)" if HDBSCAN_AVAILABLE else "DBSCAN"
        self.method_var = ctk.StringVar(value=default_method)
        methods = ["HDBSCAN (recommended)", "DBSCAN"]
        self.method_menu = ctk.CTkOptionMenu(
            method_row, values=methods, variable=self.method_var,
            fg_color=BG_CARD, button_color=ACCENT,
            button_hover_color=ACCENT2, width=220,
        )
        self.method_menu.pack(side="left")

        if not HDBSCAN_AVAILABLE:
            warn = ctk.CTkLabel(
                method_row, text="  ⚠ HDBSCAN unavailable (scikit-learn < 1.3)",
                text_color=WARNING, font=ctk.CTkFont(size=11),
            )
            warn.pack(side="left", padx=8)

        # Sensitivity slider
        slider_row = ctk.CTkFrame(f, fg_color="transparent")
        slider_row.pack(fill="x", pady=(12, 4))

        ctk.CTkLabel(slider_row, text="Strictness:", text_color=TEXT,
                      font=ctk.CTkFont(size=13)).pack(side="left", padx=(0, 8))

        self.eps_var = ctk.DoubleVar(value=0.30)
        self.eps_slider = ctk.CTkSlider(
            slider_row, from_=0.10, to=0.60, variable=self.eps_var,
            progress_color=ACCENT, button_color=ACCENT2, width=300,
        )
        self.eps_slider.pack(side="left", padx=(0, 8))

        self.eps_label = ctk.CTkLabel(slider_row, text="0.30",
                                       text_color=TEXT_DIM,
                                       font=ctk.CTkFont(size=12))
        self.eps_label.pack(side="left")
        self.eps_slider.configure(command=self._update_eps_label)

        tip = ctk.CTkLabel(
            f,
            text="Lower = stricter (fewer, tighter clusters).  "
                 "Higher = looser (more faces per cluster).",
            text_color=TEXT_DIM, font=ctk.CTkFont(size=11),
        )
        tip.pack(anchor="w", pady=(0, 12))

        # Confidence threshold
        conf_row = ctk.CTkFrame(f, fg_color="transparent")
        conf_row.pack(fill="x", pady=4)

        ctk.CTkLabel(conf_row, text="Confidence threshold:", text_color=TEXT,
                      font=ctk.CTkFont(size=13)).pack(side="left", padx=(0, 8))

        self.conf_var = ctk.DoubleVar(value=0.10)
        self.conf_slider = ctk.CTkSlider(
            conf_row, from_=0.0, to=0.50, variable=self.conf_var,
            progress_color=ACCENT, button_color=ACCENT2, width=300,
        )
        self.conf_slider.pack(side="left", padx=(0, 8))

        self.conf_label = ctk.CTkLabel(conf_row, text="0.10",
                                        text_color=TEXT_DIM,
                                        font=ctk.CTkFont(size=12))
        self.conf_label.pack(side="left")
        self.conf_slider.configure(command=self._update_conf_label)

        # Cluster button
        btn_row = ctk.CTkFrame(f, fg_color="transparent")
        btn_row.pack(fill="x", pady=(16, 0))

        self.cluster_btn = ctk.CTkButton(
            btn_row, text="▶  Run Clustering", height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT2,
            command=self._start_clustering,
        )
        self.cluster_btn.pack(side="left", padx=(0, 8))

        self.cancel_cluster_btn = ctk.CTkButton(
            btn_row, text="⏹  Cancel", height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=BG_HOVER, hover_color=DANGER,
            command=self._cancel_clustering,
            state="disabled",
        )
        self.cancel_cluster_btn.pack(side="left")

    # ------------------------------------------------------------------
    # Stage 3: Review & Name
    # ------------------------------------------------------------------

    def _build_stage_review(self):
        f = ctk.CTkFrame(self.content, fg_color="transparent")
        self.stage_frames.append(f)

        header = ctk.CTkLabel(f, text="Step 3 — Review & Name Clusters",
                               font=ctk.CTkFont(size=20, weight="bold"),
                               text_color=TEXT)
        header.pack(anchor="w", pady=(0, 4))

        desc = ctk.CTkLabel(
            f,
            text="Each row is a detected person.  Give them a name, "
                 "or merge clusters that belong to the same individual.",
            font=ctk.CTkFont(size=12), text_color=TEXT_DIM, wraplength=700,
            justify="left",
        )
        desc.pack(anchor="w", pady=(0, 12))

        # Scrollable cluster list
        self.review_scroll = ctk.CTkScrollableFrame(
            f, fg_color=BG_DARK, corner_radius=10,
        )
        self.review_scroll.pack(fill="both", expand=True)

        # Save names button
        btn_row = ctk.CTkFrame(f, fg_color="transparent")
        btn_row.pack(fill="x", pady=(10, 0))

        self.save_names_btn = ctk.CTkButton(
            btn_row, text="💾  Save Names & Continue", height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=SUCCESS, hover_color="#22c55e",
            command=self._save_names,
        )
        self.save_names_btn.pack(side="left", padx=(0, 8))

        self.refresh_btn = ctk.CTkButton(
            btn_row, text="🔄  Refresh", height=42,
            font=ctk.CTkFont(size=14),
            fg_color=BG_CARD, hover_color=BG_HOVER,
            command=self._populate_review,
        )
        self.refresh_btn.pack(side="left")

    # ------------------------------------------------------------------
    # Stage 4: Sort
    # ------------------------------------------------------------------

    def _build_stage_sort(self):
        f = ctk.CTkFrame(self.content, fg_color="transparent")
        self.stage_frames.append(f)

        header = ctk.CTkLabel(f, text="Step 4 — Sort Images",
                               font=ctk.CTkFont(size=20, weight="bold"),
                               text_color=TEXT)
        header.pack(anchor="w", pady=(0, 4))

        desc = ctk.CTkLabel(
            f,
            text="Choose an output folder and how files should be placed.",
            font=ctk.CTkFont(size=12), text_color=TEXT_DIM, wraplength=700,
            justify="left",
        )
        desc.pack(anchor="w", pady=(0, 16))

        # Output folder picker
        row = ctk.CTkFrame(f, fg_color="transparent")
        row.pack(fill="x", pady=4)

        self.output_var = ctk.StringVar()
        entry = ctk.CTkEntry(row, textvariable=self.output_var,
                              placeholder_text="Output folder…", height=36)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

        browse_btn = ctk.CTkButton(
            row, text="Browse", width=90, height=36,
            fg_color=ACCENT, hover_color=ACCENT2,
            command=self._browse_output,
        )
        browse_btn.pack(side="left")

        # Mode selector
        mode_row = ctk.CTkFrame(f, fg_color="transparent")
        mode_row.pack(fill="x", pady=(12, 4))

        ctk.CTkLabel(mode_row, text="Mode:", text_color=TEXT,
                      font=ctk.CTkFont(size=13)).pack(side="left", padx=(0, 8))

        self.mode_var = ctk.StringVar(value="Copy (safe, default)")
        modes = [
            "Copy (safe, default)",
            "Hardlink (zero extra space, same drive only)",
            "Move (⚠ reorganizes originals)",
        ]
        self.mode_menu = ctk.CTkOptionMenu(
            mode_row, values=modes, variable=self.mode_var,
            fg_color=BG_CARD, button_color=ACCENT,
            button_hover_color=ACCENT2, width=340,
        )
        self.mode_menu.pack(side="left")

        # Strategy selector
        strat_row = ctk.CTkFrame(f, fg_color="transparent")
        strat_row.pack(fill="x", pady=(12, 4))
        
        ctk.CTkLabel(strat_row, text="Strategy:", text_color=TEXT,
                      font=ctk.CTkFont(size=13)).pack(side="left", padx=(0, 8))

        self.strategy_var = ctk.StringVar(value="Standard Mode")
        
        strat_radio1 = ctk.CTkRadioButton(
            strat_row, text="Standard Mode", variable=self.strategy_var,
            value="Standard Mode", command=self._on_strategy_change
        )
        strat_radio1.pack(side="left", padx=(0, 16))

        strat_radio2 = ctk.CTkRadioButton(
            strat_row, text="Family Archive Mode", variable=self.strategy_var,
            value="Family Archive Mode", command=self._on_strategy_change
        )
        strat_radio2.pack(side="left")

        self.preview_frame = ctk.CTkFrame(f, fg_color="transparent")
        self.preview_box = ctk.CTkTextbox(
            self.preview_frame, height=120, fg_color=BG_DARK, text_color=TEXT_DIM,
            state="disabled"
        )
        self.preview_box.pack(fill="x", expand=True)

        self._sort_btn_row = ctk.CTkFrame(f, fg_color="transparent")
        self._sort_btn_row.pack(fill="x", pady=(20, 0))

        self.sort_btn = ctk.CTkButton(
            self._sort_btn_row, text="▶  Sort Images", height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT2,
            command=self._start_sorting,
        )
        self.sort_btn.pack(side="left", padx=(0, 8))

        self.cancel_sort_btn = ctk.CTkButton(
            self._sort_btn_row, text="⏹  Cancel", height=42,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=BG_HOVER, hover_color=DANGER,
            command=self._cancel_sorting,
            state="disabled",
        )
        self.cancel_sort_btn.pack(side="left")

    def _on_strategy_change(self):
        if self.strategy_var.get() == "Family Archive Mode":
            # Reorganize mode is recommended for family archive
            self.mode_var.set("Move (⚠ reorganizes originals)")
            self.preview_frame.pack(fill="x", pady=8, before=self._sort_btn_row)
            self._update_family_archive_preview()
        else:
            self.preview_frame.pack_forget()

    def _update_family_archive_preview(self):
        if not self.db:
            return
        
        counts = preview_family_archive(self.db)
        lines = []
        for fldr, count in sorted(counts.items()):
            lines.append(f"  - {fldr}/ ({count} photos)")
            
        self.preview_box.configure(state="normal")
        self.preview_box.delete("1.0", tk.END)
        if lines:
            self.preview_box.insert(tk.END, "Family Archive Destinations Preview:\n" + "\n".join(lines))
        else:
            self.preview_box.insert(tk.END, "No images found for sorting.")
        self.preview_box.configure(state="disabled")

    # ==================================================================
    # Stage navigation
    # ==================================================================

    def _go_to_stage(self, idx: int):
        self.current_stage = idx
        for i, btn in enumerate(self.stage_btns):
            if i == idx:
                btn.configure(fg_color=ACCENT, text_color="#ffffff")
            else:
                btn.configure(fg_color="transparent", text_color=TEXT_DIM)

        for i, frame in enumerate(self.stage_frames):
            if i == idx:
                frame.pack(fill="both", expand=True)
            else:
                frame.pack_forget()

        # Refresh review grid when entering stage 3
        if idx == 2:
            self._populate_review()

    # ==================================================================
    # Logging
    # ==================================================================

    def _log(self, msg: str):
        """Append a line to the activity log (thread-safe)."""
        def _append():
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
        self.after(0, _append)

    # ==================================================================
    # Stage 1 actions
    # ==================================================================

    def _browse_source(self):
        d = filedialog.askdirectory(title="Select photo folder")
        if d:
            self.source_var.set(d)

    def _start_scan(self):
        src = self.source_var.get().strip()
        if not src or not Path(src).is_dir():
            messagebox.showerror("Error", "Please select a valid source folder.")
            return

        self.source_dir = src

        # Create / open database next to the source folder
        db_path = str(Path(src) / ".face_sorter_cache.db")
        self.db = FaceDatabase(db_path)
        self.scanner = Scanner(self.db, progress_callback=self._log)

        self.scan_btn.configure(state="disabled")
        self.cancel_scan_btn.configure(state="normal")
        self.progress.configure(mode="indeterminate")
        self.progress.start()

        self._worker_thread = threading.Thread(
            target=self._run_scan, daemon=True
        )
        self._worker_thread.start()

    def _run_scan(self):
        try:
            result = self.scanner.scan_directory(self.source_dir)
            if not result.cancelled:
                self._log(f"\n✅ Scan finished — {result.faces_found} faces cached.")
                self.after(0, lambda: self._go_to_stage(1))
        except Exception as exc:
            self._log(f"\n❌ Scan error: {exc}")
        finally:
            self.after(0, self._scan_done)

    def _scan_done(self):
        self.progress.stop()
        self.progress.set(0)
        self.scan_btn.configure(state="normal")
        self.cancel_scan_btn.configure(state="disabled")

    def _cancel_scan(self):
        if self.scanner:
            self.scanner.cancel()
            self._log("Cancellation requested…")

    # ==================================================================
    # Stage 2 actions
    # ==================================================================

    def _update_eps_label(self, val):
        self.eps_label.configure(text=f"{float(val):.2f}")

    def _update_conf_label(self, val):
        self.conf_label.configure(text=f"{float(val):.2f}")

    def _start_clustering(self):
        if self.db is None:
            messagebox.showinfo("Info", "Run a scan first (Step 1).")
            return

        self._cancel_cluster_event.clear()
        self.cluster_btn.configure(state="disabled")
        self.cancel_cluster_btn.configure(state="normal")
        self.progress.configure(mode="indeterminate")
        self.progress.start()

        self._worker_thread = threading.Thread(
            target=self._run_clustering, daemon=True
        )
        self._worker_thread.start()

    def _run_clustering(self):
        try:
            method_str = self.method_var.get()
            method = "hdbscan" if "HDBSCAN" in method_str else "dbscan"

            result = cluster_faces(
                self.db,
                method=method,
                min_cluster_size=2,
                min_samples=2,
                eps=self.eps_var.get(),
                confidence_threshold=self.conf_var.get(),
                progress_callback=self._log,
                cancel_event=self._cancel_cluster_event,
            )
            self._log(
                f"\n✅ Found {result.n_clusters} people "
                f"({result.method_used})."
            )
            self.after(0, lambda: self._go_to_stage(2))
        except Exception as exc:
            if "cancelled" in str(exc).lower():
                self._log("\n⚠ Clustering cancelled by user.")
            else:
                self._log(f"\n❌ Clustering error: {exc}")
        finally:
            self.after(0, self._clustering_done)

    def _clustering_done(self):
        self.progress.stop()
        self.progress.set(0)
        self.cluster_btn.configure(state="normal")
        self.cancel_cluster_btn.configure(state="disabled")

    def _cancel_clustering(self):
        self._cancel_cluster_event.set()
        self._log("\nCancellation requested. Waiting for clustering operation to complete...")
        self.cancel_cluster_btn.configure(state="disabled")

    # ==================================================================
    # Stage 3 actions – Review & Name
    # ==================================================================

    def _populate_review(self):
        """Build the cluster review grid with face thumbnails."""
        if self.db is None:
            return

        # Clear existing widgets
        for w in self.review_scroll.winfo_children():
            w.destroy()
        self._cluster_name_entries.clear()
        self._cluster_thumb_images.clear()

        clusters = self.db.get_clusters()
        if not clusters:
            lbl = ctk.CTkLabel(
                self.review_scroll,
                text="No clusters found.  Run clustering first (Step 2).",
                text_color=TEXT_DIM,
            )
            lbl.pack(pady=20)
            return

        # Also show noise / review counts
        noise = self.db.get_noise_count()
        review = self.db.get_review_count()

        info = ctk.CTkLabel(
            self.review_scroll,
            text=f"{len(clusters)} cluster(s)  ·  "
                 f"{noise} unknown  ·  {review} review needed",
            text_color=TEXT_DIM, font=ctk.CTkFont(size=12),
        )
        info.pack(anchor="w", pady=(0, 8))

        for cluster in clusters:
            self._add_cluster_row(cluster)

    def _add_cluster_row(self, cluster: dict):
        """Add one row to the review grid for a single cluster."""
        row = ctk.CTkFrame(
            self.review_scroll, fg_color=BG_CARD,
            corner_radius=10, height=88,
        )
        row.pack(fill="x", pady=4, padx=2)
        row.pack_propagate(False)

        # -- Thumbnail --
        thumb_label = ctk.CTkLabel(row, text="", width=72, height=72)
        thumb_label.pack(side="left", padx=(10, 8), pady=8)

        # Try to load a face crop for the representative
        self._load_face_thumb(cluster, thumb_label)

        # -- Info column --
        info_frame = ctk.CTkFrame(row, fg_color="transparent")
        info_frame.pack(side="left", fill="both", expand=True, pady=8)

        cid = cluster["id"]
        count = cluster["face_count"]
        existing_label = cluster["label"] or ""

        id_lbl = ctk.CTkLabel(
            info_frame,
            text=f"Cluster {cid + 1}  ·  {count} photo{'s' if count != 1 else ''}",
            text_color=TEXT_DIM, font=ctk.CTkFont(size=11),
        )
        id_lbl.pack(anchor="w")

        name_entry = ctk.CTkEntry(
            info_frame, placeholder_text="Enter name (e.g. Mom, Dad, Rahul)…",
            height=32, width=300,
        )
        if existing_label:
            name_entry.insert(0, existing_label)
        name_entry.pack(anchor="w", pady=(2, 0))
        self._cluster_name_entries[cid] = name_entry

        # -- Merge target --
        merge_frame = ctk.CTkFrame(row, fg_color="transparent")
        merge_frame.pack(side="right", padx=10, pady=8)

        merge_var = ctk.StringVar(value="")
        merge_entry = ctk.CTkEntry(
            merge_frame, placeholder_text="Merge into #…",
            textvariable=merge_var, width=100, height=32,
        )
        merge_entry.pack()

        merge_btn = ctk.CTkButton(
            merge_frame, text="Merge", width=70, height=28,
            fg_color=WARNING, hover_color="#f59e0b",
            text_color="#000",
            command=lambda src=cid, mv=merge_var: self._merge_cluster(src, mv),
        )
        merge_btn.pack(pady=(4, 0))

    def _load_face_thumb(self, cluster: dict, label_widget):
        """Load the representative face crop into a CTkLabel."""
        try:
            rep_id = cluster.get("representative_face_id")
            if rep_id is None:
                return

            # Find the face record
            faces = self.db.get_faces_for_cluster(cluster["id"])
            face = next((f for f in faces if f["id"] == rep_id), None)
            if face is None and faces:
                face = faces[0]
            if face is None:
                return

            img = cv2.imread(face["file_path"])
            if img is None:
                return

            x, y, w, h = (
                int(face["bbox"][0]),
                int(face["bbox"][1]),
                int(face["bbox"][2]),
                int(face["bbox"][3]),
            )

            # Clamp to image bounds
            ih, iw = img.shape[:2]
            x = max(0, x)
            y = max(0, y)
            w = min(w, iw - x)
            h = min(h, ih - y)

            if w < 10 or h < 10:
                return

            crop = img[y : y + h, x : x + w]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(crop_rgb).resize(THUMB_SIZE, Image.LANCZOS)

            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img,
                                    size=THUMB_SIZE)
            label_widget.configure(image=ctk_img)
            self._cluster_thumb_images.append(ctk_img)  # prevent GC

        except Exception:
            pass  # Non-critical — just leave a blank thumbnail

    def _save_names(self):
        """Persist user-entered names to the database and advance to Sort."""
        if self.db is None:
            return
        for cid, entry in self._cluster_name_entries.items():
            name = entry.get().strip()
            if name:
                self.db.rename_cluster(cid, name)
        self._log("✅ Cluster names saved.")
        self._go_to_stage(3)

    def _merge_cluster(self, source_id: int, merge_var: ctk.StringVar):
        """Merge *source_id* into the cluster number the user typed."""
        raw = merge_var.get().strip().lstrip("#")
        if not raw.isdigit():
            messagebox.showerror("Error", "Enter a valid cluster number to merge into.")
            return
        target_id = int(raw) - 1  # UI shows 1-based
        if target_id == source_id:
            return
        if self.db is None:
            return
        self.db.merge_clusters(source_id, target_id)
        self._log(f"Merged cluster {source_id + 1} → {target_id + 1}")
        self._populate_review()

    # ==================================================================
    # Stage 4 actions – Sort
    # ==================================================================

    def _browse_output(self):
        d = filedialog.askdirectory(title="Select output folder")
        if d:
            self.output_var.set(d)

    def _start_sorting(self):
        if self.db is None:
            messagebox.showinfo("Info", "Run a scan and clustering first.")
            return

        out = self.output_var.get().strip()
        if not out:
            messagebox.showerror("Error", "Please select an output folder.")
            return

        mode_str = self.mode_var.get()
        if "Move" in mode_str:
            ok = messagebox.askyesno(
                "⚠ Move Warning",
                "Move mode will RELOCATE your original files.\n\n"
                "This is NOT reversible.  Are you sure?",
                icon="warning",
            )
            if not ok:
                return
            mode = "move"
        elif "Hardlink" in mode_str:
            mode = "hardlink"
        else:
            mode = "copy"

        self.output_dir = out
        self._cancel_sort_event.clear()
        self.sort_btn.configure(state="disabled")
        self.cancel_sort_btn.configure(state="normal")
        self.progress.configure(mode="indeterminate")
        self.progress.start()

        self._worker_thread = threading.Thread(
            target=self._run_sorting, args=(mode,), daemon=True
        )
        self._worker_thread.start()

    def _run_sorting(self, mode: str):
        strategy = self.strategy_var.get()
        try:
            if strategy == "Family Archive Mode":
                result = organize_family_archive(
                    self.db, self.output_dir, mode=mode,
                    progress_callback=self._log,
                    cancel_event=self._cancel_sort_event,
                )
            else:
                result = organize_files(
                    self.db, self.output_dir, mode=mode,
                    progress_callback=self._log,
                    cancel_event=self._cancel_sort_event,
                )
            self._log(f"\n✅ Done — {result.files_organized} files organized.")
            if result.errors:
                self._log(f"   {len(result.errors)} errors occurred.")

            # Offer to open the output folder
            self.after(0, lambda: self._offer_open_folder(self.output_dir))

        except Exception as exc:
            if "cancelled" in str(exc).lower():
                self._log("\n⚠ Sorting cancelled by user.")
            else:
                self._log(f"\n❌ Sort error: {exc}")
        finally:
            self.after(0, self._sorting_done)

    def _sorting_done(self):
        self.progress.stop()
        self.progress.set(0)
        self.sort_btn.configure(state="normal")
        self.cancel_sort_btn.configure(state="disabled")

    def _cancel_sorting(self):
        self._cancel_sort_event.set()
        self._log("\nCancellation requested...")
        self.cancel_sort_btn.configure(state="disabled")

    def _offer_open_folder(self, folder: str):
        ok = messagebox.askyesno("Done!", "Open the output folder?")
        if ok:
            import platform
            import subprocess
            if platform.system() == "Windows":
                os.startfile(folder)
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])

    # ==================================================================
    # Cleanup
    # ==================================================================

    def on_closing(self):
        if self.scanner:
            self.scanner.cancel()
        if self.db:
            self.db.close()
        self.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    app = FaceSorterApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()
