"""
Scanner module for Face Image Sorter.
Traverses directories, performs fast incremental change detection,
detects faces with YuNet, and extracts SFace embeddings — all with
safe cancellation support.
"""

import cv2
import os
import threading
from pathlib import Path

from db import FaceDatabase
from models import FaceDetector, FaceRecognizer, ensure_models
from utils import CancelledError


SUPPORTED_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
)


class ScanResult:
    """Holds statistics from a completed scan."""

    def __init__(self):
        self.total_files: int = 0
        self.processed: int = 0
        self.skipped: int = 0
        self.faces_found: int = 0
        self.errors: list[tuple[str, str]] = []
        self.cancelled: bool = False


class Scanner:
    """
    Scans a directory tree for images, detects faces, extracts embeddings,
    and stores everything in the SQLite database.

    Supports:
    - Incremental scanning (skip unchanged files via size + mtime)
    - Safe cancellation from another thread
    - Progress callbacks for GUI integration
    """

    def __init__(self, db: FaceDatabase, progress_callback=None):
        self.db = db
        self.progress_callback = progress_callback
        self._cancel_event = threading.Event()
        self.detector: FaceDetector | None = None
        self.recognizer: FaceRecognizer | None = None

    # ------------------------------------------------------------------
    # Model loading (deferred so the GUI can show download progress)
    # ------------------------------------------------------------------

    def load_models(self):
        """Download / verify models and create detector + recognizer."""
        yunet_path, sface_path = ensure_models(self.progress_callback)
        self.detector = FaceDetector(str(yunet_path))
        self.recognizer = FaceRecognizer(str(sface_path))

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel(self):
        """Request cancellation from any thread."""
        self._cancel_event.set()

    def reset_cancel(self):
        self._cancel_event.clear()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        if self.progress_callback:
            self.progress_callback(msg)

    @staticmethod
    def _collect_image_files(directory: str) -> list[Path]:
        """Walk a directory tree and return all supported image paths."""
        files: list[Path] = []
        for root, _, filenames in os.walk(directory):
            for fname in filenames:
                if Path(fname).suffix.lower() in SUPPORTED_EXTENSIONS:
                    files.append(Path(root) / fname)
        return sorted(files)

    def scan_directory(self, directory: str) -> ScanResult:
        """
        Main entry point.  Scans *directory* for images, detects faces,
        and writes embeddings to the database.
        """
        self._cancel_event.clear()
        result = ScanResult()

        # Ensure models are loaded
        if self.detector is None or self.recognizer is None:
            self.load_models()

        image_files = self._collect_image_files(directory)
        result.total_files = len(image_files)
        self._log(f"Found {result.total_files} image files in {directory}")

        for idx, filepath in enumerate(image_files, 1):
            try:
                if self._cancel_event.is_set():
                    raise CancelledError("Scan cancelled by user.")
                self._process_one(filepath, idx, result)
            except CancelledError:
                self._log("⚠ Scan cancelled by user.")
                result.cancelled = True
                break
            except Exception as exc:
                result.errors.append((str(filepath), str(exc)))
                self._log(f"[{idx}/{result.total_files}] ✗ {filepath.name}: {exc}")

        self._log(
            f"\nScan complete — "
            f"{result.processed} processed, "
            f"{result.skipped} skipped, "
            f"{result.faces_found} faces found, "
            f"{len(result.errors)} errors"
        )
        return result

    # ------------------------------------------------------------------
    # Per-image processing
    # ------------------------------------------------------------------

    def _process_one(self, filepath: Path, idx: int, result: ScanResult):
        stat = filepath.stat()
        file_size = stat.st_size
        modified_time = stat.st_mtime

        # ---- Fast incremental check ----
        if self.db.is_image_unchanged(str(filepath), file_size, modified_time):
            result.skipped += 1
            self._log(f"[{idx}/{result.total_files}] ⏩ Skipped: {filepath.name}")
            return

        # ---- Load image ----
        img = cv2.imread(str(filepath))
        if img is None:
            result.errors.append((str(filepath), "Could not decode image"))
            self._log(f"[{idx}/{result.total_files}] ✗ Unreadable: {filepath.name}")
            return

        # ---- Detect faces ----
        faces = self.detector.detect(img)
        face_count = len(faces)

        # ---- Upsert image record (also clears stale face rows) ----
        with self.db.transaction():
            image_id = self.db.upsert_image(
                str(filepath), file_size, modified_time, face_count=face_count
            )

            # ---- Extract embeddings ----
            for face in faces:
                if self._cancel_event.is_set():
                    raise CancelledError("Scan cancelled by user.")
                try:
                    _, embedding = self.recognizer.align_and_embed(img, face)
                    bbox = (
                        float(face[0]),
                        float(face[1]),
                        float(face[2]),
                        float(face[3]),
                    )
                    self.db.add_face(image_id, bbox, embedding)
                    result.faces_found += 1
                except Exception as exc:
                    result.errors.append((str(filepath), f"Embedding error: {exc}"))

        result.processed += 1
        self._log(
            f"[{idx}/{result.total_files}] ✓ {filepath.name}: "
            f"{face_count} face{'s' if face_count != 1 else ''}"
        )
