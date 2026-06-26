"""
Model management for Face Image Sorter.
Downloads, verifies (SHA-256), and wraps the OpenCV DNN models
(YuNet face detector + SFace face recognizer).

If the network is unavailable, prints manual-download instructions.
"""

import cv2
import hashlib
import os
import ssl
import urllib.request
from pathlib import Path


# ---------------------------------------------------------------------------
# Model registry — checksums are validated after download.
# Set sha256 to None to skip verification (first-time bootstrap).
# ---------------------------------------------------------------------------

MODELS = {
    "yunet": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": (
            "https://github.com/opencv/opencv_zoo/raw/main/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "description": "YuNet face detector",
    },
    "sface": {
        "filename": "face_recognition_sface_2021dec.onnx",
        "url": (
            "https://github.com/opencv/opencv_zoo/raw/main/"
            "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "description": "SFace face recognizer",
    },
}

_MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def get_models_dir() -> Path:
    """Return (and create) the local models/ directory next to this script."""
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    return models_dir


def compute_sha256(filepath: str | Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Download logic
# ---------------------------------------------------------------------------

def _manual_instructions(info: dict, filepath: Path) -> str:
    return (
        f"\n{'='*60}\n"
        f"MANUAL DOWNLOAD REQUIRED for {info['description']}\n"
        f"{'='*60}\n"
        f"1. Open this URL in your browser:\n"
        f"   {info['url']}\n"
        f"2. Save the file to:\n"
        f"   {filepath}\n"
        f"{'='*60}\n"
    )


def download_model(
    model_key: str,
    progress_callback=None,
) -> Path:
    """Download a model if missing, verify its checksum, and return the path."""

    info = MODELS[model_key]
    models_dir = get_models_dir()
    filepath = models_dir / info["filename"]

    def _log(msg: str):
        if progress_callback:
            progress_callback(msg)

    # --- Already present & verified ---
    if filepath.exists():
        if info["sha256"]:
            actual = compute_sha256(filepath)
            if actual == info["sha256"]:
                _log(f"Model verified: {info['description']} ✓")
                return filepath
            else:
                _log(f"Checksum mismatch for {info['filename']} — re-downloading.")
                filepath.unlink()
        else:
            # No checksum to verify; trust existing file
            _log(f"Model found: {info['description']} ✓")
            return filepath

    # --- Download with retries ---
    url = info["url"]
    last_error = None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            _log(f"Downloading {info['description']} (attempt {attempt}/{_MAX_RETRIES})…")

            req = urllib.request.Request(
                url, headers={"User-Agent": "FaceImageSorter/1.0"}
            )

            # Create a permissive SSL context for GitHub redirects
            ctx = ssl.create_default_context()

            with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                downloaded = 0

                with open(filepath, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 16)  # 64 KB
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int(downloaded / total * 100)
                            _log(
                                f"Downloading {info['description']}… {pct}%  "
                                f"({downloaded // 1024} / {total // 1024} KB)"
                            )

            # Verify
            if info["sha256"]:
                actual = compute_sha256(filepath)
                if actual != info["sha256"]:
                    filepath.unlink()
                    raise RuntimeError(
                        f"Checksum mismatch for {info['filename']}.\n"
                        f"  Expected : {info['sha256']}\n"
                        f"  Got      : {actual}"
                    )
            else:
                # Print the hash so the developer can pin it later
                actual = compute_sha256(filepath)
                _log(f"[DEV] SHA-256 for {info['filename']}: {actual}")

            _log(f"Downloaded {info['description']} ✓")
            return filepath

        except Exception as exc:
            last_error = exc
            if filepath.exists():
                filepath.unlink()
            _log(f"Attempt {attempt} failed: {exc}")

    # All retries exhausted
    manual = _manual_instructions(info, filepath)
    _log(manual)
    raise RuntimeError(
        f"Failed to download {info['description']} after {_MAX_RETRIES} attempts.\n"
        f"{manual}"
    ) from last_error


def ensure_models(progress_callback=None) -> tuple[Path, Path]:
    """Download both models and return (yunet_path, sface_path)."""
    yunet = download_model("yunet", progress_callback)
    sface = download_model("sface", progress_callback)
    return yunet, sface


# ---------------------------------------------------------------------------
# OpenCV wrappers
# ---------------------------------------------------------------------------

class FaceDetector:
    """Wraps cv2.FaceDetectorYN (YuNet)."""

    def __init__(
        self,
        model_path: str | Path,
        score_threshold: float = 0.7,
        nms_threshold: float = 0.3,
    ):
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (0, 0),
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
        )

    def detect(self, image) -> list:
        """Return a list of face detections (each a 1-D array with bbox + landmarks)."""
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        return list(faces)


class FaceRecognizer:
    """Wraps cv2.FaceRecognizerSF (SFace)."""

    def __init__(self, model_path: str | Path):
        self.recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")

    def align_and_embed(self, image, face) -> tuple:
        """Align a detected face and return (aligned_crop, 128-d embedding)."""
        aligned = self.recognizer.alignCrop(image, face)
        embedding = self.recognizer.feature(aligned)
        return aligned, embedding.flatten()
