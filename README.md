# Face Image Sorter

A **100% local and private** desktop application that automatically detects faces in your photos, groups them by identity using machine learning, and organizes them into named folders.

No cloud services. No API keys. Everything runs on your machine.

---

## Features

- **YuNet** face detection + **SFace** face recognition (via OpenCV)
- **HDBSCAN** clustering (default) with **DBSCAN** fallback
- **SQLite** embedding cache — re-cluster instantly without re-scanning
- **Incremental scanning** — only processes new/changed files
- **Multi-face support** — group photos appear in every relevant person's folder
- **Confidence scoring** — uncertain faces routed to `Review Needed/`
- **Cluster review UI** — see face thumbnails, name people, merge clusters
- **Safe file handling** — Copy (default), Hardlink, or Move with confirmation
- **EXIF preservation** — metadata (dates, GPS, orientation) stays intact
- **Scan cancellation** — abort long scans safely at any time
- **Modern dark-mode GUI** — built with CustomTkinter

---

## Installation

### Prerequisites

- **Python 3.11 or 3.12** (recommended for best compatibility)
- **pip**

### Steps

```bash
# 1. Navigate to the project
cd face-image-sorter

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

### ONNX Models (Automatic)

On first launch, the app will download two small model files (~30 MB total)
from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo):

| Model | Purpose | Size |
|-------|---------|------|
| `face_detection_yunet_2023mar.onnx` | Face detection | ~1 MB |
| `face_recognition_sface_2021dec.onnx` | Face recognition | ~25 MB |

Files are saved to `models/` next to the script.

#### Manual download (air-gapped machines)

If automatic download fails, manually download and place the files:

1. [face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
2. [face_recognition_sface_2021dec.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx)

Save both to the `models/` folder inside the project directory.

---

## Usage

### GUI (recommended)

```bash
python app.py
```

Follow the four-step workflow:

1. **Scan** — Select your photo folder and scan for faces.
2. **Cluster** — Group faces by identity (adjust strictness if needed).
3. **Review** — See face thumbnails, name each person, merge duplicates.
4. **Sort** — Choose an output folder and file placement mode.

### Output Modes

| Mode | Description |
|------|-------------|
| **Copy** (default) | Safely duplicates files — originals untouched |
| **Hardlink** | Zero extra disk space; same drive only |
| **Move** | Relocates originals (⚠ irreversible, requires confirmation) |

### Special Folders

| Folder | Contents |
|--------|----------|
| `Unknown/` | Faces that couldn't be grouped with anyone |
| `Review Needed/` | Low-confidence matches requiring manual review |

---

## Project Structure

```
face-image-sorter/
├── app.py              # CustomTkinter GUI
├── db.py               # SQLite database (schema v1, BLOB embeddings)
├── models.py           # ONNX model download + OpenCV wrappers
├── scanner.py          # Directory traversal + face detection
├── clusterer.py        # HDBSCAN / DBSCAN clustering
├── organizer.py        # File copy/hardlink/move operations
├── requirements.txt    # Python dependencies
├── models/             # Downloaded ONNX model files (auto-created)
└── README.md           # This file
```

---

## License

MIT
