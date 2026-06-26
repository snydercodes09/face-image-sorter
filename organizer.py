"""
Organizer module for Face Image Sorter.
Creates sorted output folders and places images via Copy (default),
Hardlink, or Move — with full multi-face support and EXIF preservation.
"""

import os
import shutil
import re
from pathlib import Path

from db import FaceDatabase
from utils import CancelledError


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

class OrganizeResult:
    def __init__(self):
        self.files_organized: int = 0
        self.files_skipped: int = 0
        self.errors: list[tuple[str, str]] = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unique_path(path: Path) -> Path:
    """Return *path* if it doesn't exist, otherwise append _1, _2, … etc."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    counter = 1
    while True:
        candidate = path.parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _place_file(src: Path, dest: Path, mode: str):
    """
    Place a single file from *src* into *dest* using the chosen mode.

    - ``copy``     : shutil.copy2 (preserves EXIF + filesystem metadata)
    - ``hardlink`` : os.link, falls back to copy2 on failure (cross-drive)
    - ``move``     : shutil.move (destructive!)
    """
    if mode == "hardlink":
        try:
            os.link(str(src), str(dest))
        except OSError:
            # Cross-drive or unsupported FS — fall back to copy
            shutil.copy2(str(src), str(dest))
    elif mode == "move":
        shutil.move(str(src), str(dest))
    else:
        # Default: copy — shutil.copy2 preserves timestamps + EXIF
        shutil.copy2(str(src), str(dest))


# ---------------------------------------------------------------------------
# Family Archive Mode
# ---------------------------------------------------------------------------

def _sanitize_folder_name(name: str) -> str:
    """Replace invalid Windows path characters with underscores."""
    return re.sub(r'[<>:"/\\|?*]', '_', name)

def _calculate_family_archive_destinations(db: FaceDatabase) -> dict[str, str]:
    """
    Returns a mapping of: file_path -> relative destination folder
    Logic:
      0 faces → No Face
      Any Review Needed face present → Review Needed
      Recognized + Unknown → Partial Recognition/{Recognized Names}
      1 recognized → Individuals/{Name}
      2+ recognized → Groups/{Names}
      0 recognized + Unknown → Unknown
    """
    folder_map: dict[int, str] = {}
    for c in db.get_clusters():
        label = c["label"] or f"Person_{c['id'] + 1}"
        folder_map[c["id"]] = _sanitize_folder_name(label)

    images = db.get_all_images()
    faces = db.get_all_faces()
    
    img_faces: dict[int, list[int]] = {}
    for face in faces:
        img_faces.setdefault(face["image_id"], []).append(face["cluster_id"])
        
    destinations: dict[str, str] = {}
    
    for img in images:
        img_id = img["id"]
        fp = img["file_path"]
        
        cids = img_faces.get(img_id, [])
        if not cids:
            destinations[fp] = "No Face"
            continue
            
        has_review_needed = any(cid == -2 for cid in cids)
        if has_review_needed:
            destinations[fp] = "Review Needed"
            continue
            
        has_unknown = any(cid == -1 for cid in cids)
        recognized_cids = {cid for cid in cids if cid >= 0}
        
        if not recognized_cids:
            destinations[fp] = "Unknown"
            continue
            
        names = sorted(folder_map[cid] for cid in recognized_cids if cid in folder_map)
        group_name = " + ".join(names)
        
        if has_unknown:
            destinations[fp] = f"Partial Recognition/{group_name}"
        elif len(names) == 1:
            destinations[fp] = f"Individuals/{group_name}"
        else:
            destinations[fp] = f"Groups/{group_name}"
            
    return destinations

def preview_family_archive(db: FaceDatabase) -> dict[str, int]:
    """Returns folder_path -> count for GUI preview."""
    destinations = _calculate_family_archive_destinations(db)
    counts: dict[str, int] = {}
    for dest in destinations.values():
        counts[dest] = counts.get(dest, 0) + 1
    return counts

def organize_family_archive(
    db: FaceDatabase,
    output_dir: str,
    mode: str = "move",
    progress_callback=None,
    cancel_event=None,
) -> OrganizeResult:
    """
    Organizes files into exactly one destination according to Family Archive Mode rules.
    """
    def _log(msg: str):
        if progress_callback:
            progress_callback(msg)

    result = OrganizeResult()
    out = Path(output_dir)

    destinations = _calculate_family_archive_destinations(db)
    total = len(destinations)
    _log(f"Family Archive Mode: Organizing {total} images into {out}")

    for idx, (file_path, dest_rel) in enumerate(destinations.items(), 1):
        if cancel_event and cancel_event.is_set():
            raise CancelledError("Sorting cancelled by user.")

        src = Path(file_path)
        if not src.exists():
            result.errors.append((file_path, "Source file not found"))
            _log(f"[{idx}/{total}] ✗ Missing: {src.name}")
            continue

        dest_folder = out / dest_rel
        dest_folder.mkdir(parents=True, exist_ok=True)
        
        dest_file = _unique_path(dest_folder / src.name)
        
        try:
            _place_file(src, dest_file, mode)
            result.files_organized += 1
            _log(f"[{idx}/{total}] ✓ {src.name} → {dest_rel}/")
        except Exception as exc:
            result.errors.append((file_path, str(exc)))
            _log(f"[{idx}/{total}] ✗ {src.name}: {exc}")

    _log(
        f"\nFamily Archive complete — "
        f"{result.files_organized} files organized, "
        f"{len(result.errors)} errors"
    )
    return result


# ---------------------------------------------------------------------------
# Public API (Standard Mode)
# ---------------------------------------------------------------------------

def organize_files(
    db: FaceDatabase,
    output_dir: str,
    mode: str = "copy",
    progress_callback=None,
    cancel_event=None,
) -> OrganizeResult:
    """
    Read cluster assignments from the database and organize source images
    into labelled sub-folders under *output_dir*.

    Multi-face images are placed into **every** relevant person folder.
    For ``move`` mode the first placement is a move and subsequent ones
    use hard-links (falling back to copies).
    """

    def _log(msg: str):
        if progress_callback:
            progress_callback(msg)

    result = OrganizeResult()
    out = Path(output_dir)

    # ---- Create special directories ----
    unknown_dir = out / "Unknown"
    review_dir = out / "Review Needed"
    unknown_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    # ---- Build cluster_id → folder name mapping ----
    clusters = db.get_clusters()
    folder_map: dict[int, str] = {}
    for c in clusters:
        label = c["label"] or f"Person_{c['id'] + 1}"
        folder_map[c["id"]] = label
        (out / label).mkdir(parents=True, exist_ok=True)

    # ---- Map each source image to the set of clusters it belongs to ----
    all_faces = db.get_all_faces()
    image_clusters: dict[str, set[int]] = {}
    for face in all_faces:
        fp = face["file_path"]
        cid = face["cluster_id"]
        image_clusters.setdefault(fp, set()).add(cid)

    total = len(image_clusters)
    _log(f"Organizing {total} images into {out}")

    # ---- Process each image ----
    for idx, (file_path, cluster_ids) in enumerate(image_clusters.items(), 1):
        if cancel_event and cancel_event.is_set():
            raise CancelledError("Sorting cancelled by user.")

        src = Path(file_path)
        if not src.exists():
            result.errors.append((file_path, "Source file not found"))
            _log(f"[{idx}/{total}] ✗ Missing: {src.name}")
            continue

        # Determine target folders
        targets: list[Path] = []
        for cid in cluster_ids:
            if cid == -1:
                targets.append(unknown_dir)
            elif cid == -2:
                targets.append(review_dir)
            elif cid in folder_map:
                targets.append(out / folder_map[cid])
        if not targets:
            targets.append(unknown_dir)

        # De-duplicate (a face might appear twice in the same cluster)
        targets = list(dict.fromkeys(targets))

        try:
            if mode == "move":
                # Move to the first folder, then hard-link / copy to the rest
                first_dest = _unique_path(targets[0] / src.name)
                _place_file(src, first_dest, "move")

                for extra in targets[1:]:
                    extra_dest = _unique_path(extra / src.name)
                    try:
                        os.link(str(first_dest), str(extra_dest))
                    except OSError:
                        shutil.copy2(str(first_dest), str(extra_dest))
            else:
                # Copy or Hardlink — place in every relevant folder
                for folder in targets:
                    dest = _unique_path(folder / src.name)
                    _place_file(src, dest, mode)

            result.files_organized += 1
            folder_names = ", ".join(t.name for t in targets)
            _log(f"[{idx}/{total}] ✓ {src.name} → {folder_names}")

        except Exception as exc:
            result.errors.append((file_path, str(exc)))
            _log(f"[{idx}/{total}] ✗ {src.name}: {exc}")

    _log(
        f"\nOrganization complete — "
        f"{result.files_organized} files organized, "
        f"{len(result.errors)} errors"
    )
    return result
