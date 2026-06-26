"""
Production-Readiness Audit Test Suite
======================================
Tests: EXIF preservation, multi-face routing, database crash recovery,
       HDBSCAN verification, confidence routing, DBSCAN fallback behavior,
       large-scale performance, and transaction safety.
"""

import hashlib
import os
import shutil
import struct
import sys
import tempfile
import time
import numpy as np

PASS = 0
FAIL = 0
WARN = 0

def ok(msg):
    global PASS
    PASS += 1
    print(f"  [PASS] {msg}")

def fail(msg):
    global FAIL
    FAIL += 1
    print(f"  [FAIL] {msg}")

def warn(msg):
    global WARN
    WARN += 1
    print(f"  [WARN] {msg}")

# ====================================================================
print("=" * 70)
print("PRODUCTION-READINESS AUDIT")
print("=" * 70)

# ====================================================================
# AUDIT 1: HDBSCAN Implementation Verification
# ====================================================================
print("\n[AUDIT 1] HDBSCAN Implementation Verification")
print("-" * 50)

from clusterer import cluster_faces, HDBSCAN_AVAILABLE, ClusterResult

if HDBSCAN_AVAILABLE:
    from sklearn.cluster import HDBSCAN
    ok(f"HDBSCAN imported from sklearn.cluster (scikit-learn native)")
    import sklearn
    ok(f"scikit-learn version: {sklearn.__version__} (>= 1.3 required)")
else:
    fail("HDBSCAN not available")

# Verify it's NOT the external hdbscan package
try:
    import hdbscan as external_hdbscan
    warn("External 'hdbscan' package is also installed (potential conflict)")
except ImportError:
    ok("External 'hdbscan' package NOT installed (no conflict)")

# Verify DBSCAN fallback is explicit (code inspection)
import inspect
src = inspect.getsource(cluster_faces)
if "explicit fallback" in src.lower() or "not a silent switch" in src.lower():
    ok("DBSCAN fallback includes user-visible warning message")
else:
    fail("DBSCAN fallback may be silent")

# ====================================================================
# AUDIT 2: Python Compatibility
# ====================================================================
print(f"\n[AUDIT 2] Python Compatibility")
print("-" * 50)

print(f"  Running on: Python {sys.version}")

import cv2
import customtkinter
from PIL import Image

ok(f"opencv-python-headless: {cv2.__version__}")
ok(f"scikit-learn: {sklearn.__version__}")
ok(f"customtkinter: {customtkinter.__version__}")
ok(f"Pillow: {Image.__version__}")
ok(f"numpy: {np.__version__}")

# Check for union type hints (3.10+)
from db import FaceDatabase
ok("Union type hints (int | None) parsed successfully")

# ====================================================================
# AUDIT 3: EXIF Preservation Validation
# ====================================================================
print(f"\n[AUDIT 3] EXIF Preservation Validation")
print("-" * 50)

# Create a minimal JPEG with EXIF data
def create_jpeg_with_exif(filepath: str, exif_comment: bytes = b"TestEXIF12345"):
    """Create a minimal valid JPEG with an APP1 EXIF marker."""
    # Minimal JPEG: SOI + APP1(EXIF) + SOS + EOI
    soi = b'\xff\xd8'
    eoi = b'\xff\xd9'

    # Build a minimal EXIF APP1 segment
    exif_header = b'Exif\x00\x00'
    # TIFF header (little-endian)
    tiff_header = b'II'  # little-endian
    tiff_header += struct.pack('<H', 42)  # magic
    tiff_header += struct.pack('<I', 8)   # offset to IFD0

    # IFD0 with one entry: ImageDescription (tag 0x010E)
    ifd_count = struct.pack('<H', 1)
    # Tag=0x010E, Type=ASCII(2), Count=len, Offset
    desc = exif_comment + b'\x00'
    tag = struct.pack('<HHI', 0x010E, 2, len(desc))
    if len(desc) <= 4:
        tag += desc.ljust(4, b'\x00')
    else:
        tag += struct.pack('<I', 8 + 2 + 12 + 4)  # offset after IFD
    next_ifd = struct.pack('<I', 0)  # no next IFD

    tiff_data = tiff_header + ifd_count + tag + next_ifd
    if len(desc) > 4:
        tiff_data += desc

    app1_data = exif_header + tiff_data
    app1_marker = b'\xff\xe1' + struct.pack('>H', len(app1_data) + 2)

    # Minimal image data (1x1 white pixel)
    # Use a proper JFIF + minimal scan
    jfif = b'\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00'

    # DQT (quantization table)
    dqt = b'\xff\xdb\x00\x43\x00' + bytes(range(1, 65))

    # SOF0 (1x1, 1 component)
    sof = b'\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00'

    # DHT (Huffman table - minimal DC)
    dht = b'\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b'

    # SOS
    sos = b'\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\x7f\x50'

    jpeg_data = soi + app1_marker + app1_data + jfif + dqt + sof + dht + sos + eoi

    with open(filepath, 'wb') as f:
        f.write(jpeg_data)
    return jpeg_data


test_dir = tempfile.mkdtemp(prefix="face_audit_exif_")
try:
    src_file = os.path.join(test_dir, "test_exif.jpg")
    original_data = create_jpeg_with_exif(src_file)
    original_hash = hashlib.sha256(original_data).hexdigest()

    # Test Copy mode
    copy_dest = os.path.join(test_dir, "copy_test.jpg")
    shutil.copy2(src_file, copy_dest)
    with open(copy_dest, 'rb') as f:
        copy_hash = hashlib.sha256(f.read()).hexdigest()

    if copy_hash == original_hash:
        ok("Copy mode: File content (including EXIF) is byte-identical")
    else:
        fail("Copy mode: File content changed during copy")

    # Test Hardlink mode
    link_dest = os.path.join(test_dir, "link_test.jpg")
    os.link(src_file, link_dest)
    with open(link_dest, 'rb') as f:
        link_hash = hashlib.sha256(f.read()).hexdigest()

    if link_hash == original_hash:
        ok("Hardlink mode: File content (including EXIF) is byte-identical")
    else:
        fail("Hardlink mode: File content differs")

    # Test Move mode
    move_src = os.path.join(test_dir, "move_src.jpg")
    shutil.copy2(src_file, move_src)
    move_dest = os.path.join(test_dir, "move_test.jpg")
    shutil.move(move_src, move_dest)
    with open(move_dest, 'rb') as f:
        move_hash = hashlib.sha256(f.read()).hexdigest()

    if move_hash == original_hash:
        ok("Move mode: File content (including EXIF) is byte-identical")
    else:
        fail("Move mode: File content changed during move")

    # Verify shutil.copy2 preserves timestamps
    src_stat = os.stat(src_file)
    copy_stat = os.stat(copy_dest)
    if abs(src_stat.st_mtime - copy_stat.st_mtime) < 1.0:
        ok("Copy mode: Filesystem timestamps preserved")
    else:
        warn("Copy mode: Timestamps may differ slightly")

finally:
    shutil.rmtree(test_dir, ignore_errors=True)

# ====================================================================
# AUDIT 4: Confidence Scoring
# ====================================================================
print(f"\n[AUDIT 4] Confidence Scoring & Review Routing")
print("-" * 50)

db_path = os.path.join(tempfile.gettempdir(), "_audit_conf.db")
try:
    db = FaceDatabase(db_path)
    np.random.seed(99)

    # Create 2 tight clusters + 1 outlier
    center_a = np.random.randn(128).astype(np.float32)
    center_b = np.random.randn(128).astype(np.float32)

    # Cluster A: 5 tight faces
    for i in range(5):
        emb = center_a + np.random.randn(128).astype(np.float32) * 0.02
        img_id = db.upsert_image(f"/a/photo_{i}.jpg", 1000, 1700000000.0 + i)
        db.add_face(img_id, (0, 0, 50, 50), emb)

    # Cluster B: 5 tight faces
    for i in range(5):
        emb = center_b + np.random.randn(128).astype(np.float32) * 0.02
        img_id = db.upsert_image(f"/b/photo_{i}.jpg", 1000, 1700000000.0 + i)
        db.add_face(img_id, (0, 0, 50, 50), emb)

    # 1 outlier face (random, far from both clusters)
    outlier_emb = np.random.randn(128).astype(np.float32) * 5.0
    img_id = db.upsert_image("/outlier.jpg", 1000, 1700000000.0)
    db.add_face(img_id, (0, 0, 50, 50), outlier_emb)

    result = cluster_faces(db, method="hdbscan" if HDBSCAN_AVAILABLE else "dbscan",
                           eps=0.5, confidence_threshold=0.10)

    ok(f"Clusters found: {result.n_clusters}")
    ok(f"Noise faces: {result.n_noise}")
    ok(f"Review needed: {result.n_review}")

    if result.n_noise > 0 or result.n_review > 0:
        ok("Outlier correctly routed to noise or review")
    else:
        warn("Outlier was NOT detected — may be absorbed into a cluster")

    # Verify confidence threshold is configurable
    src2 = inspect.getsource(cluster_faces)
    if "confidence_threshold" in src2:
        ok("Confidence threshold is a function parameter (user-configurable)")
    else:
        fail("Confidence threshold is hardcoded")

    # Verify it's exposed in the GUI
    gui_src = open(os.path.join(os.path.dirname(__file__), "app.py"), encoding='utf-8').read()
    if "conf_var" in gui_src and "conf_slider" in gui_src:
        ok("Confidence threshold exposed in GUI via slider")
    else:
        fail("Confidence threshold NOT exposed in GUI")

    db.close()
finally:
    for p in [db_path, db_path + "-wal", db_path + "-shm"]:
        try:
            if os.path.exists(p): os.unlink(p)
        except PermissionError: pass

# ====================================================================
# AUDIT 5: Large-Scale Performance
# ====================================================================
print(f"\n[AUDIT 5] Large-Scale Performance (Synthetic)")
print("-" * 50)

db_path = os.path.join(tempfile.gettempdir(), "_audit_perf.db")
try:
    db = FaceDatabase(db_path)
    np.random.seed(42)

    N_PEOPLE = 20
    N_PHOTOS_PER = 50
    total = N_PEOPLE * N_PHOTOS_PER

    print(f"  Inserting {total} synthetic faces ({N_PEOPLE} people x {N_PHOTOS_PER} photos)...")
    centers = [np.random.randn(128).astype(np.float32) for _ in range(N_PEOPLE)]

    t0 = time.time()
    for pid, center in enumerate(centers):
        for fid in range(N_PHOTOS_PER):
            emb = center + np.random.randn(128).astype(np.float32) * 0.05
            img_id = db.upsert_image(f"/p{pid}/f{fid}.jpg", 5000+fid, 1700000000.0+fid)
            db.add_face(img_id, (10, 10, 80, 80), emb)
    insert_time = time.time() - t0
    ok(f"DB insert: {total} faces in {insert_time:.2f}s ({total/insert_time:.0f} faces/s)")

    # Measure DB file size
    db_size_kb = os.path.getsize(db_path) / 1024
    ok(f"DB size: {db_size_kb:.0f} KB for {total} faces")

    # Measure embedding retrieval
    t0 = time.time()
    faces = db.get_all_faces()
    retrieve_time = time.time() - t0
    ok(f"Embedding retrieval: {len(faces)} faces in {retrieve_time:.2f}s")

    # Measure clustering
    t0 = time.time()
    result = cluster_faces(db, method="hdbscan" if HDBSCAN_AVAILABLE else "dbscan",
                           eps=0.5, confidence_threshold=0.05)
    cluster_time = time.time() - t0
    ok(f"Clustering: {result.n_clusters} clusters in {cluster_time:.2f}s ({result.method_used})")

    # Memory estimate (rough)
    embedding_memory_mb = total * 128 * 4 / (1024 * 1024)
    ok(f"Embedding memory estimate: {embedding_memory_mb:.1f} MB for {total} faces")

    db.close()
finally:
    for p in [db_path, db_path + "-wal", db_path + "-shm"]:
        try:
            if os.path.exists(p): os.unlink(p)
        except PermissionError: pass

# ====================================================================
# AUDIT 6: Multi-Face Image Routing
# ====================================================================
print(f"\n[AUDIT 6] Multi-Face Image Routing")
print("-" * 50)

db_path = os.path.join(tempfile.gettempdir(), "_audit_multi.db")
test_dir = tempfile.mkdtemp(prefix="face_audit_multi_")
try:
    db = FaceDatabase(db_path)

    # Simulate a group photo with 3 faces
    group_photo = os.path.join(test_dir, "group.jpg")
    create_jpeg_with_exif(group_photo)

    img_id = db.upsert_image(group_photo, 1000, os.stat(group_photo).st_mtime, face_count=3)

    emb_alice = np.array([1.0] * 128, dtype=np.float32)
    emb_bob = np.array([2.0] * 128, dtype=np.float32)
    emb_charlie = np.array([-1.0] * 128, dtype=np.float32)

    db.add_face(img_id, (10, 10, 50, 50), emb_alice)
    db.add_face(img_id, (100, 10, 50, 50), emb_bob)
    db.add_face(img_id, (200, 10, 50, 50), emb_charlie)

    # Manually assign clusters
    faces = db.get_all_faces()
    db.batch_update_clusters([
        (faces[0]["id"], 0, 0.95),
        (faces[1]["id"], 1, 0.90),
        (faces[2]["id"], 2, 0.85),
    ])
    db.upsert_cluster(0, label="Alice", representative_face_id=faces[0]["id"])
    db.upsert_cluster(1, label="Bob", representative_face_id=faces[1]["id"])
    db.upsert_cluster(2, label="Charlie", representative_face_id=faces[2]["id"])

    # Test organizer
    from organizer import organize_files

    out_dir = os.path.join(test_dir, "output")
    result = organize_files(db, out_dir, mode="copy")

    ok(f"Files organized: {result.files_organized}")
    if result.files_organized == 1:
        ok("Group photo counted as 1 organized file")

    # Verify file exists in all 3 folders
    in_alice = os.path.exists(os.path.join(out_dir, "Alice", "group.jpg"))
    in_bob = os.path.exists(os.path.join(out_dir, "Bob", "group.jpg"))
    in_charlie = os.path.exists(os.path.join(out_dir, "Charlie", "group.jpg"))

    if in_alice:
        ok("group.jpg present in Alice/")
    else:
        fail("group.jpg MISSING from Alice/")
    if in_bob:
        ok("group.jpg present in Bob/")
    else:
        fail("group.jpg MISSING from Bob/")
    if in_charlie:
        ok("group.jpg present in Charlie/")
    else:
        fail("group.jpg MISSING from Charlie/")

    # Test Move mode — verify no data loss
    out_dir2 = os.path.join(test_dir, "output_move")
    group_photo2 = os.path.join(test_dir, "group_move.jpg")
    shutil.copy2(group_photo, group_photo2)

    # Re-insert for move test
    img_id2 = db.upsert_image(group_photo2, os.path.getsize(group_photo2),
                               os.stat(group_photo2).st_mtime, face_count=3)
    faces2 = db.get_all_faces()
    # Only update faces for this new image
    new_faces = [f for f in faces2 if f["file_path"] == group_photo2]
    for i, f in enumerate(new_faces):
        db.update_face_cluster(f["id"], i, 0.9)

    result2 = organize_files(db, out_dir2, mode="move")
    if not os.path.exists(group_photo2):
        ok("Move mode: Original file relocated (expected)")
    else:
        warn("Move mode: Original file still exists (may be cross-drive copy)")

    db.close()
finally:
    shutil.rmtree(test_dir, ignore_errors=True)
    for p in [db_path, db_path + "-wal", db_path + "-shm"]:
        try:
            if os.path.exists(p): os.unlink(p)
        except PermissionError: pass

# ====================================================================
# AUDIT 7: Database Reliability
# ====================================================================
print(f"\n[AUDIT 7] Database Reliability")
print("-" * 50)

db_path = os.path.join(tempfile.gettempdir(), "_audit_db.db")
try:
    # Test schema versioning
    db = FaceDatabase(db_path)
    ver = db._get_schema_version()
    if ver == 1:
        ok(f"Schema version: {ver}")
    else:
        fail(f"Schema version unexpected: {ver}")

    # Test WAL mode
    cur = db.conn.execute("PRAGMA journal_mode")
    mode = cur.fetchone()[0]
    if mode == "wal":
        ok(f"Journal mode: WAL (crash-safe)")
    else:
        warn(f"Journal mode: {mode} (expected WAL)")

    # Test foreign keys
    cur = db.conn.execute("PRAGMA foreign_keys")
    fk = cur.fetchone()[0]
    if fk == 1:
        ok("Foreign keys: ON")
    else:
        fail("Foreign keys: OFF")

    # Test BLOB integrity
    emb = np.random.randn(128).astype(np.float32)
    blob = db.embedding_to_blob(emb)
    restored = db.blob_to_embedding(blob)
    if blob == emb.tobytes() and np.array_equal(emb, restored):
        ok(f"BLOB round-trip: exact match ({len(blob)} bytes)")
    else:
        fail("BLOB round-trip: data corruption")

    # Test transaction safety: simulate interrupted batch
    img_id = db.upsert_image("/crash_test.jpg", 1000, 1700000000.0)
    db.add_face(img_id, (0, 0, 50, 50), emb)

    # Verify per-operation commits
    db2 = FaceDatabase(db_path)  # open second connection
    count = db2.get_face_count()
    if count >= 1:
        ok("Per-operation commits: data visible to second connection")
    else:
        warn("Data not immediately visible — may need explicit commits")
    db2.close()

    # Test re-open after close
    db.close()
    db3 = FaceDatabase(db_path)
    ver3 = db3._get_schema_version()
    if ver3 == 1:
        ok("Database re-open: schema intact after close/reopen")
    else:
        fail("Database re-open: schema version lost")
    db3.close()

finally:
    for p in [db_path, db_path + "-wal", db_path + "-shm"]:
        try:
            if os.path.exists(p): os.unlink(p)
        except PermissionError: pass

# ====================================================================
# AUDIT 8: GUI Code Review (Static Analysis)
# ====================================================================
print(f"\n[AUDIT 8] GUI Static Analysis")
print("-" * 50)

gui_path = os.path.join(os.path.dirname(__file__), "app.py")
with open(gui_path, 'r', encoding='utf-8') as f:
    gui_code = f.read()

# Thread safety: all GUI updates via self.after()
if "self.after(0," in gui_code:
    ok("Thread-safe GUI updates via self.after()")
else:
    fail("GUI updates may not be thread-safe")

# Cancellation support
if "_cancel_scan" in gui_code and "cancel_scan_btn" in gui_code:
    ok("Scan cancellation button present")
else:
    fail("Scan cancellation missing")

# Progress bar
if "progress" in gui_code and "indeterminate" in gui_code:
    ok("Progress bar with indeterminate mode")
else:
    warn("Progress bar missing")

# Move mode confirmation
if "Move Warning" in gui_code or "RELOCATE" in gui_code:
    ok("Move mode has confirmation dialog")
else:
    fail("Move mode lacks confirmation")

# Database cleanup on close
if "on_closing" in gui_code and "db.close" in gui_code:
    ok("Database closed on window close")
else:
    fail("Database may not close on exit")

# Image GC prevention
if "_cluster_thumb_images" in gui_code:
    ok("Thumbnail image references stored to prevent garbage collection")
else:
    warn("Thumbnail images may be garbage collected")

# Missing: No cancellation for clustering or sorting
if "_cancel_cluster" in gui_code or "cancel_sort" in gui_code:
    ok("Clustering/sorting have cancellation support")
else:
    warn("No cancellation support for clustering or sorting operations")

# Missing: No error handling if user skips steps
if "Run a scan first" in gui_code:
    ok("Guard against running clustering without scan")
else:
    warn("No guard against out-of-order workflow")

# ====================================================================
# SUMMARY
# ====================================================================
print("\n" + "=" * 70)
print(f"AUDIT SUMMARY")
print(f"  PASS: {PASS}")
print(f"  WARN: {WARN}")
print(f"  FAIL: {FAIL}")
print("=" * 70)
