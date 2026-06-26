"""
Smoke test for Face Image Sorter.
Verifies that all modules import, the database works, embeddings
serialize correctly, and clustering runs without errors.
"""

import sys
import os
import tempfile
import numpy as np

# ---- 1. Module imports ----
print("=" * 60)
print("SMOKE TEST — Face Image Sorter")
print("=" * 60)

print("\n[1/7] Importing modules…")
try:
    from db import FaceDatabase
    print("  ✓ db")
    from models import FaceDetector, FaceRecognizer, ensure_models, MODELS
    print("  ✓ models")
    from scanner import Scanner, ScanResult
    print("  ✓ scanner")
    from clusterer import cluster_faces, HDBSCAN_AVAILABLE, ClusterResult
    print("  ✓ clusterer")
    from organizer import organize_files, OrganizeResult
    print("  ✓ organizer")
    import cv2
    print(f"  ✓ OpenCV {cv2.__version__}")
    import sklearn
    print(f"  ✓ scikit-learn {sklearn.__version__}")
    import customtkinter
    print(f"  ✓ customtkinter {customtkinter.__version__}")
    from PIL import Image
    print(f"  ✓ Pillow")
except ImportError as e:
    print(f"  ✗ Import failed: {e}")
    sys.exit(1)

# ---- 2. HDBSCAN availability ----
print(f"\n[2/7] HDBSCAN available: {HDBSCAN_AVAILABLE}")
if HDBSCAN_AVAILABLE:
    from sklearn.cluster import HDBSCAN
    print("  ✓ sklearn.cluster.HDBSCAN imported")
else:
    print("  ⚠ HDBSCAN not available — DBSCAN fallback will be used")

# ---- 3. Database operations ----
print("\n[3/7] Testing database…")
db_path = os.path.join(tempfile.gettempdir(), "_face_sorter_test.db")
try:
    db = FaceDatabase(db_path)

    # Verify schema version
    ver = db._get_schema_version()
    assert ver == 1, f"Expected schema v1, got {ver}"
    print(f"  ✓ Schema version: {ver}")

    # Insert an image
    img_id = db.upsert_image("/test/photo.jpg", 12345, 1700000000.0, face_count=2)
    assert img_id > 0
    print(f"  ✓ Image inserted (id={img_id})")

    # Incremental check
    assert db.is_image_unchanged("/test/photo.jpg", 12345, 1700000000.0)
    assert not db.is_image_unchanged("/test/photo.jpg", 99999, 1700000000.0)
    print("  ✓ Incremental change detection works")

    # Embedding round-trip (BLOB, not pickle)
    original = np.random.randn(128).astype(np.float32)
    blob = db.embedding_to_blob(original)
    restored = db.blob_to_embedding(blob)
    assert isinstance(blob, bytes)
    assert len(blob) == 128 * 4  # float32 = 4 bytes
    assert np.allclose(original, restored, atol=1e-7)
    print(f"  ✓ Embedding BLOB round-trip: {len(blob)} bytes, exact match")

    # Insert faces
    face_id1 = db.add_face(img_id, (10.0, 20.0, 50.0, 50.0), original)
    face_id2 = db.add_face(img_id, (100.0, 20.0, 50.0, 50.0), np.random.randn(128).astype(np.float32))
    print(f"  ✓ Faces inserted (ids={face_id1}, {face_id2})")

    # Retrieve faces
    faces = db.get_all_faces()
    assert len(faces) == 2
    assert faces[0]["embedding"].shape == (128,)
    print(f"  ✓ Retrieved {len(faces)} faces with embeddings")

    # Cluster operations
    db.upsert_cluster(0, label="TestPerson", representative_face_id=face_id1)
    clusters = db.get_clusters()
    assert len(clusters) >= 1
    print(f"  ✓ Cluster created and retrieved")

    # Merge
    db.upsert_cluster(1, label="Other")
    db.batch_update_clusters([(face_id1, 0, 0.95), (face_id2, 1, 0.80)])
    db.merge_clusters(1, 0)
    merged_faces = db.get_faces_for_cluster(0)
    assert len(merged_faces) == 2
    print(f"  ✓ Cluster merge works (2 faces in merged cluster)")

    # Rename
    db.rename_cluster(0, "Mom")
    clusters = db.get_clusters()
    assert clusters[0]["label"] == "Mom"
    print(f"  ✓ Cluster rename works")

    # Stats
    print(f"  ✓ Image count: {db.get_image_count()}")
    print(f"  ✓ Face count: {db.get_face_count()}")

    db.close()
    print("  ✓ Database closed cleanly")

finally:
    if os.path.exists(db_path):
        os.unlink(db_path)
    wal = db_path + "-wal"
    shm = db_path + "-shm"
    if os.path.exists(wal):
        os.unlink(wal)
    if os.path.exists(shm):
        os.unlink(shm)

# ---- 4. OpenCV FaceDetectorYN availability ----
print("\n[4/7] Testing OpenCV DNN modules…")
assert hasattr(cv2, "FaceDetectorYN"), "FaceDetectorYN not available"
print("  ✓ cv2.FaceDetectorYN available")
assert hasattr(cv2, "FaceRecognizerSF"), "FaceRecognizerSF not available"
print("  ✓ cv2.FaceRecognizerSF available")

# ---- 5. Clustering with synthetic data ----
print("\n[5/7] Testing clustering with synthetic embeddings…")
db_path2 = os.path.join(tempfile.gettempdir(), "_face_sorter_cluster_test.db")
try:
    db2 = FaceDatabase(db_path2)

    # Create 3 synthetic "people" with 5 faces each
    np.random.seed(42)
    centers = [np.random.randn(128).astype(np.float32) for _ in range(3)]

    for person_idx, center in enumerate(centers):
        for face_idx in range(5):
            noise = np.random.randn(128).astype(np.float32) * 0.05
            emb = center + noise
            img_id = db2.upsert_image(
                f"/test/person{person_idx}_photo{face_idx}.jpg",
                1000 + face_idx, 1700000000.0 + face_idx
            )
            db2.add_face(img_id, (0, 0, 50, 50), emb)

    total_faces = db2.get_face_count()
    assert total_faces == 15
    print(f"  ✓ Created {total_faces} synthetic faces (3 people × 5 photos)")

    # Run clustering
    result = cluster_faces(db2, method="hdbscan" if HDBSCAN_AVAILABLE else "dbscan",
                           eps=0.5, confidence_threshold=0.05,
                           progress_callback=lambda m: None)

    print(f"  ✓ Clustering method: {result.method_used}")
    print(f"  ✓ Clusters found: {result.n_clusters}")
    print(f"  ✓ Noise faces: {result.n_noise}")
    print(f"  ✓ Review needed: {result.n_review}")
    assert result.n_clusters >= 2, f"Expected ≥2 clusters, got {result.n_clusters}"
    print(f"  ✓ Clustering test PASSED")

    db2.close()
finally:
    for p in [db_path2, db_path2 + "-wal", db_path2 + "-shm"]:
        if os.path.exists(p):
            os.unlink(p)

# ---- 6. Model registry ----
print("\n[6/7] Model registry check…")
for key, info in MODELS.items():
    print(f"  • {key}: {info['filename']}")
    assert info["url"].startswith("https://")
print("  ✓ Model URLs valid")

# ---- 7. Organizer helpers ----
print("\n[7/7] Testing organizer helpers…")
from organizer import _unique_path
from pathlib import Path

test_dir = Path(tempfile.gettempdir()) / "_face_sorter_org_test"
test_dir.mkdir(exist_ok=True)
try:
    # Test unique path generation
    f1 = test_dir / "photo.jpg"
    assert _unique_path(f1) == f1  # doesn't exist yet

    f1.touch()
    assert _unique_path(f1) == test_dir / "photo_1.jpg"

    (test_dir / "photo_1.jpg").touch()
    assert _unique_path(f1) == test_dir / "photo_2.jpg"
    print("  ✓ Unique path generation works")
finally:
    import shutil
    shutil.rmtree(test_dir, ignore_errors=True)

# ---- Summary ----
print("\n" + "=" * 60)
print("ALL SMOKE TESTS PASSED ✅")
print("=" * 60)
print(f"\nPython:        {sys.version}")
print(f"OpenCV:        {cv2.__version__}")
print(f"scikit-learn:  {sklearn.__version__}")
print(f"HDBSCAN:       {'available' if HDBSCAN_AVAILABLE else 'unavailable (DBSCAN fallback)'}")
print(f"CustomTkinter: {customtkinter.__version__}")
print(f"\nReady to launch:  python app.py")
