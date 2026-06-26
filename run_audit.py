import os
import shutil
import time
from pathlib import Path
import cv2
import numpy as np

# Use venv Python to run this!
try:
    from sklearn.datasets import fetch_lfw_people
except ImportError:
    print("Please run this script inside the venv.")
    exit(1)

from db import FaceDatabase
from scanner import Scanner
from clusterer import cluster_faces, HDBSCAN_AVAILABLE
from organizer import organize_family_archive

def build_dataset(base_dir: Path):
    """Builds a realistic dataset from LFW."""
    print("Fetching LFW dataset (this may take a moment)...")
    lfw = fetch_lfw_people(min_faces_per_person=40, resize=1.0)
    
    src_dir = base_dir / "source_photos"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_dir.mkdir(parents=True)
    
    # We will pick top 5 people, 10 images each
    # Plus generate some "Groups" by pasting images horizontally
    # Plus generate some "Unknowns" by adding heavy noise
    
    target_names = lfw.target_names
    counts = np.bincount(lfw.target)
    top_indices = np.argsort(counts)[::-1][:5]
    
    selected_images = {idx: [] for idx in top_indices}
    
    for i, target in enumerate(lfw.target):
        if target in top_indices and len(selected_images[target]) < 15:
            # Convert float32 image [0, 1] to uint8 [0, 255] BGR
            # LFW is actually grayscale or RGB depending on fetch params, default is gray.
            # let's check shape
            img = lfw.images[i]
            if len(img.shape) == 2:
                img_bgr = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            else:
                img_bgr = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            selected_images[target].append(img_bgr)
            
    print("Saving individual photos...")
    for target, imgs in selected_images.items():
        person_name = target_names[target].replace(' ', '_')
        for i, img in enumerate(imgs[:10]):
            cv2.imwrite(str(src_dir / f"{person_name}_{i}.jpg"), img)
            
    print("Saving group photos...")
    # Make a few group photos
    p1 = target_names[top_indices[0]].replace(' ', '_')
    p2 = target_names[top_indices[1]].replace(' ', '_')
    p3 = target_names[top_indices[2]].replace(' ', '_')
    
    for i in range(5):
        # pair of p1 and p2
        img1 = selected_images[top_indices[0]][10+i]
        img2 = selected_images[top_indices[1]][10+i]
        
        # Ensure same height for concatenation
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        h = max(h1, h2)
        
        # Resize to same height
        img1_r = cv2.resize(img1, (int(w1 * h/h1), h))
        img2_r = cv2.resize(img2, (int(w2 * h/h2), h))
        
        group_img = np.hstack([img1_r, img2_r])
        cv2.imwrite(str(src_dir / f"Group_{p1}_{p2}_{i}.jpg"), group_img)
        
        # Triplet: p1, p2, p3
        if i < 2:
            img3 = selected_images[top_indices[2]][10+i]
            img3_r = cv2.resize(img3, (int(img3.shape[1] * h/img3.shape[0]), h))
            group3_img = np.hstack([img1_r, img2_r, img3_r])
            cv2.imwrite(str(src_dir / f"Group_{p1}_{p2}_{p3}_{i}.jpg"), group3_img)

    print("Saving unknown / noisy photos...")
    for i in range(3):
        # create noisy image
        img = selected_images[top_indices[3]][10+i].copy()
        noise = np.random.randint(0, 150, img.shape, dtype='uint8')
        img_noisy = cv2.add(img, noise)
        cv2.imwrite(str(src_dir / f"Noisy_{i}.jpg"), img_noisy)

    print(f"Dataset built in {src_dir}")
    return src_dir, target_names[top_indices]

def run_audit():
    base_dir = Path("audit_run")
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir()
    
    src_dir, top_names = build_dataset(base_dir)
    db_path = str(base_dir / "audit.db")
    output_dir = str(base_dir / "Sorted")
    
    db = FaceDatabase(db_path)
    db._initialize()
    
    # 1. SCAN
    print("\n--- Scanning ---")
    t0 = time.time()
    scanner = Scanner(db)
    # The scanner requires a progress callback
    def progress(m): pass
    scanner.scan_directory(str(src_dir), progress_callback=progress)
    t1 = time.time()
    print(f"Scan completed in {t1-t0:.2f} seconds")
    
    # 2. CLUSTER
    print("\n--- Clustering ---")
    db.clear_clusters()
    method = "hdbscan" if HDBSCAN_AVAILABLE else "dbscan"
    cluster_faces(db, method=method, progress_callback=progress)
    t2 = time.time()
    
    clusters = db.get_clusters()
    print(f"Clustering ({method}) generated {len(clusters)} clusters.")
    
    # Analyze false splits/merges roughly by looking at cluster names based on filenames
    print("\n--- Cluster Analysis ---")
    faces = db.get_all_faces()
    # image_id -> filename
    images = db.get_all_images()
    img_map = {i["id"]: i["file_path"] for i in images}
    
    cluster_contents = {}
    for f in faces:
        c_id = f["cluster_id"]
        img_path = img_map[f["image_id"]]
        name = Path(img_path).stem
        cluster_contents.setdefault(c_id, []).append(name)
        
    for c_id, members in sorted(cluster_contents.items()):
        if c_id < 0:
            print(f"Cluster {c_id} ({'Unknown' if c_id == -1 else 'Review Needed'}): {len(members)} faces")
        else:
            # Just print a few to see if they are mixed
            print(f"Cluster {c_id}: {len(members)} faces. Samples: {members[:3]}")
    
    # 3. MOCK NAMING
    # Let's map cluster 0 to Person_A, etc.
    for i, c in enumerate(clusters):
        if c["id"] >= 0:
            db.rename_cluster(c["id"], f"Person_{i}")
    
    # 4. ORGANIZE (Family Archive)
    print("\n--- Organizing ---")
    t3 = time.time()
    res = organize_family_archive(db, output_dir, mode="copy", progress_callback=progress)
    t4 = time.time()
    print(f"Organization completed in {t4-t3:.2f} seconds")
    
    # 5. AUDIT REPORT
    print("\n================== AUDIT REPORT ==================")
    print(f"Total Source Photos : {len(list(src_dir.glob('*.jpg')))}")
    print(f"Total Organized     : {res.files_organized}")
    print(f"Errors              : {len(res.errors)}")
    print(f"Scan Time           : {t1-t0:.2f}s")
    print(f"Cluster Time        : {t2-t1:.2f}s")
    print(f"Sort Time           : {t4-t3:.2f}s")
    
    print("\nDestinations:")
    for d in Path(output_dir).rglob('*'):
        if d.is_dir():
            files = list(d.glob('*.jpg'))
            if files:
                print(f"  {d.relative_to(output_dir)}/ : {len(files)} files")
                
    db.close()

if __name__ == "__main__":
    run_audit()
