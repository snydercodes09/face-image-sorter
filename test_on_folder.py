import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import threading
import time
from collections import Counter
from pathlib import Path

# Add project root to path
sys.path.insert(0, r"D:\codebay\face-image-sorter")

from db import FaceDatabase
from scanner import Scanner
from clusterer import cluster_faces
from organizer import _calculate_family_archive_destinations

def test_folder(target_folder: str):
    db_path = "test_run.db"
    if os.path.exists(db_path):
        os.remove(db_path)
        
    db = FaceDatabase(db_path)
    
    print(f"--- Testing on folder: {target_folder} ---")
    
    scanner = Scanner(db, progress_callback=lambda msg: print("SCAN:", msg))
    scanner.load_models()
    
    print("\n[1] Scanning...")
    start_time = time.time()
    scan_result = scanner.scan_directory(target_folder)
    scan_time = time.time() - start_time
    
    print(f"Scan complete in {scan_time:.2f}s")
    print(f"  Files processed: {scan_result.processed}")
    print(f"  Faces found: {scan_result.faces_found}")
    
    if scan_result.faces_found == 0:
        print("No faces found. Exiting.")
        return
        
    print("\n[2] Clustering...")
    start_time = time.time()
    cluster_result = cluster_faces(db, min_cluster_size=2, progress_callback=lambda msg: print("CLUSTER:", msg))
    cluster_time = time.time() - start_time
    
    print(f"Clustering complete in {cluster_time:.2f}s")
    print(f"  Clusters found: {cluster_result.n_clusters}")
    print(f"  Noise (Unknown): {cluster_result.n_noise}")
    print(f"  Review Needed: {cluster_result.n_review}")
    
    print("\n[3] Calculating Routing...")
    dests = _calculate_family_archive_destinations(db)
    
    counts = Counter(dests.values())
    print("\nRouting Summary:")
    for dest, count in counts.most_common():
        print(f"  {dest}: {count} files")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_folder(sys.argv[1])
    else:
        print("Provide a folder path.")
