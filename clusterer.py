"""
Clustering module for Face Image Sorter.
HDBSCAN is the default; DBSCAN is an explicit fallback.
Includes confidence scoring and automatic routing of uncertain
faces to a 'Review Needed' category (cluster_id = -2).
"""

import numpy as np
from db import FaceDatabase
from utils import CancelledError

# scikit-learn >= 1.3 ships HDBSCAN natively
try:
    from sklearn.cluster import HDBSCAN

    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False

from sklearn.cluster import DBSCAN


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

class ClusterResult:
    def __init__(self):
        self.n_clusters: int = 0
        self.n_noise: int = 0        # cluster_id == -1  (unknown)
        self.n_review: int = 0       # cluster_id == -2  (low confidence)
        self.method_used: str = ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def cluster_faces(
    db: FaceDatabase,
    *,
    method: str = "hdbscan",
    min_cluster_size: int = 2,
    min_samples: int = 2,
    eps: float = 0.3,
    confidence_threshold: float = 0.10,
    progress_callback=None,
    cancel_event=None,
) -> ClusterResult:
    """
    Cluster all face embeddings in the database.

    Parameters
    ----------
    method : "hdbscan" | "dbscan"
        Clustering algorithm.  HDBSCAN is recommended.
    min_cluster_size : int
        HDBSCAN parameter — minimum faces to form a person cluster.
    min_samples : int
        Shared parameter — core-point density.
    eps : float
        DBSCAN parameter — neighbourhood radius (ignored by HDBSCAN).
    confidence_threshold : float
        Faces whose clustering probability falls below this value
        are routed to 'Review Needed' (cluster_id = -2).
    """

    def _log(msg: str):
        if progress_callback:
            progress_callback(msg)

    result = ClusterResult()

    # ---- Load embeddings from the database ----
    faces = db.get_all_faces()
    if not faces:
        _log("No faces in database — nothing to cluster.")
        return result

    if cancel_event and cancel_event.is_set():
        raise CancelledError("Clustering cancelled by user.")

    _log(f"Clustering {len(faces)} face embeddings…")

    embeddings = np.array([f["embedding"] for f in faces])
    face_ids = [f["id"] for f in faces]

    # L2-normalise so Euclidean distance ≈ cosine distance
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings_norm = embeddings / norms

    # ---- Choose algorithm ----
    labels: np.ndarray
    probabilities: np.ndarray

    if method == "hdbscan":
        if not HDBSCAN_AVAILABLE:
            _log(
                "⚠ HDBSCAN unavailable (requires scikit-learn ≥ 1.3).  "
                "Upgrade with:  pip install -U scikit-learn\n"
                "Falling back to DBSCAN — this is an explicit fallback, "
                "not a silent switch."
            )
            method = "dbscan"
        else:
            _log("Using HDBSCAN clustering (recommended)…")
            clusterer = HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="euclidean",
                store_centers="centroid",
                copy=True,
            )
            
            if cancel_event and cancel_event.is_set():
                raise CancelledError("Clustering cancelled by user.")
                
            clusterer.fit(embeddings_norm)
            
            if cancel_event and cancel_event.is_set():
                raise CancelledError("Clustering cancelled by user.")
                
            labels = clusterer.labels_
            probabilities = clusterer.probabilities_
            result.method_used = "HDBSCAN"

    if method == "dbscan":
        _log("Using DBSCAN clustering…")
        clusterer = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="euclidean",
        )
        
        if cancel_event and cancel_event.is_set():
            raise CancelledError("Clustering cancelled by user.")
            
        labels = clusterer.fit_predict(embeddings_norm)
        
        if cancel_event and cancel_event.is_set():
            raise CancelledError("Clustering cancelled by user.")

        # Synthesise confidence: 1 − (dist_to_centroid / p90_dist_in_cluster)
        probabilities = np.zeros(len(labels), dtype=np.float64)
        for lbl in set(labels):
            if lbl == -1:
                continue
            mask = labels == lbl
            centre = embeddings_norm[mask].mean(axis=0)
            dists = np.linalg.norm(embeddings_norm[mask] - centre, axis=1)
            p90_d = np.percentile(dists, 90) if len(dists) > 0 else 0.0
            p90_d = p90_d if p90_d > 0 else 1.0
            
            # Normalize and clip to [0.0, 1.0]
            cluster_probs = 1.0 - (dists / p90_d)
            probabilities[mask] = np.clip(cluster_probs, 0.0, 1.0)
            
        result.method_used = "DBSCAN"

    # ---- Clear previous clustering state ----
    db.clear_clusters()

    # ---- Assign labels with confidence routing ----
    updates: list[tuple[int, int, float]] = []
    unique_clusters: set[int] = set()

    for face_id, label, prob in zip(face_ids, labels, probabilities):
        cid = int(label)
        conf = float(prob)

        if cid == -1:
            # Noise / unknown
            result.n_noise += 1
        elif conf < confidence_threshold:
            # Low-confidence → review needed
            cid = -2
            result.n_review += 1
        else:
            unique_clusters.add(cid)

        updates.append((face_id, cid, conf))

    db.batch_update_clusters(updates)

    # ---- Create cluster records with a representative face ----
    for cid in sorted(unique_clusters):
        cluster_faces_info = [
            (fid, conf) for fid, c, conf in updates if c == cid
        ]
        # Representative = highest-confidence face
        rep_id = max(cluster_faces_info, key=lambda x: x[1])[0]
        db.upsert_cluster(cid, representative_face_id=rep_id)

    result.n_clusters = len(unique_clusters)

    _log(
        f"Clustering complete — "
        f"{result.n_clusters} people found, "
        f"{result.n_noise} unknown, "
        f"{result.n_review} sent to review"
    )
    return result
