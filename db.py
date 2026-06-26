"""
Database module for Face Image Sorter.
Manages SQLite schema with versioning, BLOB storage for face embeddings,
and all CRUD operations for images, faces, and clusters.
"""

import sqlite3
import numpy as np
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone


CURRENT_SCHEMA_VERSION = 1


class FaceDatabase:
    """Thread-safe SQLite database for caching face embeddings and cluster assignments."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._in_transaction = threading.local()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._initialize()

    @contextmanager
    def transaction(self):
        """Batch operations within a single transaction for high performance."""
        already_active = getattr(self._in_transaction, "active", False)
        if already_active:
            yield
            return

        with self._lock:
            self._in_transaction.active = True
            try:
                yield
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
            finally:
                self._in_transaction.active = False

    def _commit_if_needed(self):
        """Commit only if we are not inside an explicit transaction."""
        if not getattr(self._in_transaction, "active", False):
            self.conn.commit()

    # ------------------------------------------------------------------
    # Schema Management
    # ------------------------------------------------------------------

    def _initialize(self):
        version = self._get_schema_version()
        if version is None:
            self._create_schema_v1()
        elif version < CURRENT_SCHEMA_VERSION:
            self._migrate(version)

    def _migrate(self, from_version: int):
        """Versioned migration framework for existing databases."""
        with self._lock:
            current = from_version
            while current < CURRENT_SCHEMA_VERSION:
                # E.g., if current == 1: migrate_v1_to_v2() ...
                current += 1
                
            self.conn.execute(
                "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                (current, datetime.now(timezone.utc).isoformat()),
            )
            self._commit_if_needed()

    def _get_schema_version(self) -> int | None:
        try:
            cur = self.conn.execute("SELECT MAX(version) FROM schema_version")
            row = cur.fetchone()
            return row[0] if row and row[0] is not None else None
        except sqlite3.OperationalError:
            return None

    def _create_schema_v1(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS schema_version (
                version     INTEGER PRIMARY KEY,
                applied_at  TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS images (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path     TEXT    UNIQUE NOT NULL,
                file_size     INTEGER NOT NULL,
                modified_time REAL    NOT NULL,
                file_hash     TEXT,
                scanned_at    TEXT    NOT NULL,
                face_count    INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS faces (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                image_id    INTEGER NOT NULL,
                bbox_x      REAL    NOT NULL,
                bbox_y      REAL    NOT NULL,
                bbox_w      REAL    NOT NULL,
                bbox_h      REAL    NOT NULL,
                embedding   BLOB    NOT NULL,
                cluster_id  INTEGER DEFAULT -1,
                confidence  REAL    DEFAULT 0.0,
                FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS clusters (
                id                    INTEGER PRIMARY KEY,
                label                 TEXT,
                representative_face_id INTEGER,
                FOREIGN KEY (representative_face_id) REFERENCES faces(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_faces_image_id   ON faces(image_id);
            CREATE INDEX IF NOT EXISTS idx_faces_cluster_id  ON faces(cluster_id);
            CREATE INDEX IF NOT EXISTS idx_images_file_path  ON images(file_path);
        """)
        self.conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
            (1, datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()

    def _migrate(self, from_version: int):
        """Placeholder for future schema migrations."""
        # Example:
        # if from_version < 2:
        #     self.conn.executescript("ALTER TABLE ...")
        #     self.conn.execute("INSERT INTO schema_version ...")
        #     self.conn.commit()
        pass

    # ------------------------------------------------------------------
    # Embedding Serialization (BLOB, not pickle)
    # ------------------------------------------------------------------

    @staticmethod
    def embedding_to_blob(embedding: np.ndarray) -> bytes:
        """Serialize a numpy float32 vector to raw bytes for SQLite BLOB storage."""
        return embedding.astype(np.float32).tobytes()

    @staticmethod
    def blob_to_embedding(blob: bytes) -> np.ndarray:
        """Deserialize raw bytes back into a numpy float32 vector."""
        return np.frombuffer(blob, dtype=np.float32).copy()

    # ------------------------------------------------------------------
    # Image Operations
    # ------------------------------------------------------------------

    def get_image(self, file_path: str) -> dict | None:
        cur = self.conn.execute(
            "SELECT id, file_path, file_size, modified_time, file_hash, "
            "scanned_at, face_count FROM images WHERE file_path = ?",
            (file_path,),
        )
        row = cur.fetchone()
        if row:
            return {
                "id": row[0],
                "file_path": row[1],
                "file_size": row[2],
                "modified_time": row[3],
                "file_hash": row[4],
                "scanned_at": row[5],
                "face_count": row[6],
            }
        return None

    def is_image_unchanged(
        self, file_path: str, file_size: int, modified_time: float
    ) -> bool:
        """Fast incremental check: skip files whose size + mtime haven't changed."""
        img = self.get_image(file_path)
        if img is None:
            return False
        return (
            img["file_size"] == file_size
            and abs(img["modified_time"] - modified_time) < 0.001
        )

    def upsert_image(
        self,
        file_path: str,
        file_size: int,
        modified_time: float,
        file_hash: str | None = None,
        face_count: int = 0,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            existing = self.get_image(file_path)
            if existing:
                self.conn.execute(
                    "UPDATE images SET file_size=?, modified_time=?, file_hash=?, "
                    "scanned_at=?, face_count=? WHERE id=?",
                    (file_size, modified_time, file_hash, now, face_count, existing["id"]),
                )
                # Nullify any cluster representative references to faces being deleted
                self.conn.execute(
                    "UPDATE clusters SET representative_face_id = NULL "
                    "WHERE representative_face_id IN ("
                    "  SELECT id FROM faces WHERE image_id = ?"
                    ")",
                    (existing["id"],),
                )
                # Remove stale face records — they will be re-inserted
                self.conn.execute("DELETE FROM faces WHERE image_id=?", (existing["id"],))
                self._commit_if_needed()
                return existing["id"]
            else:
                cur = self.conn.execute(
                    "INSERT INTO images "
                    "(file_path, file_size, modified_time, file_hash, scanned_at, face_count) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (file_path, file_size, modified_time, file_hash, now, face_count),
                )
                self._commit_if_needed()
                return cur.lastrowid

    # ------------------------------------------------------------------
    # Face Operations
    # ------------------------------------------------------------------

    def add_face(self, image_id: int, bbox: tuple, embedding: np.ndarray) -> int:
        blob = self.embedding_to_blob(embedding)
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO faces (image_id, bbox_x, bbox_y, bbox_w, bbox_h, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (image_id, bbox[0], bbox[1], bbox[2], bbox[3], blob),
            )
            self._commit_if_needed()
            return cur.lastrowid

    def get_all_images(self) -> list[dict]:
        """Return all images."""
        cursor = self.conn.execute("SELECT id, file_path FROM images")
        return [{"id": row[0], "file_path": row[1]} for row in cursor.fetchall()]

    def get_all_faces(self) -> list[dict]:
        cur = self.conn.execute(
            "SELECT f.id, f.image_id, f.bbox_x, f.bbox_y, f.bbox_w, f.bbox_h, "
            "f.embedding, f.cluster_id, f.confidence, i.file_path "
            "FROM faces f JOIN images i ON f.image_id = i.id"
        )
        results = []
        for row in cur:
            results.append(
                {
                    "id": row[0],
                    "image_id": row[1],
                    "bbox": (row[2], row[3], row[4], row[5]),
                    "embedding": self.blob_to_embedding(row[6]),
                    "cluster_id": row[7],
                    "confidence": row[8],
                    "file_path": row[9],
                }
            )
        return results

    def update_face_cluster(
        self, face_id: int, cluster_id: int, confidence: float = 0.0
    ):
        with self._lock:
            self.conn.execute(
                "UPDATE faces SET cluster_id=?, confidence=? WHERE id=?",
                (cluster_id, confidence, face_id),
            )
            self._commit_if_needed()

    def batch_update_clusters(self, updates: list[tuple[int, int, float]]):
        """Batch update cluster assignments.  Each tuple: (face_id, cluster_id, confidence)."""
        with self._lock:
            self.conn.executemany(
                "UPDATE faces SET cluster_id=?, confidence=? WHERE id=?",
                [(cid, conf, fid) for fid, cid, conf in updates],
            )
            self._commit_if_needed()

    # ------------------------------------------------------------------
    # Cluster Operations
    # ------------------------------------------------------------------

    def upsert_cluster(
        self,
        cluster_id: int,
        label: str | None = None,
        representative_face_id: int | None = None,
    ):
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO clusters (id, label, representative_face_id) "
                "VALUES (?, ?, ?)",
                (cluster_id, label, representative_face_id),
            )
            self._commit_if_needed()

    def rename_cluster(self, cluster_id: int, label: str):
        with self._lock:
            self.conn.execute(
                "UPDATE clusters SET label=? WHERE id=?", (label, cluster_id)
            )
            self._commit_if_needed()

    def merge_clusters(self, source_id: int, target_id: int):
        """Merge source cluster into target cluster."""
        with self._lock:
            self.conn.execute(
                "UPDATE faces SET cluster_id=? WHERE cluster_id=?",
                (target_id, source_id),
            )
            self.conn.execute("DELETE FROM clusters WHERE id=?", (source_id,))
            self._commit_if_needed()

    def get_clusters(self) -> list[dict]:
        cur = self.conn.execute(
            "SELECT c.id, c.label, c.representative_face_id, "
            "COUNT(f.id) AS face_count "
            "FROM clusters c "
            "LEFT JOIN faces f ON f.cluster_id = c.id "
            "GROUP BY c.id ORDER BY face_count DESC"
        )
        return [
            {
                "id": row[0],
                "label": row[1],
                "representative_face_id": row[2],
                "face_count": row[3],
            }
            for row in cur
        ]

    def get_faces_for_cluster(self, cluster_id: int) -> list[dict]:
        cur = self.conn.execute(
            "SELECT f.id, f.image_id, f.bbox_x, f.bbox_y, f.bbox_w, f.bbox_h, "
            "f.confidence, i.file_path "
            "FROM faces f JOIN images i ON f.image_id = i.id "
            "WHERE f.cluster_id = ?",
            (cluster_id,),
        )
        return [
            {
                "id": row[0],
                "image_id": row[1],
                "bbox": (row[2], row[3], row[4], row[5]),
                "confidence": row[6],
                "file_path": row[7],
            }
            for row in cur
        ]

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_image_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]

    def get_face_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]

    def get_noise_count(self) -> int:
        """Faces assigned to cluster -1 (unknown)."""
        return self.conn.execute(
            "SELECT COUNT(*) FROM faces WHERE cluster_id = -1"
        ).fetchone()[0]

    def get_review_count(self) -> int:
        """Faces assigned to cluster -2 (review needed)."""
        return self.conn.execute(
            "SELECT COUNT(*) FROM faces WHERE cluster_id = -2"
        ).fetchone()[0]

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def clear_clusters(self):
        with self._lock:
            self.conn.execute("UPDATE faces SET cluster_id = -1, confidence = 0.0")
            self.conn.execute("DELETE FROM clusters")
            self._commit_if_needed()

    def close(self):
        self.conn.close()
