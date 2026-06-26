import os
from pathlib import Path
from db import FaceDatabase
from organizer import _calculate_family_archive_destinations

def test_family_archive_routing():
    db_path = "test_routing.db"
    if os.path.exists(db_path):
        os.remove(db_path)
    
    db = FaceDatabase(db_path)
    db._initialize() # ensure schema is created
    
    # Add dummy clusters
    # 0 -> Masud
    # 1 -> Parleen
    # -1 -> Unknown
    # -2 -> Review Needed
    
    db.upsert_cluster(0, "Masud")
    db.upsert_cluster(1, "Parleen")
    
    import numpy as np
    dummy_emb = np.zeros((128,), dtype=np.float32)
    
    # 1. 0 faces -> No Face
    img1 = db.upsert_image("img1_noface.jpg", 0.0, 0, 0)
    
    # 2. 1 recognized -> Individuals/Masud
    img2 = db.upsert_image("img2_masud.jpg", 0.0, 0, 1)
    face1 = db.add_face(img2, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face1, 0)
    
    # 3. 2+ recognized -> Groups/Masud + Parleen
    img3 = db.upsert_image("img3_group.jpg", 0.0, 0, 2)
    face2 = db.add_face(img3, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face2, 0)
    face3 = db.add_face(img3, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face3, 1)
    
    # 4. Recognized + Unknown -> Partial Recognition/Masud
    img4 = db.upsert_image("img4_partial.jpg", 0.0, 0, 2)
    face4 = db.add_face(img4, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face4, 0)
    face5 = db.add_face(img4, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face5, -1)  # unknown
    
    # 5. Any Review Needed -> Review Needed
    img5 = db.upsert_image("img5_review.jpg", 0.0, 0, 2)
    face6 = db.add_face(img5, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face6, 0)
    face7 = db.add_face(img5, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face7, -2)  # review needed
    
    # 6. 0 recognized + Unknown -> Unknown
    img6 = db.upsert_image("img6_unknown.jpg", 0.0, 0, 1)
    face8 = db.add_face(img6, (0,0,10,10), dummy_emb)
    db.update_face_cluster(face8, -1)
    
    destinations = _calculate_family_archive_destinations(db)
    
    expected = {
        "img1_noface.jpg": "No Face",
        "img2_masud.jpg": "Individuals/Masud",
        "img3_group.jpg": "Groups/Masud + Parleen",
        "img4_partial.jpg": "Partial Recognition/Masud",
        "img5_review.jpg": "Review Needed",
        "img6_unknown.jpg": "Unknown"
    }
    
    for f, dest in expected.items():
        actual = destinations.get(f)
        assert actual == dest, f"Expected {dest} for {f}, got {actual}"
        print(f"PASS: {f} -> {actual}")
        
    db.close()
    os.remove(db_path)
    print("All tests passed!")

if __name__ == "__main__":
    test_family_archive_routing()
