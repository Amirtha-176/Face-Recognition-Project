import os
import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis

# Initialize InsightFace
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

KNOWN_FACES_DIR = "known_faces"
OUTPUT_FILE = "face_embeddings.pkl"

embeddings_db = {}

print("🔄 Creating embeddings...")

for person_name in os.listdir(KNOWN_FACES_DIR):
    person_path = os.path.join(KNOWN_FACES_DIR, person_name)

    if not os.path.isdir(person_path):
        continue

    embeddings_db[person_name] = []

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        faces = app.get(img)

        if len(faces) == 0:
            print(f"⚠ No face found in {img_path}")
            continue

        # Take the first detected face
        embedding = faces[0].embedding
        embeddings_db[person_name].append(embedding)

        print(f"✅ Encoded: {person_name}/{img_name}")

# Save embeddings to file
with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(embeddings_db, f)

print(f"\n🎉 Embeddings saved to {OUTPUT_FILE}")
