import cv2
import pickle
import numpy as np
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- LOAD EMBEDDINGS ----------------
with open("face_embeddings.pkl", "rb") as f:
    known_embeddings = pickle.load(f)

# ---------------- INIT FACE MODEL ----------------
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

# ---------------- WEBCAM ----------------
cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

# ---------------- THRESHOLD ----------------
THRESHOLD = 0.6

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        emb = face.embedding.reshape(1, -1)

        name = "Unknown"
        max_sim = 0

        for person_name, embeddings in known_embeddings.items():
            sims = cosine_similarity(emb, embeddings)
            best_sim = np.max(sims)

            if best_sim > max_sim:
                max_sim = best_sim
                name = person_name

        if max_sim < THRESHOLD:
            name = "Unknown"

        x1, y1, x2, y2 = map(int, face.bbox)

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
