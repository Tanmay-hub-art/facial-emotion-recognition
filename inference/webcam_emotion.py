import cv2
import numpy as np
import tensorflow as tf
import time
from collections import deque

# ==============================
# PATHS
# ==============================
MODEL_PATH = r"D:\facial emotion\facial_emotion_mnc\model\emotion_model.h5"
FACE_CASCADE_PATH = r"D:\facial emotion\facial_emotion_mnc\haarcascade_frontalface_default.xml"

# ==============================
# LOAD MODEL & FACE DETECTOR
# ==============================
model = tf.keras.models.load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# ==============================
# EMOTION LABELS
# ==============================
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ==============================
# PREDICTION SMOOTHING
# ==============================
pred_queue = deque(maxlen=10)

# ==============================
# FPS SETUP
# ==============================
prev_time = time.time()

# ==============================
# CAMERA SETUP (IMPORTANT)
# ==============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("Press Q to quit")

# ==============================
# MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        # Prediction
        preds = model.predict(face, verbose=0)
        pred_queue.append(preds[0])

        avg_pred = np.mean(pred_queue, axis=0)
        emotion_index = np.argmax(avg_pred)
        confidence = avg_pred[emotion_index] * 100

        label = f"{emotion_labels[emotion_index]} ({confidence:.1f}%)"

        # Draw box & label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # ==============================
    # FPS DISPLAY
    # ==============================
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time))
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {fps}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Real-Time Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# CLEANUP
# ==============================
cap.release()
cv2.destroyAllWindows()
