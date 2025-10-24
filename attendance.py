
import face_recognition
import cv2
import numpy as np
import os
from datetime import datetime
import csv

# ----------- CONFIG -------------
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
TOLERANCE = 0.6
FRAME_THICKNESS = 3
FONT_THICKNESS = 2
MODEL = "hog"  # "cnn" is more accurate but slower
# --------------------------------

print("🔍 Loading known faces...")

known_faces = []
known_names = []

# Load known faces
for filename in os.listdir(KNOWN_FACES_DIR):
    if filename.lower().endswith((".jpg", ".png", ".jpeg")):
        path = os.path.join(KNOWN_FACES_DIR, filename)
        image = face_recognition.load_image_file(path)
        encodings = face_recognition.face_encodings(image)
        if len(encodings) > 0:
            known_faces.append(encodings[0])
            known_names.append(os.path.splitext(filename)[0].upper())

print(f"✅ Loaded faces: {known_names}")

# Initialize webcam
video = cv2.VideoCapture(0)
print("🎦 Webcam started. Press 'Q' to quit.")

# Make sure attendance file exists
if not os.path.isfile(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Time"])

def mark_attendance(name):
    with open(ATTENDANCE_FILE, "r+", newline="") as f:
        existing = [row[0] for row in csv.reader(f)]
        if name not in existing:
            now = datetime.now().strftime("%H:%M:%S")
            writer = csv.writer(f)
            writer.writerow([name, now])
            print(f"📝 Attendance marked for {name} at {now}")

try:
    while True:
        ret, frame = video.read()
        if not ret:
            break

        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small_frame, model=MODEL)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        print(f"🧩 Faces detected: {len(face_encodings)}")

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_faces, face_encoding, TOLERANCE)
            name = "Unknown"

            if len(known_faces) > 0:
                face_distances = face_recognition.face_distance(known_faces, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_names[best_match_index]
                    mark_attendance(name)

            print(f"{'✅ Matched with:' if name != 'Unknown' else '❌ Unknown face detected'} {name}")

            # Draw rectangle around face
            top, right, bottom, left = [v*4 for v in face_location]
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, FRAME_THICKNESS)
            cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, FONT_THICKNESS)

        cv2.imshow("Attendance System", frame)

        # Press 'Q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    video.release()
    cv2.destroyAllWindows()
    print("👋 Attendance system closed.")
