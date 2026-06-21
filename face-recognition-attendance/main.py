import cv2
import face_recognition
import numpy as np
import pandas as pd
from datetime import datetime
from playsound import playsound
import os

# Load images
path = "images"
images = []
classNames = []

for file in os.listdir(path):
    img = cv2.imread(f"{path}/{file}")
    images.append(img)
    classNames.append(os.path.splitext(file)[0])

# Encode faces
def find_encodings(images):
    encodes = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodes.append(encode)
    return encodes

encodeListKnown = find_encodings(images)

# Mark attendance
def mark_attendance(name):
    df = pd.read_csv("attendance.csv")

    if name not in df.values:
        now = datetime.now()
        dt = now.strftime("%Y-%m-%d %H:%M:%S")

        with open("attendance.csv", "a") as f:
            f.write(f"{name},{dt}\n")

        print(f"Attendance marked for {name}")
        os.system("afplay sound.wav")

# Webcam
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, name, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            mark_attendance(name)

    cv2.imshow("Attendance System", img)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()