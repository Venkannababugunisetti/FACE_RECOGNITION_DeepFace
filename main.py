import cv2
import numpy as np
from deepface import DeepFace

employee_id = input("Enter Employee ID to verify: ")
registered_image = f"dataset/employees/{employee_id}/{employee_id}.jpg"

print("Loading model...")

# Generate employee embedding once
emp_embedding = DeepFace.represent(
    img_path=registered_image,
    model_name="Facenet512"
)[0]["embedding"]

emp_embedding = np.array(emp_embedding)

# Fast face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Reduce resolution for speed
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

match_count = 0
frame_count = 0

print("Camera started...")

while True:

    ret, frame = cap.read()
    frame_count += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,5)

    if len(faces) == 0:

        cv2.putText(frame,"FACE NOT DETECTED",(30,50),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

        match_count = 0

    else:

        for (x,y,w,h) in faces:

            face = frame[y:y+h, x:x+w]

            # resize face for faster processing
            face = cv2.resize(face,(160,160))

            # run recognition every 3 frames
            if frame_count % 3 == 0:

                try:

                    face_embedding = DeepFace.represent(
                        img_path=face,
                        model_name="Facenet512",
                        enforce_detection=False
                    )[0]["embedding"]

                    face_embedding = np.array(face_embedding)

                    # cosine similarity
                    similarity = np.dot(emp_embedding, face_embedding) / (
                        np.linalg.norm(emp_embedding) *
                        np.linalg.norm(face_embedding)
                    )

                    if similarity > 0.6:

                        match_count += 1

                        cv2.putText(frame,"MATCH",(30,50),
                                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

                    else:

                        match_count = 0

                        cv2.putText(frame,"NOT MATCH",(30,50),
                                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

                except:

                    match_count = 0

    cv2.imshow("Face Verification",frame)

    # if matched twice consecutively
    if match_count >= 2:

        print(1)
        break

    # ESC to exit manually
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()