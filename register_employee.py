import cv2
import os

employee_id = input("Enter Employee ID: ")

folder = f"dataset/employees/{employee_id}"
os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)

print("Press S to capture image")

count = 0

while True:

    ret, frame = cap.read()
    cv2.imshow("Register Face", frame)

    key = cv2.waitKey(1)

    if key == ord("s"):
        img_path = f"{folder}/{employee_id}.jpg"
        cv2.imwrite(img_path, frame)
        print("Image Saved")
        break

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()