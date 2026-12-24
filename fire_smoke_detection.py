import cv2
from ultralytics import YOLO

model = YOLO("models/best.pt")

# Use 0 for the default built-in laptop webcam (try 1 if you have an external USB camera)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Unable to access laptop camera")
    exit()

print("Laptop camera connected. Fire and smoke detection started.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to receive video frame")
        continue

    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.35,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("Indoor Fire and Smoke Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()