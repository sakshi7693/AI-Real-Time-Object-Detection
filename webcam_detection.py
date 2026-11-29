import cv2
from ultralytics import YOLO

# Load YOLO11 pretrained model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not found!")
    exit()

print("Real-Time Object Detection Started")
print("Press Q to stop")

try:
    while True:
        success, frame = cap.read()

        if not success:
            break

        # Detect objects
        results = model(frame, conf=0.40, verbose=False)

        # Draw bounding boxes
        annotated_frame = results[0].plot()

        # Display output
        cv2.imshow("YOLO11 Object Detection", annotated_frame)

        # Exit on Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
