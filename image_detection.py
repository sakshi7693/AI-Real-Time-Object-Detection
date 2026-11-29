import cv2
from ultralytics import YOLO
from pathlib import Path

# Load YOLO11 model
model = YOLO("yolo11n.pt")

# Image path
image_path = "sample_images/test.jpg"

if not Path(image_path).exists():
    raise FileNotFoundError("Image not found!")

# Detect objects
results = model(image_path, conf=0.40)

# Draw bounding boxes
output = results[0].plot()

# Save output
Path("output").mkdir(exist_ok=True)
cv2.imwrite("output/detected_image.jpg", output)

# Print detected objects
for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print(
        f"{model.names[class_id]}: {confidence:.2%}"
    )

# Display result
cv2.imshow("Object Detection", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
