from ultralytics import YOLO
import cv2
import cvzone
import math
import os

# Create output folder if not exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)
# Set resolution
cap.set(3, 1280)
cap.set(4, 720)

# COCO object class names
classNames = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie",
    "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "sofa", "pottedplant", "bed",
    "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]
frame_count = 0

while True:
    success, img = cap.read()

    if not success:
        print("Failed to access webcam")
        break

    # Run YOLO detection
    results = model(img, stream=True)

    detected_objects = []

    for r in results:
        boxes = r.boxes

        for box in boxes:
             x1, y1, x2, y2 = box.xyxy[0]
             x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

             w, h = x2 - x1, y2 - y1

            # Confidence
             conf = math.ceil((box.conf[0] * 100)) / 100

            # Class name
             cls = int(box.cls[0])
             currentClass = classNames[cls]

             detected_objects.append(currentClass)
             cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

             # Label text
             label = f'{currentClass} {conf}'

             cvzone.putTextRect(
                img,
                label,
                (max(0, x1), max(35, y1)),
                scale=1,
                thickness=1
            )
    cv2.putText(
        img,
        f'Total Objects: {len(detected_objects)}',
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
    key = cv2.waitKey(1)

    if key == ord('s'):
        screenshot_path = f'outputs/detection_{frame_count}.jpg'
        cv2.imwrite(screenshot_path, img)
        print(f'Screenshot saved: {screenshot_path}')
        frame_count += 1

    # Quit on q
    if key == ord('q'):
        break

    cv2.imshow("Real-Time Object Detection", img)
cap.release()
cv2.destroyAllWindows()

