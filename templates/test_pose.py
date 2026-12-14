
from ultralytics import YOLO
import cv2
import os

print("Loading YOLO Pose Model...")

model = YOLO("yolo11n-pose.pt")

video_path = os.path.join(
    "static", "videos", "women_safety.mp4"
)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Women Safety video not found!")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# First frame black/empty இருந்தால் middle frame எடுக்கும்
cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)

success, frame = cap.read()

if success:
    results = model.predict(
        frame,
        conf=0.25,
        verbose=False
    )

    output = results[0].plot()

    cv2.imshow(
        "GuardianX - YOLO Pose Detection",
        output
    )

    print("Pose Detection Completed!")
    print("Press Q to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Unable to read video frame!")

cap.release()
