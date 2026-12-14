
from flask import Flask, render_template, Response, jsonify
from ultralytics import YOLO
import cv2
import os
import math
import time
import mediapipe as mp

app = Flask(__name__)

# ---------------------------------------
# LOAD AI MODELS
# ---------------------------------------

model = YOLO("yolo11n.pt")
pose_model = YOLO("yolo11n-pose.pt")

# ---------------------------------------
# VIDEO PATHS
# ---------------------------------------

VIDEO_PATH = os.path.join(
    app.static_folder, "videos", "bus_passengers.mp4"
)

BOARDING_VIDEO_PATH = os.path.join(
    app.static_folder, "videos", "boarding_alighting.mp4"
)

DROWSINESS_VIDEO_PATH = os.path.join(
    app.static_folder, "videos", "driver_drowsiness.mp4"
)

WOMEN_SAFETY_VIDEO_PATH = os.path.join(
    app.static_folder, "videos", "women_safety.mp4"
)

BUS_CAPACITY = 60

# ---------------------------------------
# PASSENGER COUNTING SETTINGS
# ---------------------------------------

SCAN_FRAME_INTERVAL = 15
DETECTION_IMAGE_SIZE = 640
CONFIDENCE = 0.35

# ---------------------------------------
# BOARDING & ALIGHTING SETTINGS
# ---------------------------------------

TRACKING_CONFIDENCE = 0.25
LINE_POSITION_RATIO = 0.50
CROSSING_TOLERANCE = 8
INITIAL_EXIT_WINDOW_FRAMES = 10

boarding_stats = {
    "entry": 0,
    "exit": 0,
    "passenger_count": 0
}

# ---------------------------------------
# DRIVER DROWSINESS SETTINGS
# ---------------------------------------

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.20
CLOSED_SECONDS = 2

drowsiness_stats = {
    "eye_status": "Waiting",
    "closed_duration": 0,
    "alert": False,
    "monitoring": "Ready"
}

drowsiness_face_mesh = mp.solutions.face_mesh

# ---------------------------------------
# WOMEN SAFETY SETTINGS
# ---------------------------------------

# Preliminary pose and proximity signal only.
# It cannot confirm physical contact or harassment.

WOMEN_SIGNAL_FRAMES = 8
WOMEN_ALERT_COOLDOWN = 10
POSE_CONFIDENCE = 0.35

women_safety_stats = {
    "video_status": "Ready",
    "detection_type": "Body Pose and Proximity Analysis",
    "incident_status": "No Signal",
    "alert_status": "Inactive",
    "alert_count": 0,
    "monitoring": "Ready",
    "last_alert": "None",
    "review_message": "No possible close-contact signal detected."
}

women_pair_streaks = {}
women_last_alert_time = 0


# ---------------------------------------
# COMMON EYE FUNCTIONS
# ---------------------------------------

def distance(point1, point2):
    return math.dist(point1, point2)


def calculate_ear(landmarks, eye_indices, width, height):

    points = []

    for index in eye_indices:
        x = int(landmarks[index].x * width)
        y = int(landmarks[index].y * height)
        points.append((x, y))

    vertical1 = distance(points[1], points[5])
    vertical2 = distance(points[2], points[4])
    horizontal = distance(points[0], points[3])

    if horizontal == 0:
        return 0

    return (vertical1 + vertical2) / (2 * horizontal)


# ---------------------------------------
# YOLO PASSENGER DETECTION
# ---------------------------------------

def detect_passengers(frame):

    results = model(
        frame,
        classes=[0],
        conf=CONFIDENCE,
        imgsz=DETECTION_IMAGE_SIZE,
        max_det=100,
        verbose=False
    )

    return results


# ---------------------------------------
# PASSENGER COUNTING VIDEO
# ---------------------------------------

def generate_frames():

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Cannot open passenger video")
        return

    frame_number = 0
    last_annotated_frame = None

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        if frame_number % 3 == 0 or last_annotated_frame is None:

            results = detect_passengers(frame)

            last_count = len(results[0].boxes)
            last_annotated_frame = results[0].plot()

            cv2.putText(
                last_annotated_frame,
                f"Passenger Count: {last_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        ret, buffer = cv2.imencode(
            ".jpg", last_annotated_frame
        )

        if not ret:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + buffer.tobytes()
            + b'\r\n'
        )

    cap.release()


# ---------------------------------------
# BOARDING & ALIGHTING AI TRACKING
# ---------------------------------------

def generate_boarding_frames():

    global boarding_stats

    cap = cv2.VideoCapture(BOARDING_VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Cannot open boarding and alighting video")
        return

    boarding_stats = {
        "entry": 0,
        "exit": 0,
        "passenger_count": 0
    }

    last_stable_side = {}
    counted_ids = set()
    frame_number = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        height, width = frame.shape[:2]
        line_x = int(width * LINE_POSITION_RATIO)

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=TRACKING_CONFIDENCE,
            imgsz=DETECTION_IMAGE_SIZE,
            max_det=100,
            verbose=False
        )

        result = results[0]
        annotated_frame = result.plot()

        if result.boxes is not None:
            passenger_count = len(result.boxes)
        else:
            passenger_count = 0

        boarding_stats["passenger_count"] = passenger_count

        cv2.line(
            annotated_frame,
            (line_x, 0),
            (line_x, height),
            (0, 255, 255),
            3
        )

        cv2.line(
            annotated_frame,
            (line_x - CROSSING_TOLERANCE, 0),
            (line_x - CROSSING_TOLERANCE, height),
            (255, 255, 0),
            1
        )

        cv2.line(
            annotated_frame,
            (line_x + CROSSING_TOLERANCE, 0),
            (line_x + CROSSING_TOLERANCE, height),
            (255, 255, 0),
            1
        )

        if (
            result.boxes is not None
            and result.boxes.id is not None
        ):

            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):

                x1, y1, x2, y2 = map(int, box)

                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)

                if center_x < line_x - CROSSING_TOLERANCE:
                    current_side = "left"

                elif center_x > line_x + CROSSING_TOLERANCE:
                    current_side = "right"

                else:
                    current_side = None

                if current_side is not None:

                    if track_id not in last_stable_side:

                        last_stable_side[track_id] = current_side

                        if (
                            current_side == "right"
                            and frame_number <= INITIAL_EXIT_WINDOW_FRAMES
                            and track_id not in counted_ids
                        ):

                            boarding_stats["exit"] += 1
                            counted_ids.add(track_id)

                            print(f"ID {track_id}: INITIAL EXIT")

                    else:

                        previous_side = last_stable_side[track_id]

                        if (
                            previous_side != current_side
                            and track_id not in counted_ids
                        ):

                            if (
                                previous_side == "left"
                                and current_side == "right"
                            ):

                                boarding_stats["entry"] += 1
                                counted_ids.add(track_id)

                                print(f"ID {track_id}: ENTRY")

                            elif (
                                previous_side == "right"
                                and current_side == "left"
                            ):

                                boarding_stats["exit"] += 1
                                counted_ids.add(track_id)

                                print(f"ID {track_id}: EXIT")

                        last_stable_side[track_id] = current_side

                cv2.putText(
                    annotated_frame,
                    f"ID: {track_id}",
                    (center_x, center_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

        cv2.putText(
            annotated_frame,
            f"Passengers: {boarding_stats['passenger_count']}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"ENTRY: {boarding_stats['entry']}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"EXIT: {boarding_stats['exit']}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        ret, buffer = cv2.imencode(".jpg", annotated_frame)

        if not ret:
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + buffer.tobytes()
            + b'\r\n'
        )

    cap.release()


# ---------------------------------------
# DRIVER DROWSINESS VIDEO PROCESSING
# ---------------------------------------

def generate_drowsiness_frames():

    global drowsiness_stats

    cap = cv2.VideoCapture(DROWSINESS_VIDEO_PATH)

    if not cap.isOpened():

        drowsiness_stats.update({
            "eye_status": "Video Error",
            "closed_duration": 0,
            "alert": False,
            "monitoring": "Video Error"
        })

        print("Error: Cannot open driver drowsiness video")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    closed_frames = 0

    drowsiness_stats.update({
        "eye_status": "Monitoring",
        "closed_duration": 0,
        "alert": False,
        "monitoring": "Active"
    })

    try:

        with drowsiness_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face:

            while True:

                success, frame = cap.read()

                if not success:

                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    closed_frames = 0

                    drowsiness_stats.update({
                        "eye_status": "Video Restarting",
                        "closed_duration": 0,
                        "alert": False,
                        "monitoring": "Active"
                    })

                    continue

                height, width = frame.shape[:2]

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                results = face.process(rgb_frame)

                if results.multi_face_landmarks:

                    landmarks = results.multi_face_landmarks[0].landmark

                    left_ear = calculate_ear(
                        landmarks, LEFT_EYE, width, height
                    )

                    right_ear = calculate_ear(
                        landmarks, RIGHT_EYE, width, height
                    )

                    ear = (left_ear + right_ear) / 2

                    if ear < EAR_THRESHOLD:
                        closed_frames += 1
                    else:
                        closed_frames = 0

                    closed_time = closed_frames / fps

                    if closed_time >= CLOSED_SECONDS:

                        status = "DROWSINESS ALERT!"
                        color = (0, 0, 255)
                        alert = True

                    elif ear < EAR_THRESHOLD:

                        status = "EYES CLOSING"
                        color = (0, 165, 255)
                        alert = False

                    else:

                        status = "EYES OPEN"
                        color = (0, 255, 0)
                        alert = False

                    drowsiness_stats.update({
                        "eye_status": status,
                        "closed_duration": round(closed_time, 1),
                        "alert": alert,
                        "monitoring": "Active"
                    })

                    cv2.putText(
                        frame,
                        status,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        color,
                        2
                    )

                    cv2.putText(
                        frame,
                        f"EAR: {ear:.3f}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Closed: {closed_time:.1f}s",
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                    for eye_indices in (LEFT_EYE, RIGHT_EYE):

                        for index in eye_indices:

                            x = int(landmarks[index].x * width)
                            y = int(landmarks[index].y * height)

                            cv2.circle(
                                frame,
                                (x, y),
                                3,
                                color,
                                -1
                            )

                else:

                    closed_frames = 0

                    drowsiness_stats.update({
                        "eye_status": "FACE NOT DETECTED",
                        "closed_duration": 0,
                        "alert": False,
                        "monitoring": "Active"
                    })

                    cv2.putText(
                        frame,
                        "FACE NOT DETECTED",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                ret, buffer = cv2.imencode(".jpg", frame)

                if not ret:
                    continue

                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n'
                    + buffer.tobytes()
                    + b'\r\n'
                )

    except Exception as error:

        print("Drowsiness processing error:", error)

        drowsiness_stats.update({
            "eye_status": "Processing Error",
            "closed_duration": 0,
            "alert": False,
            "monitoring": "Error"
        })

    finally:
        cap.release()


# ---------------------------------------
# WOMEN SAFETY: PRELIMINARY POSE ANALYSIS
# ---------------------------------------

def possible_close_contact(box_a, keypoints_a, box_b):

    x1, y1, x2, y2 = box_b

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width <= 0 or box_height <= 0:
        return False

    torso_left = x1 + (box_width * 0.20)
    torso_right = x2 - (box_width * 0.20)
    torso_top = y1 + (box_height * 0.20)
    torso_bottom = y1 + (box_height * 0.75)

    for wrist_index in (9, 10):

        wrist_x, wrist_y = keypoints_a[wrist_index][:2]

        if wrist_x <= 0 and wrist_y <= 0:
            continue

        if (
            torso_left <= wrist_x <= torso_right
            and torso_top <= wrist_y <= torso_bottom
        ):
            return True

    return False


def generate_women_safety_frames():

    global women_safety_stats
    global women_pair_streaks
    global women_last_alert_time

    cap = cv2.VideoCapture(WOMEN_SAFETY_VIDEO_PATH)

    if not cap.isOpened():

        women_safety_stats.update({
            "video_status": "Video Error",
            "incident_status": "Unavailable",
            "alert_status": "Inactive",
            "monitoring": "Video Error"
        })

        print("Error: Cannot open Women Safety video")
        return

    women_pair_streaks = {}

    women_safety_stats.update({
        "video_status": "Video Ready",
        "detection_type": "Body Pose and Proximity Analysis",
        "incident_status": "Monitoring",
        "alert_status": "Inactive",
        "monitoring": "Active",
        "review_message": "Monitoring body pose and proximity signals."
    })

    while True:

        success, frame = cap.read()

        if not success:

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            women_pair_streaks.clear()
            continue

        try:

            results = pose_model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=POSE_CONFIDENCE,
                imgsz=640,
                verbose=False
            )

            result = results[0]
            annotated_frame = result.plot()

            current_signals = set()

            if (
                result.boxes is not None
                and result.keypoints is not None
            ):

                boxes = result.boxes.xyxy.cpu().numpy()
                keypoints = result.keypoints.xy.cpu().numpy()

                if result.boxes.id is not None:
                    track_ids = result.boxes.id.int().cpu().tolist()
                else:
                    track_ids = list(range(len(boxes)))

                for i in range(len(boxes)):

                    for j in range(i + 1, len(boxes)):

                        id_a = track_ids[i]
                        id_b = track_ids[j]

                        pair_key = tuple(sorted((id_a, id_b)))

                        signal_a = possible_close_contact(
                            boxes[i],
                            keypoints[i],
                            boxes[j]
                        )

                        signal_b = possible_close_contact(
                            boxes[j],
                            keypoints[j],
                            boxes[i]
                        )

                        if signal_a or signal_b:
                            current_signals.add(pair_key)

            for pair_key in current_signals:

                women_pair_streaks[pair_key] = (
                    women_pair_streaks.get(pair_key, 0) + 1
                )

            for pair_key in list(women_pair_streaks.keys()):

                if pair_key not in current_signals:
                    del women_pair_streaks[pair_key]

            confirmed_signal = any(
                count >= WOMEN_SIGNAL_FRAMES
                for count in women_pair_streaks.values()
            )

            if confirmed_signal:

                current_time = time.time()

                women_safety_stats.update({
                    "incident_status": "Possible Close-Contact Signal",
                    "review_message": (
                        "Possible unsafe physical contact signal. "
                        "Human review required."
                    )
                })

                cv2.putText(
                    annotated_frame,
                    "REVIEW REQUIRED - POSSIBLE CLOSE CONTACT",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2
                )

                if (
                    current_time - women_last_alert_time
                    >= WOMEN_ALERT_COOLDOWN
                ):

                    women_last_alert_time = current_time

                    women_safety_stats["alert_count"] += 1
                    women_safety_stats["alert_status"] = "Review Required"
                    women_safety_stats["last_alert"] = time.strftime(
                        "%H:%M:%S"
                    )

                    print(
                        "GuardianX: Possible close-contact signal. "
                        "Human review required."
                    )

            else:

                women_safety_stats.update({
                    "incident_status": "No Signal",
                    "alert_status": "Inactive",
                    "review_message": (
                        "No possible close-contact signal detected."
                    )
                })

                cv2.putText(
                    annotated_frame,
                    "POSE MONITORING ACTIVE",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                annotated_frame,
                f"Review Alerts: {women_safety_stats['alert_count']}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            ret, buffer = cv2.imencode(
                ".jpg", annotated_frame
            )

            if not ret:
                continue

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + buffer.tobytes()
                + b'\r\n'
            )

        except Exception as error:

            print("Women Safety processing error:", error)

            women_safety_stats.update({
                "incident_status": "Processing Error",
                "alert_status": "Inactive",
                "monitoring": "Error",
                "review_message": str(error)
            })

            break

    cap.release()

    women_safety_stats["monitoring"] = "Stopped"


# ---------------------------------------
# DASHBOARD ROUTES
# ---------------------------------------

@app.route("/")
def home():
    return render_template("dashboard.html")


@app.route("/feature/passenger-counting")
def passenger_counting():
    return render_template(
        "feature.html",
        feature_name="Passenger Counting"
    )


@app.route("/feature/boarding-alighting")
def boarding_alighting():
    return render_template(
        "feature.html",
        feature_name="Boarding & Alighting"
    )


@app.route("/feature/driver-drowsiness")
def driver_drowsiness():
    return render_template(
        "feature.html",
        feature_name="Driver Drowsiness Detection"
    )


@app.route("/feature/women-safety")
def women_safety():

    if os.path.exists(WOMEN_SAFETY_VIDEO_PATH):
        women_safety_stats["video_status"] = "Video Ready"
    else:
        women_safety_stats["video_status"] = "Video Not Found"

    return render_template(
        "feature.html",
        feature_name="Women's Safety"
    )


# ---------------------------------------
# PASSENGER VIDEO FEED
# ---------------------------------------

@app.route("/video-feed")
def video_feed():

    if not os.path.exists(VIDEO_PATH):
        return jsonify({
            "success": False,
            "message": "Passenger video not found."
        }), 404

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ---------------------------------------
# BOARDING VIDEO FEED
# ---------------------------------------

@app.route("/boarding-video-feed")
def boarding_video_feed():

    if not os.path.exists(BOARDING_VIDEO_PATH):
        return jsonify({
            "success": False,
            "message": "Boarding and Alighting video not found."
        }), 404

    return Response(
        generate_boarding_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ---------------------------------------
# DRIVER DROWSINESS VIDEO FEED
# ---------------------------------------

@app.route("/drowsiness-video-feed")
def drowsiness_video_feed():

    if not os.path.exists(DROWSINESS_VIDEO_PATH):
        return jsonify({
            "success": False,
            "message": "Driver drowsiness video not found."
        }), 404

    return Response(
        generate_drowsiness_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/drowsiness-stats")
def drowsiness_stats_api():

    return jsonify({
        "success": True,
        **drowsiness_stats
    })


# ---------------------------------------
# WOMEN SAFETY START ROUTE
# ---------------------------------------

@app.route("/start-women-safety", methods=["POST"])
def start_women_safety():

    global women_pair_streaks
    global women_last_alert_time

    women_pair_streaks = {}
    women_last_alert_time = 0

    women_safety_stats.update({
        "video_status": "Video Ready",
        "detection_type": "Body Pose and Proximity Analysis",
        "incident_status": "Monitoring",
        "alert_status": "Inactive",
        "alert_count": 0,
        "monitoring": "Starting",
        "last_alert": "None",
        "review_message": (
            "Monitoring started. Waiting for a possible "
            "close-contact signal."
        )
    })

    return jsonify({
        "success": True,
        "message": "Women Safety monitoring initialized."
    })


# ---------------------------------------
# WOMEN SAFETY VIDEO FEED AND STATS
# ---------------------------------------

@app.route("/women-safety-video-feed")
def women_safety_video_feed():

    if not os.path.exists(WOMEN_SAFETY_VIDEO_PATH):
        return jsonify({
            "success": False,
            "message": "Women Safety video not found."
        }), 404

    return Response(
        generate_women_safety_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/women-safety-stats")
def women_safety_stats_api():

    return jsonify({
        "success": True,
        **women_safety_stats
    })


# ---------------------------------------
# BOARDING & ALIGHTING LIVE COUNTS
# ---------------------------------------

@app.route("/boarding-stats")
def boarding_stats_api():

    return jsonify({
        "success": True,
        "passenger_count": boarding_stats["passenger_count"],
        "entry": boarding_stats["entry"],
        "exit": boarding_stats["exit"],
        "total_movement": (
            boarding_stats["entry"]
            + boarding_stats["exit"]
        )
    })


# ---------------------------------------
# PASSENGER COUNTING SCAN
# ---------------------------------------

@app.route("/scan-passengers", methods=["POST"])
def scan_passengers():

    if not os.path.exists(VIDEO_PATH):
        return jsonify({
            "success": False,
            "message": "Passenger video file not found."
        }), 404

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        return jsonify({
            "success": False,
            "message": "Cannot open passenger video."
        }), 500

    max_count = 0
    frame_number = 0
    scanned_frames = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            if frame_number % SCAN_FRAME_INTERVAL != 0:
                continue

            results = detect_passengers(frame)
            count = len(results[0].boxes)

            max_count = max(max_count, count)
            scanned_frames += 1

    except Exception as error:

        cap.release()

        return jsonify({
            "success": False,
            "message": str(error)
        }), 500

    cap.release()

    if scanned_frames == 0:
        return jsonify({
            "success": False,
            "message": "No video frames could be scanned."
        }), 500

    occupancy = round(
        (max_count / BUS_CAPACITY) * 100, 1
    )

    if max_count > BUS_CAPACITY:
        analysis = "Overcrowded"
        status = "Warning"
    else:
        analysis = "Normal"
        status = "Safe"

    return jsonify({
        "success": True,
        "passenger_count": max_count,
        "capacity": BUS_CAPACITY,
        "occupancy": occupancy,
        "analysis": analysis,
        "status": status,
        "scanned_frames": scanned_frames
    })


# ---------------------------------------
# RUN FLASK APPLICATION
# ---------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )
