from datetime import datetime
from flask import Flask, render_template, Response, jsonify
from ultralytics import YOLO
import cv2
import time

app = Flask(__name__)

# Load your trained model
model = YOLO("runs/detect/train-7/weights/best.pt")

# Open webcam
camera = cv2.VideoCapture(0)

print("Camera opened:", camera.isOpened())

# Dashboard variables
latest_status = "No Detection"
latest_confidence = 0.0
latest_objects = 0
latest_log = []

latest_detection = ""
last_log_time = 0


def generate_frames():
    global latest_status, latest_confidence, latest_objects
    global latest_log, latest_detection, last_log_time

    while True:
        success, frame = camera.read()

        print("Read frame:", success)

        if not success:
            break

        # Run YOLO
        results = model(frame, conf=0.15, verbose=False)

        # Get detections
        boxes = results[0].boxes
        latest_objects = len(boxes)

        if latest_objects == 0:
            latest_status = "✅ No Detection"
            latest_confidence = 0.0
        else:
            # Highest-confidence detection
            best_box = max(boxes, key=lambda b: float(b.conf))

            confidence = float(best_box.conf)
            class_id = int(best_box.cls)
            label = model.names[class_id]

            latest_confidence = confidence
            latest_status = f"🔥 {label.title()} Detected"

            current_time = time.time()

            detection = label.title()

            if (
                detection != latest_detection or
                current_time - last_log_time >= 1
            ):
                timestamp = datetime.now().strftime("%H:%M:%S")

                latest_log.insert(
                    0,
                    f"{timestamp} - {label.title()} ({confidence:.2f})"
                )
                latest_log = latest_log[:10]

                latest_detection = detection
                last_log_time = current_time

            print(f"Detected {label} ({confidence:.2f})")

        # Draw bounding boxes
        annotated = results[0].plot()

        # Convert frame to JPEG
        ret, buffer = cv2.imencode(".jpg", annotated)
        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/status")
def status():
    return jsonify({
        "status": latest_status,
        "confidence": round(latest_confidence * 100, 1),
        "objects": latest_objects,
        "log": "<br>".join(latest_log) if latest_log else "No detections yet."
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)