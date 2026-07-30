from flask import Flask, Response
from ultralytics import YOLO
import cv2

app = Flask(__name__)

# Load your trained model
model = YOLO("runs/detect/train-7/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

def generate():
    while True:
        success, frame = cap.read()
        if not success:
            break

        # Run YOLO
        results = model(frame, verbose=False)

        # Draw detections
        annotated = results[0].plot()

        # Encode as JPEG
        _, buffer = cv2.imencode(".jpg", annotated)
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )

@app.route("/")
def index():
    return """
    <html>
    <head><title>YOLO Webcam</title></head>
    <body>
    <h2>YOLO Live Webcam</h2>
    <img src="/video_feed" width="960">
    </body>
    </html>
    """

@app.route("/video_feed")
def video_feed():
    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
