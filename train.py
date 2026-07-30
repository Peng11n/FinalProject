from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="/home/peng1n/FinalProject/data.yaml",
    epochs=30,
    imgsz=640,
    batch=16
)