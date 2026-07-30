# 🔥 Smoke & Fire Detection with YOLO11

This project uses the **Ultralytics YOLO11** object detection model to detect **smoke** and **fire** in images and live webcam video. The model is trained on a publicly available smoke and fire dataset and can be used for real-time fire detection applications.

## Demo

https://drive.google.com/file/d/1I6aw3lgfDoqP6q2tNcnvAPo1TeV4rLkZ/view?usp=sharing

## Features

- Train a custom YOLO11 model on smoke and fire data
- Real-time webcam detection
- Image detection
- Flask web interface for streaming detections
- Easy to retrain using your own dataset

---

## Project Structure

```
FinalProject/
│── app.py                  # Main Flask application
│── webcam_server.py        # Webcam streaming server
│── train.py                # Model training script
│── data.yaml               # YOLO dataset configuration
│── yolo11n.pt              # Pretrained YOLO11 Nano weights
│── runs/                   # Training results
│── data/
│   ├── train/
│   ├── val/
│   └── test/
└── README.md
```

---

## Dataset

This repository **does not include the training dataset** because it is too large for GitHub.

Download the dataset from Kaggle:

**Smoke & Fire Detection YOLO Dataset**

https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo?select=data

After downloading, extract the dataset and organize it so it matches the following structure:

```
data/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Make sure your `data.yaml` points to the correct dataset location.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Peng11n/FinalProject.git
cd FinalProject
```

Create a virtual environment:

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install ultralytics flask opencv-python
```

---

## Training

Train the model:

```bash
python train.py
```

Training outputs will be saved inside:

```
runs/detect/train/
```

The best trained model will be located at:

```
runs/detect/train/weights/best.pt
```

---

## Running the Application

Start the Flask application:

```bash
python app.py
```

or, if using the webcam server:

```bash
python webcam_server.py
```

Open your browser and navigate to:

```
http://localhost:5000
```

---

## Model

This project uses:

- YOLO11 Nano (`yolo11n.pt`)
- Ultralytics YOLO

---

## Results

Training metrics such as:

- Precision
- Recall
- mAP50
- mAP50-95

can be found inside:

```
runs/detect/train/results.png
```

or

```
runs/detect/train/results.csv
```

---

## Future Improvements

- Support for multiple cameras
- Email/SMS fire alerts
- Raspberry Pi deployment
- Mobile notifications
- Cloud dashboard

---

## Acknowledgements

- Ultralytics YOLO
- Kaggle Smoke & Fire Detection Dataset by Sayed Gamal

Dataset:
https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo

---

## License

This project is intended for educational purposes. Please refer to the dataset license on Kaggle before redistributing or using the dataset commercially.
