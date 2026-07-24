# 🍎 Fruit Detection using YOLOv8

A real-time object detection system built using **YOLOv8** and **OpenCV** to detect fruits from images, videos, and live webcam streams. The project includes dataset preparation with Roboflow, model training on Google Colab, and deployment-ready inference with object counting and FPS visualization.

---

## 📌 Features

- ✅ Custom dataset created by merging two datasets in Roboflow
- ✅ Image preprocessing and data augmentation
- ✅ Trained using **YOLOv8n** on Google Colab (GPU T4)
- ✅ Real-time object detection
- ✅ Live webcam inference
- ✅ Offline video processing
- ✅ Automatic video saving
- ✅ Object counting (select any class)
- ✅ Real-time FPS display
- ✅ Clean and deployment-ready Python implementation

---

# Demo

## Live Camera

- Real-time object detection
- Bounding boxes with class names
- Confidence score visualization
- FPS monitoring
- Object counting

> **Demo GIF**

```
assets/demo_camera.gif
```

---

## Video Detection

The application supports processing offline videos frame-by-frame and automatically saves the annotated output video.

```
Input Video
      ↓
YOLOv8 Detection
      ↓
Bounding Boxes
      ↓
Object Counter
      ↓
FPS
      ↓
Saved Output Video
```

---

# Model

| Property | Value |
|----------|---------|
| Model | YOLOv8n |
| Framework | Ultralytics |
| Image Size | 640×640 |
| Epochs | 50 |
| Device | Google Colab (GPU T4) |

---

# Dataset

The custom dataset was created using **Roboflow** by merging two object detection datasets.

### Preprocessing

- Resize → **640 × 640**

### Data Augmentation

- Blur
- Rotation

### Export Format

- YOLOv8 PyTorch

🔗 **Dataset Link**

> Add your Roboflow dataset URL here

Example:

```
https://universe.roboflow.com/your-workspace/your-project
```

---

# Training Results

| Metric | Score |
|---------|---------|
| Classes | 17 |
| Training Images | 14,799 |
| Validation Images | 615 |
| Test Images | 511 |
| Precision | **80.67%** |
| Recall | **81.11%** |
| mAP@50 | **83.39%** |
| mAP@50-95 | **57.32%** |

---

## Training Metrics

Add screenshots from:

```
results.png
```

---

## Confusion Matrix

```
confusion_matrix.png
```

---

## Precision-Recall Curve

```
BoxPR_curve.png
```

---

## Dataset Visualization

```
labels.jpg
```

---

# Project Structure

```text
FruitDetection/
│
├── assets/
│   ├── demo.gif
│   ├── training_results.png
│   ├── confusion_matrix.png
│   └── labels.jpg
│
├── input/
│   └── sample.mp4
│
├── output/
│   └── output.mp4
│
├── best.pt
├── main.py
├── requirements.txt
└── README.md
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/yourusername/FruitDetection.git

cd FruitDetection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Usage

## Webcam Detection

```bash
python main.py --mode camera --count Kiwi
```

---

## Video Detection

```bash
python main.py \
--mode video \
--source input/sample.mp4 \
--count Kiwi
```

The processed video will be saved automatically to:

```
output/output.mp4
```

---

# Object Counting

The application supports counting any object class in real time.

Example

```
Kiwi Count : 5
```

---

# Performance

The system displays:

- Bounding Boxes
- Confidence Scores
- Object Count
- FPS

Example

```
FPS : 28.7

Kiwi : 5
```

---

# Technologies Used

- Python
- OpenCV
- Ultralytics YOLOv8
- PyTorch
- Roboflow
- Google Colab

---

# Future Improvements

- YOLOv11 Support
- Multi-object Tracking (ByteTrack)
- Streamlit Web Application
- TensorRT Optimization
- ONNX Export
- Docker Deployment

---

# Requirements

- Python 3.10+
- OpenCV
- Ultralytics
- PyTorch

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

# Results

The trained model achieved strong detection performance while maintaining real-time inference speed suitable for deployment on videos and live camera streams.

- **Precision:** 80.67%
- **Recall:** 81.11%
- **mAP@50:** 83.39%
- **mAP@50-95:** 57.32%

---

# Acknowledgements

- Ultralytics YOLO
- Roboflow
- OpenCV
- Google Colab

---

## Author

**Youssef Ebrahim**

Artificial Intelligence & Data Science Student
