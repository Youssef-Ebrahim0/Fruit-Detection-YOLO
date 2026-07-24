# 🚀 Live Demo

The application is deployed and publicly accessible via Streamlit Cloud.

### 🌐 Web Application

**Live Demo:**  
https://fruit-detection-yolo-jlqresljrphmcf2iizitxw.streamlit.app/

---

# 🚀 Deployment

The project is deployed using **Streamlit Community Cloud**, allowing users to access the application directly from their browser without installing any dependencies.

### Deployment Platform

- Streamlit Community Cloud
- Python 3.11
- Ultralytics YOLOv8
- OpenCV
- PyTorch

### Deployment Features

- Browser-based interface
- No installation required
- Upload custom images
- Upload custom videos
- Real-time webcam detection
- Download processed results
- Responsive UI
- Works on desktop and mobile browsers

---

# 🎯 System Features

The application supports **three inference modes**.

## 🖼️ Image Detection

Users can upload any image and perform object detection.

Features:

- Upload JPG, JPEG, or PNG images
- Automatic object detection
- Bounding boxes
- Class labels
- Confidence scores
- Object statistics
- Download annotated image

---

## 🎬 Video Detection

Users can upload an offline video which is processed frame-by-frame.

Features

- Upload MP4 videos
- Frame-by-frame inference
- Progress bar
- Live processing preview
- Automatic output video generation
- Download annotated video
- Real-time object counting
- FPS visualization

---

## 📷 Live Camera Detection

Real-time detection is supported through the user's webcam.

Features

- Browser webcam access
- Real-time inference
- Bounding boxes
- Confidence scores
- Live FPS
- Object counting
- Smooth streaming using WebRTC

> **Note:** Webcam streaming is implemented using **streamlit-webrtc**, which enables browser-based camera access for deployed applications. This replaces `cv2.VideoCapture(0)` used in local desktop scripts and is the recommended approach for cloud deployment.

---

# 📊 Object Counting (Bonus Feature)

The system includes an optional object counting feature.

Users can select any class from the trained dataset, and the application will automatically count detected instances.

Example

```
Kiwi Count : 12
```

Supported in:

- Image Mode
- Video Mode
- Live Camera Mode

---

# ⚡ Performance Information

The application displays runtime statistics including:

- FPS (Frames Per Second)
- Inference Time
- Detection Confidence
- Total Objects Detected
- Selected Object Count

---

# 🖥️ User Interface

The application provides a modern interactive interface with:

- Responsive layout
- Sidebar configuration panel
- Confidence threshold slider
- Mode selector
- Detection summary cards
- Sample image gallery
- Download buttons
- Progress indicators
- Processing status messages

---

# 🍎 Sample Images

The application includes four built-in sample images for quick testing without uploading files.

Available samples include:

- 🍎 Apple
- 🥝 Kiwi
- 🍊 Orange
- 🍉 Watermelon

Users can simply click a sample image to test the model instantly.

---

# 📸 Screenshots

## Home Page

> <img width="3825" height="1850" alt="home" src="https://github.com/user-attachments/assets/88ece32c-f78b-43d4-a748-1814f19c47df" />


---

## Detection Results

> <img width="3815" height="1787" alt="detected" src="https://github.com/user-attachments/assets/b127e46e-ce74-46ad-b3ab-db74433a105f" />


---

## Training Metrics

> Add:

- results.png
- confusion_matrix.png
- BoxPR_curve.png
- labels.jpg

---

# 📦 Technologies Used

- Python
- Streamlit
- streamlit-webrtc
- OpenCV
- Ultralytics YOLOv8
- PyTorch
- NumPy
- Roboflow

---

# 💡 Future Improvements

- YOLOv11 support
- Multi-object tracking (ByteTrack)
- Docker deployment
- ONNX export
- TensorRT optimization
- REST API integration
- Batch image processing

# 🍎 Fruit Detection using YOLOv8

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit-red?logo=streamlit)](https://fruit-detection-yolo-jlqresljrphmcf2iizitxw.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)]()
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-green)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)]()
