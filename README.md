# 🤖 AI-Based Live Silent Lip Reading System

An AI-powered computer vision project that detects and analyzes human lip movements through a live webcam and performs visual speech recognition without using audio input.

---

## 📌 Project Overview

The **AI-Based Live Silent Lip Reading System** is designed to recognize speech by analyzing visual lip movements instead of listening to audio.

This project combines Computer Vision and Deep Learning techniques to detect facial landmarks, track lip movements, process video frames, and integrate a pre-trained Auto-AVSR model for visual speech recognition.

The system uses a webcam as its input source and aims to convert silent lip movements into text predictions.

## ✨ Key Features

- 📷 Live webcam video capture
- 👤 Face detection using MediaPipe
- 👄 Upper and lower lip landmark detection
- 🟢 Visual lip movement tracking
- 🎞️ Video frame processing
- 🧠 Auto-AVSR model integration
- 🔇 Silent speech recognition without audio input
- 📝 Text prediction from visual speech

## ⚙️ System Workflow

```text
       LIVE WEBCAM
            |
            ▼
       FACE DETECTION
            |
            ▼
     LIP LANDMARK TRACKING
            |
            ▼
     VIDEO FRAME PROCESSING
            |
            ▼
       AUTO-AVSR MODEL
            |
            ▼
      TEXT PREDICTION
```

## 📸 Project Screenshots

### 1. Lip Detection

The system detects facial landmarks and identifies lip regions using MediaPipe.

![Lip Detection](screenshots/lip-detection.png)

### 2. Auto-AVSR Model Integration

Integration of the pre-trained Auto-AVSR model for visual speech recognition.

![Auto-AVSR Model Integration](screenshots/model-integration.jpeg)

### 3. Live Silent Lip Reading

Live webcam-based lip tracking and silent speech recognition interface.

![Live Silent Lip Reading](screenshots/live-lip-reading.png)

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Webcam capture and image processing |
| MediaPipe | Face and lip landmark detection |
| PyTorch | Deep learning framework |
| Auto-AVSR | Visual speech recognition |
| NumPy | Numerical and array operations |

## 📂 Project Structure

```text
AI-Live-Silent-Lip-Reading-System/
│
├── app.py
├── live_lip_reader.py
├── avsr_inference.py
├── lip_detection.py
├── camera_test.py
├── face_landmarker.task
│
├── screenshots/
│   ├── lip-detection.png
│   ├── model-integration.jpeg
│   └── live-lip-reading.png
│
├── .gitignore
└── README.md
```

## 💻 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/vaishnavibawane028-dotcom/AI-Live-Silent-Lip-Reading-System.git
```

### Step 2: Open the Project Folder

```bash
cd AI-Live-Silent-Lip-Reading-System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

Install the required packages according to the project's compatible Auto-AVSR environment.

Common packages used include:

```bash
pip install opencv-python numpy mediapipe
```

PyTorch and Auto-AVSR dependencies must also be installed using compatible versions.

### Step 5: Run the Webcam Application

```bash
python live_lip_reader.py
```

Other project scripts:

```bash
python camera_test.py
```

```bash
python lip_detection.py
```

---

## 🧠 Model Information

This project integrates the pre-trained **Auto-AVSR (Automatic Visual Speech Recognition)** model.

The model is used to process visual speech information and generate text predictions from video frames.

**Note:** The model checkpoint is not included in this GitHub repository because of its large file size. It must be downloaded and configured separately before running the complete inference pipeline.

## 🚧 Current Development Status

**Project Status: In Progress**

The project currently includes webcam capture, face and lip landmark detection, and Auto-AVSR model integration.

Further work is being carried out to improve prediction reliability, lip tracking, and live inference performance.

## 🔮 Future Enhancements

- Improve visual speech recognition accuracy.
- Enhance upper and lower lip landmark tracking.
- Optimize real-time webcam processing.
- Improve performance under different lighting conditions.
- Build a more user-friendly interface.
- Improve word and sentence prediction reliability.

## ⚠️ Limitations

- Recognition performance depends on camera quality and lighting.
- Similar lip movements can make certain words difficult to distinguish.
- Prediction reliability is still being improved.
- The complete inference pipeline requires a separately configured model checkpoint and compatible dependencies.

## 👩‍💻 Author

**Vaishnavi Bawane**

B.Tech – Computer Science and Medical Engineering

GitHub: [@vaishnavibawane028-dotcom](https://github.com/vaishnavibawane028-dotcom)

---

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub!

**Thank you for visiting!**
