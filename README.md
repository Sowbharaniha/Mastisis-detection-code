# 🐄 Two-Tiered Cyber-Physical Architecture for Bovine Mastitis

![Deep Learning](https://img.shields.io/badge/Deep_Learning-TensorFlow_2-orange.svg)
![UI](https://img.shields.io/badge/UI-Streamlit-red.svg)
![IoT](https://img.shields.io/badge/Telemetry-Twilio_API-blue.svg)

## 📌 Project Overview
This repository contains the source code for an industrial-grade **Cyber-Physical System (CPS)** built to execute multimodal diagnostic evaluations of bovine mastitis. The system aggressively optimizes rural edge-computing constraints by executing a programmatic "Late-Fusion" gating topology. 

Instead of routing intense spatial visual models indiscriminately, this system assesses subjects exclusively through a primary low-latency chemical filter. 

## 🏗️ Core Architecture
The system supports two distinct deployment infrastructures:
1. **Milking Society Gateway (Tiered):** A chemical anomaly array operating a Deep Multi-Layer Perceptron (MLP) screens cattle based on 14 tabular biomarkers. Only probabilistic failures trigger the secondary verification protocol utilizing convolutional MobileNetV2 spatial extraction.
2. **Milking Barn Engine (Multimodal Late-Fusion):** A continuous parallel implementation where visual tensors and sensor scalars compute concurrently—preventing false positive systemic tracking (e.g., environmental heat stress).

## 🚀 Key Features
* **Dual Neural Workflows:** Deep MLP (Tabular Sensor arrays) paired with MobileNetV2 (RGB Vision processing).
* **Mathematical Explainability:** Eliminates the deep learning Black-Box problem using `tf.GradientTape` to extract **Grad-CAM heatmaps**, giving veterinary operators exact topological coordinates of inflammation.
* **REST API Telemetry:** Real-time JSON boundary threshold evaluation triggering automated programmatic SMS push-notifications to rural farm operators via the **Twilio 5G Network**.

## 💻 Tech Stack
- **AI/ML:** TensorFlow 2.10, Keras, Scikit-Learn
- **Computer Vision:** OpenCV (cv2)
- **Frontend/Dashboard:** Streamlit
- **Edge Communication:** Twilio Python API
- **Data Manipulation:** Pandas, NumPy

## ⚙️ Installation & Usage
### 1. Prerequisites
You must have Python 3.8+ installed alongside Anaconda (or equivalent virtual environments).

### 2. Setup Configuration
```bash
# Clone the repository
git clone https://github.com/Sowbharaniha/Mastisis-detection-code.git
cd Mastisis-detection-code

# Create a virtual environment and install dependencies
pip install tensorflow streamlit opencv-python pandas scikit-learn twilio
```

### 3. API Initialization
To enable edge telemetry, you must embed your real Twilio API keys into the codebase:
1. Open `app.py`.
2. Locate the Twilio Demo block (around line 191).
3. Insert your unique `[TwilioAccountSID]` and `[AuthToken]`.

### 4. Bootstrapping the System
```bash
streamlit run app.py
```

---
*Note: Due to strict GitHub repository size limits, the heavy `.h5` tensor models and massive CSV datasets are ignored via `.gitignore` and are not shipped inside this repository natively. You must execute `train.py` locally against your data source to mathematically generate the `vision_model.h5` and `csv_model.h5` weights.*
