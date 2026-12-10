# 🛡️ DriverGuard AI – Intelligent Driver Monitoring System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow & Keras](https://img.shields.io/badge/TensorFlow-Keras%203-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![YOLOv8n-Pose](https://img.shields.io/badge/YOLOv8n--Pose-Ultralytics-00FFFF)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-WebRTC%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20CV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

> **Disclaimer:** DriverGuard AI is a research and educational prototype developed for academic and portfolio demonstration. It is **not** a certified automotive safety system.

---

## 1. Project Overview

**DriverGuard AI** converts the original Kaggle research notebook ([`d-project.ipynb`](https://www.kaggle.com/code/mathisripriya/d-project)) into a lightweight, modular, locally executable Windows 11 AI application for real-time driver drowsiness detection.

Using **YOLOv8n-Pose** for facial eye-keypoint localization and a **64×64 grayscale Convolutional Neural Network (CNN)** for eye-state classification (`Open` vs `Closed`), the system continuously monitors eye closure duration over live webcam streams (via **Streamlit WebRTC** or standalone **OpenCV**), uploaded videos, and static images.

---

## 2. Problem Statement & Objectives

Driver fatigue and microsleeps are leading causes of severe traffic collisions. Building a practical monitoring prototype for everyday CPU-based laptops requires:

- **Accurate eye localization** without heavy face-mesh overhead (`yolov8n-pose.pt`).
- **Fast binary eye-state classification** using a lightweight 1.27M-parameter CNN (`64×64×1` grayscale).
- **Temporal filtering** to distinguish normal short blinks from prolonged drowsiness (`EYE_CLOSED_THRESHOLD = 20` frames or configurable time in seconds).
- **Non-blocking audible alerts** (`440 Hz`, `0.7 s`) with cooldown control to prevent overlapping audio.
- **Privacy-preserving logging** of drowsiness events to local CSV without recording private webcam video.

---

## 3. Key Features

- **Live Browser Webcam Detection (`Streamlit WebRTC`)**: Continuous video streaming with live overlays, telemetry cards, score trend chart, and browser-compatible 440 Hz alerts.
- **Standalone OpenCV Desktop Mode**: Independent `cv2.VideoCapture(0)` runner with keyboard controls (`Q` quit, `R` reset, `A` toggle alarm).
- **Video Analysis & DMS Demo**: Upload `.mp4`, `.avi`, or `.mov` files or run directly on Simuletic DMS sample clips, with processed video download and CSV event reports.
- **Single-Image Eye-State Inspector**: Inspects left/right eye crops and sigmoid scores while explicitly communicating single-frame temporal limitations.
- **Notebook Bug Fixes**: Fixes `IMG_SIZE` mismatch, missing keypoint confidence gating, negative array slicing, multi-person counter collisions, frozen alarm cooldown during sustained closure, unbatched CNN calls, and artificial `time.sleep()` frame delays.
- **CPU Optimization Profiles**: `Fast` (`320px` + frame skip), `Balanced` (`480px`), and `High Accuracy` (`640px`), plus actual measured FPS.
- **Optional Hybrid LSTM Mode**: Cleanly integrates a `(20, 256) -> LSTM(64)` architecture when trained LSTM weights are supplied, while keeping Lightweight (`YOLOv8 + CNN`) as the default.

---

## 4. System Architecture & Workflow

```mermaid
flowchart TD
    A["Webcam / Video / DMS Sequence"] --> B["YOLOv8n-Pose (yolov8n-pose.pt)"]
    B --> C{"Primary Driver & Eye Keypoints\nConfidence >= 0.5?"}
    C -- "No Person" --> D["NO FACE DETECTED\n(Reset Temporal State)"]
    C -- "Low Confidence / Out of Bounds" --> E["UNCERTAIN\n(Avoid Misleading Alert)"]
    C -- "Valid Left & Right Eyes" --> F["Safe Clamped Eye Crops (40x40 Baseline)\nGrayscale + Resize 64x64 + Normalize"]
    F --> G["Batched Eye-State CNN (2 x 64 x 64 x 1)"]
    G --> H{"Both Eyes Closed?\n(Sigmoid > 0.5)"}
    H -- "Open" --> I["AWAKE (Green)\nReset Closed Counter"]
    H -- "Closed < Threshold" --> J["EYES CLOSED (Yellow)\nIncrement Counter & Duration"]
    H -- "Closed >= Threshold" --> K["DROWSINESS DETECTED (Red)\nTrigger 440 Hz Non-Blocking Alarm\nLog Event to CSV"]
    G -. "Optional if LSTM weights exist" .-> L["256-D Feature Buffer (T=20) -> LSTM(64)"]
    L -.-> K
```

---

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| **Deep Learning** | TensorFlow, Keras 3, PyTorch (via Ultralytics), YOLOv8n-Pose |
| **Computer Vision** | OpenCV (`cv2`), Pillow (`PIL`), PyAV (`av`) |
| **Data & Metrics** | NumPy, Pandas, Scikit-learn, Matplotlib, Plotly, Seaborn |
| **Web & Desktop UI** | Streamlit, `streamlit-webrtc`, Windows `winsound` / HTML5 Audio |
| **Testing & Tooling** | Pytest, Python 3.11, Git & GitHub |

---

## 6. Datasets

| Dataset | Archive | Extracted Path | Role in Project |
|---|---|---|---|
| **MRL Eye Dataset** | `archive (7).zip` | `data/raw/mrl/` | Primary CNN eye-state training, validation, and testing (`84,898` PNGs across `train`/`val`/`test`) |
| **CEW Facial Dataset** | `archive (5).zip` | `data/raw/cew/` | Facial image audit (`1,192` images); inspected for full-face vs eye-crop & label consistency |
| **Simuletic DMS Dataset** | `archive (6).zip` | `data/raw/dms/` | `168` chronologically sorted JPG frames, `6` JSON annotation files, `6` MP4 videos for demo & external evaluation |

Run dataset extraction and generate `reports/dataset_summary.json`:

```powershell
python scripts/extract_datasets.py
python scripts/inspect_datasets.py
```

---

## 7. Model Architectures & Methodology

### Eye-State CNN (`src/cnn_model.py`, 1,272,833 Parameters)
- **Input:** `64 × 64 × 1` grayscale normalized eye crop (`[0, 1]`)
- **Feature Backbone:** 3× `Conv2D` (`32`, `64`, `128` filters, `3×3`, ReLU) + `MaxPooling2D(2×2)`
- **Classifier Head:** `Flatten()` -> `Dense(256, relu)` -> `Dropout(0.6)` -> `Dense(1, sigmoid)`
- **Class Mapping:** `0 = Open (Awake)`, `1 = Closed (Sleepy)` (classification threshold `0.5`)

### YOLOv8n-Pose (`src/eye_detection.py`)
- Uses `yolov8n-pose.pt` COCO keypoints `1` (left eye) and `2` (right eye).
- Enforces `KEYPOINT_CONFIDENCE_THRESHOLD = 0.5` and `PrimaryDriverTracker` so passengers do not interfere with the driver's counter.
- Baseline eye crop radius `EYE_SIZE = 20` (`40×40` crop) with optional inter-ocular adaptive scaling.

### Drowsiness Threshold & Score (`src/drowsiness_detector.py`)
- Preserves baseline `EYE_CLOSED_THRESHOLD = 20` frames (plus optional FPS-independent seconds threshold).
- Threshold-progress score:

$$\text{Score} = \min\left(\left\lfloor \frac{\text{closed\_eye\_counter}}{\text{eye\_closed\_threshold}} \times 100 \right\rfloor, 100\right)$$

### Optional Hybrid LSTM (`src/lstm_model.py`)
- The uploaded Kaggle notebook does **not** include LSTM weights; therefore, **Lightweight Detection (`YOLOv8 + CNN`)** is the default mode.
- If valid trained weights are placed at `models/drowsiness_lstm_model.keras`, Hybrid mode (`Sequence=20`, `Feature Dim=256`, `LSTM Units=64`) becomes selectable.

---

## 8. Model Evaluation & Provenance

All reported metrics are stored with clear provenance in [`reports/evaluation_metrics.csv`](reports/evaluation_metrics.csv):

### Verified Kaggle Notebook Outputs (`notebooks/d-project.ipynb`)
- **MRL Validation Accuracy (Epoch 5):** `95.31%` (`val_loss = 0.1238`)
- **MRL Test Accuracy (16,981 images):** `95.29%` (`test_loss = 0.1226`)
- **Class-wise Test Metrics (Cell 13):**
  - `Open (Awake)` (`support=8,591`): Precision `0.98`, Recall `0.92`, F1 `0.95`
  - `Closed (Sleepy)` (`support=8,390`): Precision `0.93`, Recall `0.98`, F1 `0.95`

### Static Comparison Table in Notebook Cell 26 (Unverified Reference)
| Model | Reported Accuracy | Note |
|---|---:|---|
| Traditional Image Processing | 78% | Manually defined in notebook Cell 26 |
| CNN (Only) | 85% | Manually defined in notebook Cell 26 |
| Proposed YOLO + CNN | 91% | Manually defined in notebook Cell 26 |

---

## 9. Project Folder Structure

```text
Driver-Drowsiness-Detection/
├── app.py                              # Streamlit Home page
├── main.py                             # Standalone OpenCV CLI entrypoint
├── config.py                           # Centralized paths & hyperparameters
├── requirements.txt
├── .gitignore
├── .streamlit/config.toml              # Dark navy Streamlit theme
├── pages/
│   ├── 1_Live_Detection.py             # Live WebRTC webcam monitoring
│   ├── 2_Video_Detection.py            # Video upload & DMS sample analysis
│   ├── 3_Image_Detection.py            # Single-image eye-state inspection
│   ├── 4_Model_Performance.py          # Verified metrics & loss/acc curves
│   ├── 5_Dataset_Explorer.py           # Dataset summary & sample browser
│   ├── 6_Detection_History.py          # Local CSV event log & export
│   └── 7_About_Project.py              # Methodology, fixes & credits
├── src/
│   ├── model_loader.py                 # Cached model loading & status checks
│   ├── preprocessing.py                # Safe clamping & batched eye tensors
│   ├── eye_detection.py                # YOLOv8n-Pose + PrimaryDriverTracker
│   ├── cnn_model.py                    # 64x64 CNN + 256-D feature extractor
│   ├── lstm_model.py                   # Optional temporal LSTM architecture
│   ├── inference.py                    # Unified frame & single-image pipeline
│   ├── drowsiness_detector.py          # 6-state machine & cooldown logic
│   ├── webcam.py                       # Standalone OpenCV webcam loop
│   ├── video_processor.py              # MP4/AVI/MOV video processor
│   ├── alert_system.py                 # 440 Hz non-blocking audio alert
│   ├── session_manager.py              # Local CSV detection history
│   ├── ui_theme.py                     # Streamlit CSS & Web Audio helper
│   └── utils.py                        # Numeric sorting, FPS & device helpers
├── scripts/
│   ├── extract_datasets.py             # Safe ZIP extraction (Zip Slip guarded)
│   ├── inspect_datasets.py             # Generates reports/dataset_summary.json
│   ├── download_models.py              # Fetches yolov8n-pose.pt & checks weights
│   ├── train_cnn.py                    # Optional CNN training (--confirm required)
│   └── evaluate_model.py               # Reproducible MRL & DMS evaluation
├── notebooks/d-project.ipynb           # Original Kaggle notebook (preserved)
├── models/README.md                    # Model placement & Kaggle export guide
├── data/README.md                      # Dataset layout & extraction guide
├── reports/                            # dataset_summary.json & evaluation_metrics.csv
├── logs/                               # Local CSV detection_history.csv
└── tests/                              # Pytest unit test suite
```

---

## 10. Installation & Setup (Windows 11)

```powershell
git clone https://github.com/lakshmae/Driver-Drowsiness-Detection.git
cd Driver-Drowsiness-Detection

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> If PowerShell script execution policy blocks `Activate.ps1`, run commands directly via `.venv\Scripts\python.exe` or activate from Command Prompt (`cmd.exe`) with `.venv\Scripts\activate.bat`.

### Download / Place Models & Extract Datasets

```powershell
python scripts/download_models.py
python scripts/extract_datasets.py
python scripts/inspect_datasets.py
python scripts/evaluate_model.py
```

Export `eye_state_cnn_model_finetuned.keras` from your [Kaggle Notebook Output](https://www.kaggle.com/code/mathisripriya/d-project) into `models/eye_state_cnn_model_finetuned.keras`, or optionally train locally once MRL Eye Dataset is extracted:

```powershell
python scripts/train_cnn.py --confirm
```

---

## 11. Running the Application

**Streamlit Web Dashboard (Live WebRTC + Video + Analytics):**

```powershell
streamlit run app.py
```

**Standalone Desktop OpenCV Webcam Mode:**

```powershell
python main.py --source 0
```

**Standalone Video File Mode:**

```powershell
python main.py --source sample_video.mp4
```

**Run Automated Tests:**

```powershell
pytest -v
```

---

## 12. Real-World Applications, Limitations & Future Work

- **Applications:** Fleet fatigue research prototypes, driver-assist HMI prototyping, educational computer vision benchmarks.
- **Limitations:** Reduced accuracy under extreme low light, heavy IR reflection on eyeglasses, extreme head yaw, or occluded eyes (`UNCERTAIN` state).
- **Future Enhancements:** Temporal LSTM training on subject-disjoint video sequences, yawn/MAR fusion, head-pose estimation, and infrared camera support.

---

## 13. Authors, Contributors & References

- **Maintainer / Developer:** [`lakshmae`](https://github.com/lakshmae)
- **Original Kaggle Research Notebook:** [`mathisripriya` — `d-project`](https://www.kaggle.com/code/mathisripriya/d-project)
- **Datasets:** MRL Eye Dataset, Closed Eyes in the Wild (CEW), Simuletic DMS Dataset
- **Frameworks:** Ultralytics YOLOv8, TensorFlow/Keras, OpenCV, Streamlit & Streamlit WebRTC
