# Models Directory

Place trained model weights in this folder:

| File | Purpose | Status / Source |
|---|---|---|
| `yolov8n-pose.pt` | YOLOv8 Nano Pose keypoint detector | Auto-downloaded by `python scripts/download_models.py` |
| `eye_state_cnn_model_finetuned.keras` | Trained 64×64 grayscale eye-state CNN | Export from [Kaggle Notebook](https://www.kaggle.com/code/mathisripriya/d-project) Output tab, or train locally with `python scripts/train_cnn.py --confirm` |
| `drowsiness_lstm_model.keras` | Optional temporal LSTM classifier (Hybrid mode) | Optional; Hybrid mode stays disabled until valid weights are supplied |

> **Note:** Large binary weights are excluded from Git tracking via `.gitignore`. Never commit fabricated placeholder weights.
