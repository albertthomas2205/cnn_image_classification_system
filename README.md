# 🧠 CNN Image Classification System

A production-ready deep learning pipeline for classifying images into 7 categories:
**bike · cars · cats · dogs · flowers · horses · human**

Built with PyTorch, MobileNetV2 Transfer Learning, and Streamlit.

---

## 📁 Project Structure

```
cnn-image-classifier/
├── data/
├── artifacts/
│   ├── model/              # Saved model (.pt)
│   ├── logs/               # TensorBoard & CSV logs
│   ├── checkpoints/        # Epoch checkpoints
│   └── evaluation/         # Metrics, confusion matrix, report
├── src/
│   ├── config/config.yaml  # All hyperparameters (edit here)
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_preprocessing.py
│   │   ├── model_trainer.py
│   │   └── model_evaluation.py
│   ├── pipeline/
│   │   ├── training_pipeline.py
│   │   └── prediction_pipeline.py
│   ├── utils/common.py
│   └── logger.py
├── app.py                  # Streamlit UI
├── train.py                # Training entry point
├── requirements.txt
└── Dockerfile
```

---

## ⚙️ Setup

### 1. Clone / extract the project
```bash
cd cnn-image-classifier
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure dataset path
Edit `src/config/config.yaml`:
```yaml
data:
  root_dir: /home/ihub/Downloads/archive/data   # <-- update if different
```

---

## 🏋️ Training

```bash
python train.py
```

This runs the full 4-stage pipeline:
1. **Data Ingestion** — validates and scans dataset
2. **Preprocessing** — resize, normalize, augment, split 80/20
3. **Model Training** — Phase 1 (head only) + Phase 2 (fine-tune)
4. **Evaluation** — saves metrics, confusion matrix, training curves

Training artifacts are saved to `artifacts/`.

### Monitor with TensorBoard
```bash
tensorboard --logdir artifacts/logs
```

---

## 🖥️ Run Streamlit App

```bash
streamlit run app.py
```

Open browser at: **http://localhost:8501**

Features:
- Upload any image (JPG / PNG)
- View prediction + confidence score
- See top-3 predictions
- Full probability bar chart for all 7 classes
- View confusion matrix and training curves

---

## 🐳 Docker

```bash
# Build
docker build -t cnn-image-classifier:latest .

# Run
docker run -p 8501:8501 cnn-image-classifier:latest

# With GPU
docker run --gpus all -p 8501:8501 cnn-image-classifier:latest
```

---

## 📊 Expected Results

| Metric     | Expected Value |
|------------|----------------|
| Accuracy   | ≥ 85%          |
| Macro F1   | ≥ 83%          |
| Backbone   | MobileNetV2    |
| Input Size | 224 × 224      |

---

## 🔧 Configuration

All hyperparameters live in `src/config/config.yaml`.  
**Never hardcode values in Python files.**

Key settings:
```yaml
model:
  backbone: MobileNetV2     # MobileNetV2 | ResNet50 | EfficientNetB0 | custom
training:
  epochs: 50
  learning_rate: 0.001
  fine_tune_lr: 0.0001
```

---

## 📝 License
MIT License — Free to use and modify.
