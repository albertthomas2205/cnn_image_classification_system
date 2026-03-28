"""
test_model.py
-------------
Simple POST API to receive an image and return model predictions.

Run:
    uvicorn test_model:app --host 0.0.0.0 --port 8000
"""

from io import BytesIO
import os

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from src.models.torch_helpers import build_model_from_config, build_transforms
from src.utils.common import load_config

app = FastAPI(title="CNN Image Classifier API", version="1.0")

# Set an explicit model path if you want to bypass config defaults.
MODEL_PATH = "/home/ihub/Albert/ai_projects/cnn/cnn-image-classifier/artifacts/model/best_model.pt"
# Optional: use config for classes + image size
CONFIG_PATH = "/home/ihub/Albert/ai_projects/cnn/cnn-image-classifier/src/config/config.yaml"

# Load model once per process
_model_singleton = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    _cfg_obj = load_config(CONFIG_PATH)
except FileNotFoundError:
    _cfg_obj = None

_classes = (
    _cfg_obj.data.classes
    if _cfg_obj
    else ["bike", "cars", "cats", "dogs", "flowers", "horses", "human"]
)
_img_size = tuple(_cfg_obj.data.image_size) if _cfg_obj else (224, 224)
_use_imagenet_norm = bool(_cfg_obj.model.pretrained) and _cfg_obj.model.backbone != "custom" if _cfg_obj else False
_transform = build_transforms(img_size=_img_size, pretrained=_use_imagenet_norm, augment=False)


def _get_model() -> torch.nn.Module:
    global _model_singleton
    if _model_singleton is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at: {MODEL_PATH}\n"
                "Please run  python train.py  first."
            )
        if _cfg_obj is None:
            raise FileNotFoundError(
                f"Config not found at: {CONFIG_PATH}\n"
                "Please verify CONFIG_PATH or provide a valid config.yaml."
            )
        model = build_model_from_config(_cfg_obj, pretrained_override=False)
        ckpt = torch.load(MODEL_PATH, map_location=_device)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        model.to(_device)
        model.eval()
        _model_singleton = model
    return _model_singleton


def _preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    pil_img = pil_img.convert("RGB")
    return _transform(pil_img).unsqueeze(0).to(_device)


def _predict(pil_img: Image.Image) -> dict:
    model = _get_model()
    tensor = _preprocess_image(pil_img)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_class = _classes[pred_idx]
    confidence = float(probs[pred_idx])

    all_probs = {cls: round(float(p), 6) for cls, p in zip(_classes, probs)}
    top3 = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:3]

    return {
        "predicted_class": pred_class,
        "confidence": round(confidence, 4),
        "confidence_pct": f"{confidence*100:.2f}%",
        "all_probabilities": all_probs,
        "top3": top3,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")

    try:
        data = await file.read()
        pil_img = Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    try:
        result = _predict(pil_img)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return result
