"""
prediction_pipeline.py
──────────────────────
Handles single-image inference.
Designed to be called from Streamlit UI or CLI.
Model is loaded once (singleton pattern / st.cache_resource).
"""

import os
from typing import Dict, Union

import numpy as np
import torch
from PIL import Image

from src.logger import get_logger
from src.models.torch_helpers import build_model_from_config, build_transforms
from src.utils.common import load_config

logger = get_logger(__name__)

# Module-level singleton — model loaded only once per process
_model_singleton = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model(model_path: str, cfg) -> torch.nn.Module:
    """Load model once and cache in module-level variable."""
    global _model_singleton
    if _model_singleton is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found at: {model_path}\n"
                "Please run  python train.py  first."
            )
        logger.info(f"Loading model from: {model_path}")
        model = build_model_from_config(cfg, pretrained_override=False)
        ckpt = torch.load(model_path, map_location=_device)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        model.to(_device)
        model.eval()
        _model_singleton = model
        logger.info("Model loaded successfully.")
    return _model_singleton


class PredictionPipeline:
    """
    Accepts a PIL Image or file path, preprocesses it identically
    to training, and returns the predicted class + confidence.
    """

    def __init__(self, config_path: str = "src/config/config.yaml"):
        self.cfg = load_config(config_path)
        self.classes = self.cfg.data.classes
        self.img_size = tuple(self.cfg.data.image_size)
        self.model_path = os.path.join(self.cfg.artifacts.model_dir, "best_model.pt")
        self.use_imagenet_norm = bool(self.cfg.model.pretrained) and self.cfg.model.backbone != "custom"
        self.transform = build_transforms(
            img_size=self.img_size,
            pretrained=self.use_imagenet_norm,
            augment=False,
        )

    # ── Public API ─────────────────────────────────────────────────────

    def predict(self, image_input: Union[str, Image.Image]) -> Dict:
        """
        Classify an image.

        Args:
            image_input: PIL Image object  OR  path string to an image file

        Returns:
            {
                "predicted_class":    "cats",
                "confidence":         0.9421,
                "confidence_pct":     "94.21%",
                "all_probabilities":  {"bike": 0.01, "cars": 0.02, ...},
                "top3": [("cats", 0.94), ("dogs", 0.04), ("human", 0.01)]
            }
        """
        model = get_model(self.model_path, self.cfg)
        tensor = self._preprocess(image_input)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(probs))
        pred_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        all_probs = {cls: round(float(p), 6) for cls, p in zip(self.classes, probs)}
        top3 = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:3]

        result = {
            "predicted_class": pred_class,
            "confidence": round(confidence, 4),
            "confidence_pct": f"{confidence*100:.2f}%",
            "all_probabilities": all_probs,
            "top3": top3,
        }
        logger.info(f"Prediction: {pred_class}  ({confidence*100:.2f}%)")
        return result

    # ── Preprocessing ──────────────────────────────────────────────────

    def _preprocess(self, image_input: Union[str, Image.Image]) -> torch.Tensor:
        """Load / accept image, resize, normalize, add batch dim."""
        if isinstance(image_input, str):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input)}")

        tensor = self.transform(pil_img).unsqueeze(0).to(_device)
        return tensor
