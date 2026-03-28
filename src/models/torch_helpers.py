from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TorchClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        return self.head(x)


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# ── Model builders ─────────────────────────────────────────────────────────

def _load_mobilenet_v2(pretrained: bool) -> Tuple[nn.Module, int]:
    try:
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
    except AttributeError:
        model = models.mobilenet_v2(pretrained=pretrained)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Identity()
    return model, in_features


def _load_resnet50(pretrained: bool) -> Tuple[nn.Module, int]:
    try:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
    except AttributeError:
        model = models.resnet50(pretrained=pretrained)
    in_features = model.fc.in_features
    model.fc = nn.Identity()
    return model, in_features


def _load_efficientnet_b0(pretrained: bool) -> Tuple[nn.Module, int]:
    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    except AttributeError:
        model = models.efficientnet_b0(pretrained=pretrained)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Identity()
    return model, in_features


def build_model_from_config(cfg, pretrained_override: bool | None = None) -> nn.Module:
    backbone = cfg.model.backbone
    num_classes = int(cfg.model.num_classes)
    dense_units = int(cfg.model.dense_units)
    dropout_rate = float(cfg.model.dropout_rate)

    if backbone == "custom":
        return CustomCNN(num_classes=num_classes)

    pretrained = bool(cfg.model.pretrained) if pretrained_override is None else bool(pretrained_override)

    if backbone == "MobileNetV2":
        base, in_features = _load_mobilenet_v2(pretrained)
    elif backbone == "ResNet50":
        base, in_features = _load_resnet50(pretrained)
    elif backbone == "EfficientNetB0":
        base, in_features = _load_efficientnet_b0(pretrained)
    else:
        raise ValueError(
            f"Unknown backbone '{backbone}'. "
            "Choose from: MobileNetV2 | ResNet50 | EfficientNetB0 | custom"
        )

    head = nn.Sequential(
        nn.Linear(in_features, dense_units),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout_rate),
        nn.Linear(dense_units, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )

    return TorchClassifier(base, head)


def freeze_backbone(model: nn.Module, trainable: bool) -> None:
    if not hasattr(model, "backbone"):
        return
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def unfreeze_top_layers(model: nn.Module, n_layers: int = 20) -> int:
    if not hasattr(model, "backbone"):
        return 0
    params = list(model.backbone.parameters())
    if not params:
        return 0
    for param in params:
        param.requires_grad = False
    for param in params[-n_layers:]:
        param.requires_grad = True
    return sum(1 for p in model.backbone.parameters() if p.requires_grad)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_transforms(
    img_size: Tuple[int, int],
    pretrained: bool,
    augment: bool,
    zoom_range: Tuple[float, float] = (0.85, 1.0),
) -> transforms.Compose:
    ops = []

    if augment:
        ops.append(transforms.RandomResizedCrop(img_size, scale=zoom_range))
        ops.append(transforms.RandomHorizontalFlip())
        ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
        ops.append(transforms.RandomRotation(15))
    else:
        ops.append(transforms.Resize(img_size))

    ops.append(transforms.ToTensor())

    if pretrained:
        ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))

    return transforms.Compose(ops)
