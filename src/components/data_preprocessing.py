from typing import Tuple

import os
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.logger import get_logger
from src.models.torch_helpers import build_transforms
from src.utils.common import load_config

logger = get_logger(__name__)


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["filepath"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img_path = self.paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class DataPreprocessing:
    """
    Converts a raw DataFrame (filepath, label) into
    PyTorch Dataset / DataLoader pipelines for train and validation.

    Pipeline:
        Load → Resize 224x224 → Normalize → Augment (train only)
        → Batch
    """

    def __init__(self, config_path: str = "src/config/config.yaml"):
        self.cfg = load_config(config_path)
        self.img_size = tuple(self.cfg.data.image_size)
        self.batch_size = int(self.cfg.data.batch_size)
        self.val_split = float(self.cfg.data.val_split)
        self.seed = int(self.cfg.data.random_seed)
        self.num_classes = int(self.cfg.model.num_classes)
        self.num_workers = min(4, os.cpu_count() or 2)

        self.use_imagenet_norm = bool(self.cfg.model.pretrained) and self.cfg.model.backbone != "custom"

    # ── Public API ─────────────────────────────────────────────────────

    def run(self, df: pd.DataFrame) -> Tuple[DataLoader, DataLoader]:
        """
        Build train and validation DataLoader from manifest DataFrame.

        Args:
            df: DataFrame with columns [filepath, label, class_name]

        Returns:
            (train_loader, val_loader)
        """
        logger.info("=" * 60)
        logger.info("DATA PREPROCESSING — START")

        train_df, val_df = self._split(df)
        train_loader = self._build_loader(train_df, augment=True, shuffle=True)
        val_loader = self._build_loader(val_df, augment=False, shuffle=False)

        logger.info(f"Train batches : {len(train_loader)}")
        logger.info(f"Val   batches : {len(val_loader)}")
        logger.info("DATA PREPROCESSING — COMPLETE")
        return train_loader, val_loader

    # ── Split ──────────────────────────────────────────────────────────

    def _split(self, df: pd.DataFrame):
        train_df, val_df = train_test_split(
            df,
            test_size=self.val_split,
            stratify=df["label"],
            random_state=self.seed,
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        logger.info(f"Train samples : {len(train_df)}")
        logger.info(f"Val   samples : {len(val_df)}")
        return train_df, val_df

    # ── Dataset / DataLoader builder ────────────────────────────────────

    def _build_loader(self, df: pd.DataFrame, augment: bool, shuffle: bool) -> DataLoader:
        transform = build_transforms(
            img_size=self.img_size,
            pretrained=self.use_imagenet_norm,
            augment=augment,
        )
        dataset = ImageDataset(df, transform=transform)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        return loader
