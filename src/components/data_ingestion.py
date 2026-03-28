import os
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.logger import get_logger
from src.utils.common import load_config, ensure_dir

logger = get_logger(__name__)


class DataIngestion:
    """
    Scans the dataset directory, validates class folders,
    and builds a pandas DataFrame with (filepath, label, class_name).
    """

    def __init__(self, config_path: str = "src/config/config.yaml"):
        self.cfg = load_config(config_path)
        self.root_dir   = self.cfg.data.root_dir
        self.classes    = self.cfg.data.classes
        self.random_seed = self.cfg.data.random_seed

    # ── Public API ─────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        """
        Validate dataset, build manifest DataFrame.

        Returns:
            df with columns: [filepath, label, class_name]
        """
        logger.info("=" * 60)
        logger.info("DATA INGESTION — START")
        logger.info(f"Root directory : {self.root_dir}")
        logger.info(f"Expected classes: {self.classes}")

        self._validate_root()
        df = self._build_manifest()
        self._log_stats(df)

        logger.info("DATA INGESTION — COMPLETE")
        return df

    # ── Private helpers ────────────────────────────────────────────────

    def _validate_root(self) -> None:
        if not os.path.isdir(self.root_dir):
            raise FileNotFoundError(
                f"Dataset root not found: {self.root_dir}\n"
                "Please verify the path in src/config/config.yaml"
            )

        missing = []
        for cls in self.classes:
            cls_path = os.path.join(self.root_dir, cls)
            if not os.path.isdir(cls_path):
                missing.append(cls)

        if missing:
            raise ValueError(
                f"Missing class folders in {self.root_dir}: {missing}\n"
                f"Found folders: {os.listdir(self.root_dir)}"
            )

        logger.info("All class folders validated OK.")

    def _build_manifest(self) -> pd.DataFrame:
        VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        records = []

        for label, cls_name in enumerate(self.classes):
            cls_dir = os.path.join(self.root_dir, cls_name)
            files   = list(Path(cls_dir).rglob("*"))
            valid   = [f for f in files if f.suffix.lower() in VALID_EXT]
            skipped = len(files) - len(valid)

            for fp in valid:
                records.append({
                    "filepath":   str(fp),
                    "label":      label,
                    "class_name": cls_name,
                })

            logger.info(f"  [{cls_name:>8}]  {len(valid):4d} images  |  {skipped} skipped")

        df = pd.DataFrame(records).sample(frac=1, random_state=self.random_seed).reset_index(drop=True)
        return df

    def _log_stats(self, df: pd.DataFrame) -> None:
        logger.info("-" * 40)
        logger.info(f"Total images : {len(df)}")
        logger.info(f"Classes      : {df['class_name'].nunique()}")
        dist = df["class_name"].value_counts()
        logger.info("Class distribution:")
        for cls, cnt in dist.items():
            bar = "█" * (cnt // 20)
            logger.info(f"  {cls:>10}: {cnt:4d}  {bar}")
        logger.info("-" * 40)
