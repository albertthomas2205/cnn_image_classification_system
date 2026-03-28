"""
train.py
────────
CLI entry-point for training.

Usage:
    python train.py
    python train.py --config src/config/config.yaml
"""

import argparse
import sys

from src.pipeline.training_pipeline import TrainingPipeline
from src.logger import get_logger

logger = get_logger("train")


def parse_args():
    parser = argparse.ArgumentParser(description="CNN Image Classifier — Training")
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/config.yaml",
        help="Path to config YAML file (default: src/config/config.yaml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger.info(f"Config: {args.config}")

    try:
        pipeline = TrainingPipeline(config_path=args.config)
        pipeline.run()
    except FileNotFoundError as e:
        logger.error(f"FileNotFoundError: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)
