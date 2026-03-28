"""
training_pipeline.py
────────────────────
Orchestrates the full training flow:
    DataIngestion → DataPreprocessing → ModelTrainer → ModelEvaluation
"""

import time

from src.components.data_ingestion    import DataIngestion
from src.components.data_preprocessing import DataPreprocessing
from src.components.model_trainer      import ModelTrainer
from src.components.model_evaluation   import ModelEvaluation
from src.logger                        import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """
    Single entry-point that wires all training components together.
    Call TrainingPipeline().run() to execute the full pipeline.
    """

    def __init__(self, config_path: str = "src/config/config.yaml"):
        self.config_path = config_path

    def run(self) -> None:
        start = time.time()
        logger.info("╔══════════════════════════════════════════════╗")
        logger.info("║        TRAINING PIPELINE — BEGIN             ║")
        logger.info("╚══════════════════════════════════════════════╝")

        # ── Stage 1: Data Ingestion ────────────────────────────────────
        logger.info("\n[Stage 1/4]  Data Ingestion")
        ingestion = DataIngestion(self.config_path)
        df = ingestion.run()

        # ── Stage 2: Preprocessing ────────────────────────────────────
        logger.info("\n[Stage 2/4]  Data Preprocessing")
        preprocessor = DataPreprocessing(self.config_path)
        train_ds, val_ds = preprocessor.run(df)

        # ── Stage 3: Model Training ───────────────────────────────────
        logger.info("\n[Stage 3/4]  Model Training")
        trainer = ModelTrainer(self.config_path)
        model, history = trainer.run(train_ds, val_ds)

        # ── Stage 4: Evaluation ───────────────────────────────────────
        logger.info("\n[Stage 4/4]  Model Evaluation")
        evaluator = ModelEvaluation(self.config_path)
        metrics = evaluator.run(model, val_ds, history)

        elapsed = time.time() - start
        logger.info("\n╔══════════════════════════════════════════════╗")
        logger.info("║        TRAINING PIPELINE — COMPLETE          ║")
        logger.info(f"║  Total time   : {elapsed/60:.1f} minutes              ║")
        logger.info(f"║  Val Accuracy : {metrics['accuracy']:.4f}                    ║")
        logger.info(f"║  Macro F1     : {metrics['macro_f1']:.4f}                    ║")
        logger.info("╚══════════════════════════════════════════════╝")
