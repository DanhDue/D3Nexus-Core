"""
Wake-word model trainer.

This module provides functionality for training custom wake-word
detection models with TFLite and CoreML export capabilities.
"""

import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.config import settings
from src.models.schemas import ModelFormat, TrainingStatus

logger = logging.getLogger(__name__)


class WakeWordTrainer:
    """
    Trains wake-word detection models.

    This class handles the full training pipeline including:
    - Data preparation
    - Model architecture creation
    - Training execution
    - Model export to TFLite/CoreML formats
    """

    def __init__(
        self,
        keyword: str,
        output_dir: Optional[str] = None,
    ) -> None:
        """
        Initialize the WakeWordTrainer.

        Args:
            keyword: The wake-word keyword to train.
            output_dir: Directory for model outputs.
        """
        self.keyword = keyword
        self.output_dir = Path(output_dir or settings.model_output_dir)
        self.job_id = str(uuid.uuid4())
        self._tensorflow: Optional[Any] = None
        self._coremltools: Optional[Any] = None

        # Training state
        self.status = TrainingStatus.PENDING
        self.progress = 0.0
        self.current_epoch = 0
        self.metrics: Dict[str, Any] = {}

    def _get_tensorflow(self) -> Any:
        """Lazy load TensorFlow."""
        if self._tensorflow is None:
            try:
                import tensorflow as tf

                self._tensorflow = tf
            except ImportError as e:
                logger.error("TensorFlow not installed")
                raise ImportError("TensorFlow is required for training") from e
        return self._tensorflow

    def _get_coremltools(self) -> Any:
        """Lazy load CoreMLTools."""
        if self._coremltools is None:
            try:
                import coremltools as ct

                self._coremltools = ct
            except ImportError as e:
                logger.error("CoreMLTools not installed")
                raise ImportError("CoreMLTools is required for CoreML export") from e
        return self._coremltools

    def create_model(
        self,
        input_shape: tuple = (13, 32),
        num_classes: int = 2,
    ) -> Any:
        """
        Create the wake-word detection model architecture.

        Args:
            input_shape: Shape of MFCC input (n_mfcc, time_frames).
            num_classes: Number of output classes.

        Returns:
            Compiled Keras model.
        """
        tf = self._get_tensorflow()

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=input_shape),
                tf.keras.layers.Reshape((input_shape[0], input_shape[1], 1)),
                # Convolutional layers
                tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
                # Dense layers
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        return model

    async def train(
        self,
        epochs: int = 50,
        learning_rate: float = 0.001,
        export_formats: Optional[List[ModelFormat]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the training pipeline.

        Args:
            epochs: Number of training epochs.
            learning_rate: Training learning rate.
            export_formats: Target export formats.

        Returns:
            Training results and exported model paths.
        """
        export_formats = export_formats or [ModelFormat.TFLITE, ModelFormat.COREML]

        self.status = TrainingStatus.IN_PROGRESS
        logger.info(f"Starting training for keyword: {self.keyword}")

        try:
            tf = self._get_tensorflow()

            # Create output directory
            keyword_dir = self.output_dir / self.keyword
            keyword_dir.mkdir(parents=True, exist_ok=True)

            # Create model
            model = self.create_model()

            # TODO: Load actual training data
            # For now, using synthetic data for demonstration
            x_train, y_train = self._generate_synthetic_data(1000)
            x_val, y_val = self._generate_synthetic_data(200)

            # Custom callback for progress tracking
            class ProgressCallback(tf.keras.callbacks.Callback):
                def __init__(self, trainer: "WakeWordTrainer", total_epochs: int):
                    super().__init__()
                    self.trainer = trainer
                    self.total_epochs = total_epochs

                def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
                    self.trainer.current_epoch = epoch + 1
                    self.trainer.progress = ((epoch + 1) / self.total_epochs) * 100
                    self.trainer.metrics = {
                        "loss": float(logs.get("loss", 0)),
                        "accuracy": float(logs.get("accuracy", 0)),
                        "val_loss": float(logs.get("val_loss", 0)),
                        "val_accuracy": float(logs.get("val_accuracy", 0)),
                    }

            # Train the model
            history = model.fit(
                x_train,
                y_train,
                validation_data=(x_val, y_val),
                epochs=epochs,
                batch_size=32,
                callbacks=[ProgressCallback(self, epochs)],
                verbose=0,
            )

            # Export models
            exported_paths = {}

            if ModelFormat.TFLITE in export_formats:
                tflite_path = self._export_tflite(model, keyword_dir)
                exported_paths["tflite"] = str(tflite_path)

            if ModelFormat.COREML in export_formats:
                try:
                    coreml_path = self._export_coreml(model, keyword_dir)
                    exported_paths["coreml"] = str(coreml_path)
                except Exception as e:
                    logger.warning(f"CoreML export failed: {e}")
                    exported_paths["coreml_error"] = str(e)

            self.status = TrainingStatus.COMPLETED
            self.progress = 100.0

            return {
                "job_id": self.job_id,
                "keyword": self.keyword,
                "status": self.status.value,
                "epochs_completed": epochs,
                "final_metrics": self.metrics,
                "exported_models": exported_paths,
                "completed_at": datetime.utcnow().isoformat(),
            }

        except Exception as e:
            self.status = TrainingStatus.FAILED
            logger.error(f"Training failed: {e}")
            raise

    def _generate_synthetic_data(
        self,
        num_samples: int,
    ) -> tuple:
        """
        Generate synthetic training data for demonstration.

        Args:
            num_samples: Number of samples to generate.

        Returns:
            Tuple of (features, labels).
        """
        import numpy as np

        # Generate random MFCC-like features
        x = np.random.randn(num_samples, 13, 32).astype(np.float32)
        y = np.random.randint(0, 2, num_samples)

        return x, y

    def _export_tflite(
        self,
        model: Any,
        output_dir: Path,
    ) -> Path:
        """
        Export model to TFLite format.

        Args:
            model: Trained Keras model.
            output_dir: Output directory.

        Returns:
            Path to exported model.
        """
        tf = self._get_tensorflow()

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        output_path = output_dir / f"{self.keyword}_wakeword.tflite"
        with open(output_path, "wb") as f:
            f.write(tflite_model)

        logger.info(f"Exported TFLite model to: {output_path}")
        return output_path

    def _export_coreml(
        self,
        model: Any,
        output_dir: Path,
    ) -> Path:
        """
        Export model to CoreML format.

        Args:
            model: Trained Keras model.
            output_dir: Output directory.

        Returns:
            Path to exported model.
        """
        ct = self._get_coremltools()
        tf = self._get_tensorflow()

        # Convert to CoreML
        coreml_model = ct.convert(
            model,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS15,
        )

        output_path = output_dir / f"{self.keyword}_wakeword.mlpackage"
        coreml_model.save(str(output_path))

        logger.info(f"Exported CoreML model to: {output_path}")
        return output_path


# Active training jobs registry
_active_jobs: Dict[str, WakeWordTrainer] = {}


def create_training_job(keyword: str) -> WakeWordTrainer:
    """
    Create a new training job.

    Args:
        keyword: Wake-word keyword to train.

    Returns:
        WakeWordTrainer instance.
    """
    trainer = WakeWordTrainer(keyword=keyword)
    _active_jobs[trainer.job_id] = trainer
    return trainer


def get_training_job(job_id: str) -> Optional[WakeWordTrainer]:
    """
    Get a training job by ID.

    Args:
        job_id: The job identifier.

    Returns:
        WakeWordTrainer instance or None.
    """
    return _active_jobs.get(job_id)
