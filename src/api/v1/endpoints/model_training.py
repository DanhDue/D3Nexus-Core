"""
Model training endpoints.

Provides endpoints for initiating and monitoring wake-word model training.
"""

import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from src.models.schemas import (
    TrainModelRequest,
    TrainModelResponse,
    TrainingStatus,
    TrainingStatusResponse,
)
from src.trainers.wakeword_trainer import create_training_job, get_training_job

logger = logging.getLogger(__name__)

router = APIRouter()


async def _run_training_job(
    job_id: str,
    keyword: str,
    epochs: int,
    learning_rate: float,
    export_formats: list,
) -> None:
    """
    Background task for running model training.

    Args:
        job_id: Training job identifier.
        keyword: Wake-word keyword.
        epochs: Number of training epochs.
        learning_rate: Training learning rate.
        export_formats: Target export formats.
    """
    logger.info(f"Starting background training job: {job_id}")

    trainer = get_training_job(job_id)
    if trainer is None:
        logger.error(f"Training job not found: {job_id}")
        return

    try:
        result = await trainer.train(
            epochs=epochs,
            learning_rate=learning_rate,
            export_formats=export_formats,
        )
        logger.info(f"Training completed: {result}")
    except Exception as e:
        logger.error(f"Training failed: {e}")


@router.post(
    "/train",
    response_model=TrainModelResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start Model Training",
    description="Initiates a new wake-word model training job.",
)
async def train_model(
    request: TrainModelRequest,
    background_tasks: BackgroundTasks,
) -> TrainModelResponse:
    """
    Start a new model training job.

    Args:
        request: Training configuration.
        background_tasks: FastAPI background tasks handler.

    Returns:
        TrainModelResponse: Job details and status.
    """
    logger.info(f"Received training request for keyword: {request.keyword}")

    # Create training job
    trainer = create_training_job(keyword=request.keyword)

    # Schedule background training
    background_tasks.add_task(
        _run_training_job,
        job_id=trainer.job_id,
        keyword=request.keyword,
        epochs=request.epochs,
        learning_rate=request.learning_rate,
        export_formats=request.export_formats,
    )

    return TrainModelResponse(
        success=True,
        message="Training job started",
        job_id=trainer.job_id,
        keyword=request.keyword,
        status=TrainingStatus.PENDING,
        estimated_duration_seconds=request.epochs * 2,  # Rough estimate
    )


@router.get(
    "/train/{job_id}",
    response_model=TrainingStatusResponse,
    summary="Get Training Status",
    description="Returns the current status of a training job.",
)
async def get_training_status(job_id: str) -> TrainingStatusResponse:
    """
    Get the status of a training job.

    Args:
        job_id: Training job identifier.

    Returns:
        TrainingStatusResponse: Current job status and metrics.

    Raises:
        HTTPException: If job is not found.
    """
    trainer = get_training_job(job_id)

    if trainer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training job not found: {job_id}",
        )

    from datetime import datetime

    return TrainingStatusResponse(
        success=True,
        message="Job status retrieved",
        job_id=trainer.job_id,
        status=trainer.status,
        progress_percent=trainer.progress,
        current_epoch=trainer.current_epoch,
        total_epochs=50,  # Default; should be stored in trainer
        metrics=trainer.metrics if trainer.metrics else None,
        created_at=datetime.utcnow(),  # Should be stored in trainer
        completed_at=None,
    )
