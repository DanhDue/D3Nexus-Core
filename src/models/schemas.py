"""
Pydantic schemas for API request/response validation.

This module defines the data transfer objects (DTOs) used throughout
the API for validating incoming requests and serializing responses.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# =============================================================================
# Enums
# =============================================================================


class ModelFormat(str, Enum):
    """Supported model export formats."""

    TFLITE = "tflite"
    COREML = "coreml"
    ONNX = "onnx"


class TrainingStatus(str, Enum):
    """Training job status."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


# =============================================================================
# Base Schemas
# =============================================================================


class BaseResponseSchema(BaseModel):
    """Base schema for API responses."""

    success: bool = Field(default=True, description="Request success status")
    message: str = Field(default="OK", description="Response message")


class ErrorResponseSchema(BaseModel):
    """Schema for error responses."""

    success: bool = Field(default=False)
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Detailed error info")


# =============================================================================
# Model Training Schemas
# =============================================================================


class TrainModelRequest(BaseModel):
    """Request schema for initiating model training."""

    keyword: str = Field(
        ...,
        min_length=2,
        max_length=50,
        description="Wake word keyword to train",
        examples=["hey_due", "ok_nexus"],
    )
    export_formats: List[ModelFormat] = Field(
        default=[ModelFormat.TFLITE, ModelFormat.COREML],
        description="Target export formats for the trained model",
    )
    epochs: int = Field(
        default=50,
        ge=10,
        le=500,
        description="Number of training epochs",
    )
    learning_rate: float = Field(
        default=0.001,
        ge=0.0001,
        le=0.1,
        description="Training learning rate",
    )


class TrainModelResponse(BaseResponseSchema):
    """Response schema for training initiation."""

    job_id: str = Field(..., description="Unique training job identifier")
    keyword: str = Field(..., description="Keyword being trained")
    status: TrainingStatus = Field(
        default=TrainingStatus.PENDING,
        description="Current job status",
    )
    estimated_duration_seconds: Optional[int] = Field(
        default=None,
        description="Estimated training duration",
    )


class TrainingStatusResponse(BaseResponseSchema):
    """Response schema for training status queries."""

    job_id: str = Field(..., description="Training job identifier")
    status: TrainingStatus = Field(..., description="Current status")
    progress_percent: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Training progress percentage",
    )
    current_epoch: Optional[int] = Field(default=None, description="Current epoch")
    total_epochs: Optional[int] = Field(default=None, description="Total epochs")
    metrics: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Training metrics (loss, accuracy, etc.)",
    )
    created_at: datetime = Field(..., description="Job creation timestamp")
    completed_at: Optional[datetime] = Field(
        default=None,
        description="Job completion timestamp",
    )


# =============================================================================
# Audio Processing Schemas
# =============================================================================


class AudioFeatures(BaseModel):
    """Schema for extracted audio features."""

    mfcc: List[List[float]] = Field(..., description="MFCC coefficients")
    sample_rate: int = Field(..., description="Audio sample rate in Hz")
    duration_seconds: float = Field(..., description="Audio duration")
    rms_energy: float = Field(..., description="RMS energy level")


class AudioProcessRequest(BaseModel):
    """Request schema for audio processing."""

    audio_base64: str = Field(..., description="Base64-encoded audio data")
    sample_rate: int = Field(
        default=16000,
        ge=8000,
        le=48000,
        description="Expected sample rate",
    )
    extract_mfcc: bool = Field(
        default=True,
        description="Whether to extract MFCC features",
    )


# =============================================================================
# Health Check Schemas
# =============================================================================


class HealthCheckResponse(BaseModel):
    """Response schema for health check endpoint."""

    status: str = Field(default="healthy", description="Service health status")
    version: str = Field(default="1.0.0", description="API version")
    environment: str = Field(..., description="Current environment")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response timestamp",
    )


# =============================================================================
# WebSocket Schemas
# =============================================================================


class WebSocketMessage(BaseModel):
    """Schema for WebSocket messages."""

    type: str = Field(..., description="Message type")
    payload: Dict[str, Any] = Field(
        default_factory=dict,
        description="Message payload",
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Message timestamp",
    )
