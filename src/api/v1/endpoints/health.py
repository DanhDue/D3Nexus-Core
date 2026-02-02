"""
Health check endpoint.

Provides system health status for monitoring and load balancing.
"""

from datetime import datetime

from fastapi import APIRouter

from src.core.config import settings
from src.models.schemas import HealthCheckResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="Health Check",
    description="Returns the health status of the API service.",
)
async def health_check() -> HealthCheckResponse:
    """
    Check API health status.

    Returns:
        HealthCheckResponse: Service health information.
    """
    return HealthCheckResponse(
        status="healthy",
        version="1.0.0",
        environment=settings.app_env,
        timestamp=datetime.utcnow(),
    )
