"""
Main API v1 router.

Aggregates all v1 endpoint routers into a single router.
"""

from fastapi import APIRouter

from src.api.v1.endpoints import health, model_training, websocket

# Create main v1 router
api_router = APIRouter()

# Include endpoint routers
api_router.include_router(
    health.router,
    tags=["Health"],
)

api_router.include_router(
    model_training.router,
    prefix="/model",
    tags=["Model Training"],
)

api_router.include_router(
    websocket.router,
    tags=["WebSocket"],
)
