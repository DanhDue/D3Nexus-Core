"""
D3Nexus-Core: AI Brain Backend

FastAPI application for the voice assistant ecosystem.
Provides model training, AI orchestration, and real-time audio processing.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.v1.router import api_router
from src.core.config import settings
from src.middlewares.logging import LoggingMiddleware, setup_logging
from src.models.database import init_db

# Configure logging
setup_logging(
    level=logging.DEBUG if settings.debug else logging.INFO,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.

    Handles startup and shutdown events.

    Args:
        app: FastAPI application instance.

    Yields:
        None
    """
    # Startup
    logger.info(f"Starting {settings.app_name}...")
    logger.info(f"Environment: {settings.app_env}")
    logger.info(f"Debug mode: {settings.debug}")

    # Initialize database
    try:
        await init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.warning(f"Database initialization skipped: {e}")

    yield

    # Shutdown
    logger.info("Shutting down...")

    # Cleanup AI orchestrator
    from src.services.ai_orchestrator import get_orchestrator

    orchestrator = await get_orchestrator()
    await orchestrator.close()

    logger.info("Shutdown complete")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    description=(
        "AI Brain Backend for D3Nexus Voice Assistant Ecosystem. "
        "Provides wake-word model training, AI orchestration, "
        "and real-time audio processing capabilities."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# =============================================================================
# Middleware Configuration
# =============================================================================

# CORS middleware for Flutter mobile clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response logging
app.add_middleware(LoggingMiddleware)

# =============================================================================
# Router Configuration
# =============================================================================

# Include API v1 router
app.include_router(
    api_router,
    prefix="/v1",
)

# Also include health at root level for load balancer compatibility
from src.api.v1.endpoints.health import router as health_router

app.include_router(health_router)


# =============================================================================
# Root Endpoint
# =============================================================================


@app.get("/", tags=["Root"])
async def root() -> dict:
    """
    Root endpoint.

    Returns:
        dict: Welcome message and API information.
    """
    return {
        "name": settings.app_name,
        "version": "1.0.0",
        "description": "AI Brain Backend for Voice Assistant",
        "docs": "/docs",
        "health": "/health",
    }


# =============================================================================
# Development Server
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
    )
