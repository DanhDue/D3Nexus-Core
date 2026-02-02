"""
SQLAlchemy database models and session management.

This module defines the database schema and provides utilities
for database session management.
"""

from datetime import datetime
from typing import AsyncGenerator

from sqlalchemy import Column, DateTime, Enum, Float, Integer, String, Text, create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from src.core.config import settings
from src.models.schemas import ModelFormat, TrainingStatus


class Base(DeclarativeBase):
    """Base class for SQLAlchemy models."""

    pass


# =============================================================================
# Database Models
# =============================================================================


class TrainingJob(Base):
    """Model for storing training job information."""

    __tablename__ = "training_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(36), unique=True, nullable=False, index=True)
    keyword = Column(String(50), nullable=False, index=True)
    status = Column(
        Enum(TrainingStatus),
        default=TrainingStatus.PENDING,
        nullable=False,
    )
    export_formats = Column(Text, nullable=True)  # JSON-serialized list
    epochs = Column(Integer, default=50)
    learning_rate = Column(Float, default=0.001)
    progress_percent = Column(Float, default=0.0)
    current_epoch = Column(Integer, default=0)
    metrics = Column(Text, nullable=True)  # JSON-serialized dict
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)

    def __repr__(self) -> str:
        """String representation."""
        return f"<TrainingJob(job_id={self.job_id}, keyword={self.keyword}, status={self.status})>"


class AudioSample(Base):
    """Model for storing audio samples used in training."""

    __tablename__ = "audio_samples"

    id = Column(Integer, primary_key=True, autoincrement=True)
    keyword = Column(String(50), nullable=False, index=True)
    file_path = Column(String(255), nullable=False)
    duration_seconds = Column(Float, nullable=False)
    sample_rate = Column(Integer, default=16000)
    is_positive = Column(Integer, default=1)  # 1 = positive sample, 0 = negative
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:
        """String representation."""
        return f"<AudioSample(keyword={self.keyword}, path={self.file_path})>"


class ExportedModel(Base):
    """Model for storing exported model information."""

    __tablename__ = "exported_models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(36), nullable=False, index=True)
    keyword = Column(String(50), nullable=False, index=True)
    format = Column(Enum(ModelFormat), nullable=False)
    file_path = Column(String(255), nullable=False)
    file_size_bytes = Column(Integer, nullable=True)
    accuracy = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:
        """String representation."""
        return f"<ExportedModel(keyword={self.keyword}, format={self.format})>"


# =============================================================================
# Database Engine & Session
# =============================================================================


def get_database_url() -> str:
    """
    Get the appropriate database URL based on configuration.

    Converts sqlite:// to sqlite+aiosqlite:// for async support.

    Returns:
        str: Database URL with async driver.
    """
    url = settings.database_url
    if url.startswith("sqlite://"):
        return url.replace("sqlite://", "sqlite+aiosqlite://")
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://")
    return url


# Create async engine
async_engine = create_async_engine(
    get_database_url(),
    echo=settings.debug,
    future=True,
)

# Create sync engine for migrations
sync_engine = create_engine(
    settings.database_url,
    echo=settings.debug,
)

# Session factory
async_session_factory = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Dependency for getting database sessions.

    Yields:
        AsyncSession: Database session.
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Initialize database tables."""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
