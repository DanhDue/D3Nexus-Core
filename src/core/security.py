"""
Security utilities for authentication and authorization.

This module provides security-related functionality including
API key validation, JWT handling, and request authentication.
"""

from typing import Optional

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from src.core.config import settings

# API Key header configuration
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    api_key: Optional[str] = Security(api_key_header),
) -> str:
    """
    Verify the API key from request headers.

    Args:
        api_key: API key from X-API-Key header.

    Returns:
        str: Validated API key.

    Raises:
        HTTPException: If API key is missing or invalid.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key is missing",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # In production, validate against stored API keys
    # For now, we'll use a simple check
    if settings.is_production and not _validate_api_key(api_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )

    return api_key


def _validate_api_key(api_key: str) -> bool:
    """
    Validate an API key against stored keys.

    Args:
        api_key: The API key to validate.

    Returns:
        bool: True if valid, False otherwise.
    """
    # TODO: Implement proper API key validation against database
    # For development, accept any non-empty key
    return bool(api_key and len(api_key) >= 32)


def generate_api_key() -> str:
    """
    Generate a new API key.

    Returns:
        str: A new randomly generated API key.
    """
    import secrets

    return secrets.token_urlsafe(32)
