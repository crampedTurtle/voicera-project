"""Dependency injection for FastAPI."""

from fastapi import Depends, HTTPException, status, Request
from typing import Dict, Any
import json
import uuid
from pathlib import Path
from datetime import datetime

from .config import META_DIR, UPLOAD_CONFIG
from .schemas import UploadMetadata


async def get_client_ip(request: Request) -> str:
    """Extract client IP address from request."""
    # Check for forwarded headers first (for reverse proxies)
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    
    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        return real_ip
    
    # Fallback to direct connection
    return request.client.host if request.client else "unknown"


async def save_upload_metadata(
    modality: str,
    filename: str,
    client_ip: str,
    consent: bool = True
) -> str:
    """Save metadata for uploaded file and return file ID."""
    if not consent:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Consent is required for file uploads"
        )
    
    file_id = str(uuid.uuid4())
    metadata = UploadMetadata(
        timestamp=datetime.utcnow().isoformat(),
        modality=modality,
        filename=filename,
        client_ip=client_ip
    )
    
    metadata_path = META_DIR / f"{file_id}.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata.dict(), f, indent=2)
    
    return file_id


def validate_file_size(file_size: int) -> None:
    """Validate uploaded file size."""
    if file_size > UPLOAD_CONFIG["max_file_size"]:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds maximum allowed size of {UPLOAD_CONFIG['max_file_size']} bytes"
        )


def validate_file_extension(filename: str, allowed_extensions: list) -> None:
    """Validate file extension."""
    file_path = Path(filename)
    if file_path.suffix.lower() not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File extension not allowed. Allowed: {allowed_extensions}"
        )


# Model dependencies (singletons)
_model_cache: Dict[str, Any] = {}


def get_model(model_name: str, model_loader_func):
    """Get or load a model (singleton pattern)."""
    if model_name not in _model_cache:
        _model_cache[model_name] = model_loader_func()
    return _model_cache[model_name]
