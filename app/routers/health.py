"""Health check endpoint."""

from fastapi import APIRouter
from ..schemas import HealthResponse
from ..config import API_CONFIG

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        ok=True,
        version=API_CONFIG["version"]
    )
