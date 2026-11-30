"""
health.py - Health check and system readiness endpoints.
"""

from fastapi import APIRouter
from app.schemas import HealthResponse
from app.services import service

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health", response_model=HealthResponse, summary="System Health & Readiness")
def health_check():
    """Returns system status, active version, and model initialization state."""
    return service.get_health()
