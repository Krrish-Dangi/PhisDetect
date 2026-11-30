"""
explain.py - Explainable AI (XAI) endpoints for URLs (SHAP) and Text (LIME).
"""

from fastapi import APIRouter, HTTPException
from app.schemas import (
    URLExplainRequest, URLExplainResponse,
    TextExplainRequest, TextExplainResponse
)
from app.services import service

router = APIRouter(prefix="/api/explain", tags=["Explainability (XAI)"])


@router.post("/url", response_model=URLExplainResponse, summary="Explain URL with SHAP")
def explain_url_endpoint(payload: URLExplainRequest):
    """
    Generate exact SHAP (SHapley Additive exPlanations) for a URL.
    Returns the top influential features pushing towards Phishing vs Legitimate.
    """
    try:
        result = service.explain_url(payload.url.strip(), top_k=payload.top_k)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SHAP explanation error: {str(e)}")


@router.post("/text", response_model=TextExplainResponse, summary="Explain Text with LIME")
def explain_text_endpoint(payload: TextExplainRequest):
    """
    Generate LIME word attributions and exact linear feature impacts for an SMS or Email.
    Returns word-level weights highlighting social engineering lures and safe keywords.
    """
    try:
        result = service.explain_text(payload.text.strip(), num_features=payload.num_features)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LIME explanation error: {str(e)}")
