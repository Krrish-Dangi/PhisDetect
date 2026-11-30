"""
predict.py - Real-time prediction endpoints for URLs and Text messages.
"""

from fastapi import APIRouter, HTTPException
from app.schemas import (
    URLPredictRequest, URLPredictResponse,
    TextPredictRequest, TextPredictResponse
)
from app.services import service

router = APIRouter(prefix="/api/predict", tags=["Predictions"])


@router.post("/url", response_model=URLPredictResponse, summary="Predict Phishing URL")
def predict_url_endpoint(payload: URLPredictRequest):
    """
    Classify whether a provided URL is Phishing or Legitimate.
    Returns the verdict, confidence score, probabilities, and extracted key features.
    """
    try:
        result = service.predict_url(payload.url.strip())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@router.post("/text", response_model=TextPredictResponse, summary="Predict Spam/Phishing Text")
def predict_text_endpoint(payload: TextPredictRequest):
    """
    Classify whether an SMS message or Email text body is Spam/Phishing or Legitimate.
    Returns the verdict, confidence score, and preprocessed text tokens.
    """
    try:
        result = service.predict_text(payload.text.strip())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
