"""
schemas.py - Pydantic schemas for request and response validation.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


# --- Health ---
class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    models_loaded: Dict[str, bool]
    timestamp: str


# --- URL Schemas ---
class URLPredictRequest(BaseModel):
    url: str = Field(..., min_length=3, description="Target URL to analyze for phishing threats", examples=["http://paypal-secure-verify.com/login.php"])


class URLPredictResponse(BaseModel):
    url: str
    prediction: str = Field(..., description="'PHISHING' or 'LEGITIMATE'")
    is_phishing: bool
    confidence: float = Field(..., description="Confidence percentage (0-100)")
    probabilities: Dict[str, float] = Field(..., description="Probability breakdown")
    key_features: Dict[str, Any] = Field(..., description="High-signal lexical features extracted from the URL")


class SHAPFeatureItem(BaseModel):
    feature: str
    value: Any
    shap_value: float
    direction: str = Field(..., description="'Phishing' or 'Legitimate'")
    description: str


class URLExplainRequest(BaseModel):
    url: str = Field(..., min_length=3, description="Target URL to explain via SHAP", examples=["http://paypal-secure-verify.com/login.php"])
    top_k: int = Field(default=6, ge=1, le=27, description="Number of top influential features to return")


class URLExplainResponse(BaseModel):
    url: str
    prediction: str
    is_phishing: bool
    confidence: float
    probabilities: Dict[str, float]
    base_value: float
    top_features: List[SHAPFeatureItem]
    extracted_features: Dict[str, Any]


# --- Text Schemas ---
class TextPredictRequest(BaseModel):
    text: str = Field(..., min_length=2, description="SMS or Email message text body to classify", examples=["URGENT: Your account has been suspended! Click here to verify."])


class TextPredictResponse(BaseModel):
    text_snippet: str
    cleaned_text: str
    prediction: str = Field(..., description="'SPAM / PHISHING' or 'LEGITIMATE'")
    is_phishing: bool
    confidence: float
    probabilities: Dict[str, float]


class LIMEFactorItem(BaseModel):
    word: str
    weight: float
    direction: str = Field(..., description="'Spam/Phishing' or 'Legitimate'")


class LinearFactorItem(BaseModel):
    token: str
    tfidf: float
    coefficient: float
    impact: float
    direction: str


class TextExplainRequest(BaseModel):
    text: str = Field(..., min_length=2, description="SMS or Email message text to explain", examples=["URGENT: Click here to verify your login credentials immediately."])
    num_features: int = Field(default=6, ge=1, le=20, description="Number of top influential words to highlight")


class TextExplainResponse(BaseModel):
    text: str
    cleaned_text: str
    prediction: str
    is_phishing: bool
    confidence: float
    probabilities: Dict[str, float]
    lime_factors: List[LIMEFactorItem]
    linear_factors: List[LinearFactorItem]
