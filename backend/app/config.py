"""
config.py - Application configuration and settings.
"""

import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
SRC_DIR = os.path.join(BASE_DIR, 'src')

# API Metadata
API_TITLE = "PhisDetect API"
API_DESCRIPTION = (
    "AI-Based Fraud & Phishing Detection System REST API.\n\n"
    "Provides real-time machine learning predictions and Explainable AI (SHAP & LIME) "
    "attributions for suspicious URLs, SMS, and Email text."
)
API_VERSION = "1.0.0"

# CORS Origins (allow common local dev ports)
CORS_ORIGINS = [
    "http://localhost:5173",  # Vite React default
    "http://localhost:3000",  # CRA / Next.js default
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "*",                      # Permissive for development
]
