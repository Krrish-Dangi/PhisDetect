"""
explain - Explainable AI (XAI) package for PhisDetect.
Provides:
  - URLExplainer, explain_url_prediction (SHAP TreeExplainer)
  - TextExplainer, explain_text_prediction (LIME + Linear Attributions)
"""

from .explain_url import (
    URLExplainer,
    get_url_explainer,
    explain_url_prediction,
    FEATURE_DESCRIPTIONS
)

from .explain_text import (
    TextExplainer,
    get_text_explainer,
    explain_text_prediction
)

__all__ = [
    'URLExplainer',
    'get_url_explainer',
    'explain_url_prediction',
    'FEATURE_DESCRIPTIONS',
    'TextExplainer',
    'get_text_explainer',
    'explain_text_prediction',
]
