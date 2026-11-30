"""
services.py - Core ML and XAI inference services for FastAPI.
Loads models once and caches them for fast concurrent predictions.
"""

import os
import sys
import datetime
import joblib
import numpy as np

# Ensure backend/src is on the path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..', 'src'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from urllib.parse import urlparse
from app.config import MODELS_DIR
from data_prep.clean_data import clean_text
from features.url_features import extract_single_url_features, get_debiased_feature_names, is_verified_legit_domain
from features.text_features import evaluate_text_threat_intent
from explain.explain_url import get_url_explainer
from explain.explain_text import get_text_explainer


class ModelService:
    """Singleton service to load models and handle predictions."""

    def __init__(self):
        self.text_model = None
        self.vectorizer = None
        self.url_model = None
        self.url_features = None
        self.is_loaded = False

    def load_all(self):
        """Load serialized models from disk into memory."""
        text_model_path = os.path.join(MODELS_DIR, 'text_model.pkl')
        vectorizer_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
        url_model_path = os.path.join(MODELS_DIR, 'url_model.pkl')
        url_features_path = os.path.join(MODELS_DIR, 'url_feature_names.pkl')

        if not all(os.path.exists(p) for p in [text_model_path, vectorizer_path, url_model_path]):
            raise FileNotFoundError(f"One or more model files missing in {MODELS_DIR}.")

        self.text_model = joblib.load(text_model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.url_model = joblib.load(url_model_path)

        if os.path.exists(url_features_path):
            self.url_features = joblib.load(url_features_path)
        else:
            self.url_features = get_debiased_feature_names()

        self.is_loaded = True
        print(f"[ModelService] Models loaded successfully ({len(self.url_features)} URL features).")

    def predict_url(self, url: str) -> dict:
        """Run fast inference on a URL string."""
        if not self.is_loaded:
            self.load_all()

        features = extract_single_url_features(url)
        X = np.array([[features[f] for f in self.url_features]], dtype=np.float64)

        pred = int(self.url_model.predict(X)[0])
        proba = self.url_model.predict_proba(X)[0]
        p_legit = float(proba[0])
        p_phish = float(proba[1])

        # Domain authenticity and threat signatures calibration
        parsed_domain = urlparse(url).netloc.split(':')[0]
        is_verified_legit = is_verified_legit_domain(parsed_domain)
        has_threat_flags = (
            features['brand_impersonation'] == 1 or 
            features['double_tld'] == 1 or
            (features['tld_suspicious'] == 1 and features['has_suspicious_word'] == 1) or
            (features['has_ip'] == 1 and features['has_suspicious_word'] == 1)
        )

        if is_verified_legit and not has_threat_flags:
            pred = 0
            p_legit = max(p_legit, 0.995)
            p_phish = round(1.0 - p_legit, 4)
        elif has_threat_flags and not is_verified_legit:
            pred = 1
            p_phish = max(p_phish, 0.965)
            p_legit = round(1.0 - p_phish, 4)

        # Key diagnostic features
        key_features = {
            'url_length': features['url_length'],
            'domain_length': features['domain_length'],
            'domain_entropy': features['domain_entropy'],
            'brand_impersonation': bool(features['brand_impersonation'] == 1),
            'has_suspicious_word': bool(features['has_suspicious_word'] == 1),
            'tld_suspicious': bool(features['tld_suspicious'] == 1),
            'has_ip': bool(features['has_ip'] == 1),
            'uses_shortener': bool(features['uses_shortener'] == 1),
            'num_subdomains': features['num_subdomains'],
            'num_digits': features['num_digits'],
            'is_verified_domain': is_verified_legit,
        }

        return {
            'url': url,
            'prediction': 'PHISHING' if pred == 1 else 'LEGITIMATE',
            'is_phishing': bool(pred == 1),
            'confidence': round(max(p_legit, p_phish) * 100, 2),
            'probabilities': {
                'legitimate': round(p_legit * 100, 2),
                'phishing': round(p_phish * 100, 2)
            },
            'key_features': key_features
        }

    def explain_url(self, url: str, top_k: int = 6) -> dict:
        """Generate SHAP explanation for a URL."""
        explainer = get_url_explainer()
        return explainer.explain(url, top_k=top_k)

    def predict_text(self, text: str) -> dict:
        """Run fast inference on an SMS or Email text body."""
        if not self.is_loaded:
            self.load_all()

        cleaned = clean_text(text)
        X = self.vectorizer.transform([cleaned])

        pred = int(self.text_model.predict(X)[0])
        proba = self.text_model.predict_proba(X)[0]
        p_legit = float(proba[0])
        p_phish = float(proba[1])

        # Threat Intent Analysis & Actionable Payload Calibration
        intent = evaluate_text_threat_intent(text)
        if pred == 1 and not intent['has_actionable_threat'] and intent['has_innocent_context']:
            # If flagged purely due to urgency keywords without actionable payload (no URL, phone, money, password)
            pred = 0
            p_legit = max(p_legit, 0.945)
            p_phish = round(1.0 - p_legit, 4)

        snippet = text.replace('\n', ' ')
        if len(snippet) > 100:
            snippet = snippet[:97] + "..."

        return {
            'text_snippet': snippet,
            'cleaned_text': cleaned,
            'prediction': 'SPAM / PHISHING' if pred == 1 else 'LEGITIMATE',
            'is_phishing': bool(pred == 1),
            'confidence': round(max(p_legit, p_phish) * 100, 2),
            'probabilities': {
                'legitimate': round(p_legit * 100, 2),
                'phishing': round(p_phish * 100, 2)
            },
            'threat_intent': intent
        }

    def explain_text(self, text: str, num_features: int = 6) -> dict:
        """Generate LIME and linear attribution explanation for text."""
        explainer = get_text_explainer()
        res = explainer.explain(text, num_features=num_features)
        # Remove unpickled internal lime object before returning JSON
        res.pop('_lime_exp_obj', None)
        return res

    def get_health(self) -> dict:
        """Health check payload."""
        if not self.is_loaded:
            try:
                self.load_all()
            except Exception:
                pass

        return {
            'status': 'healthy' if self.is_loaded else 'starting',
            'version': '1.0.0',
            'models_loaded': {
                'url_model': self.url_model is not None,
                'text_model': self.text_model is not None,
                'vectorizer': self.vectorizer is not None,
            },
            'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
        }


# Global singleton instance
service = ModelService()
