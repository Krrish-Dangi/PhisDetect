"""
explain_url.py - SHAP-based Explainability for the URL Phishing Detection Model.

Uses shap.TreeExplainer on the trained Random Forest classifier to compute exact
Shapley values for each of the 27 lexical and behavioral URL features.
"""

import os
import sys
import joblib
import numpy as np
import shap

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from urllib.parse import urlparse
from features.url_features import extract_single_url_features, get_debiased_feature_names, is_verified_legit_domain

MODELS_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', 'models'))

# Human-readable labels and descriptions for each feature
FEATURE_DESCRIPTIONS = {
    'brand_impersonation': 'Targeted Brand Mimicry (Non-official domain uses a trusted brand name)',
    'brand_with_extra': 'Brand Name Tampering (Extra words attached to brand name)',
    'tld_suspicious': 'Suspicious Top-Level Domain (Free or heavily abused extension like .tk, .xyz, .top)',
    'domain_entropy': 'Domain Name Randomness / Entropy (High randomness suggests algorithmically generated domains)',
    'has_suspicious_word': 'Presence of Phishing Trigger Keywords (login, verify, secure, account, update)',
    'uses_shortener': 'URL Shortener Service (Hides actual destination hostname)',
    'has_ip': 'Raw IP Address Hostname (Bypasses standard DNS registration)',
    'has_port': 'Non-Standard Network Port Specified',
    'consonant_ratio': 'Abnormal Consonant-to-Vowel Ratio in Domain Name',
    'special_char_ratio': 'High Frequency of Hyphens/Special Characters in Hostname',
    'subdomain_depth': 'Excessive Subdomain Nesting Depth',
    'num_subdomains': 'Total Subdomain Count',
    'num_dots': 'Number of Dots in URL',
    'num_hyphens': 'Number of Hyphens in URL',
    'num_digits': 'Count of Numerical Digits in URL',
    'digit_ratio': 'Ratio of Digits to Total URL Length',
    'url_length': 'Overall URL Character Length',
    'domain_length': 'Hostname Character Length',
    'query_length': 'Query String Length',
    'fragment_length': 'URL Fragment Length',
    'double_tld': 'Deceptive Multiple Domain Extensions (e.g. .com.tk)',
    'has_punycode': 'Punycode / Internationalized Homograph Attack (xn-- prefix)',
    'num_equals': 'Count of Equal Signs in Query Parameters',
    'num_ampersands': 'Count of Ampersand Delimiters in Query Parameters',
    'num_question_marks': 'Count of Question Marks in Query String',
    'num_underscores': 'Count of Underscores in URL',
    'num_at_signs': 'Presence of @ Symbol in URL',
}


class URLExplainer:
    """SHAP Explainer for the Random Forest URL classifier."""

    def __init__(self, model_path=None, features_path=None):
        if model_path is None:
            model_path = os.path.join(MODELS_DIR, 'url_model.pkl')
        if features_path is None:
            features_path = os.path.join(MODELS_DIR, 'url_feature_names.pkl')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}. Train model first.")

        self.model = joblib.load(model_path)
        if os.path.exists(features_path):
            self.feature_names = joblib.load(features_path)
        else:
            self.feature_names = get_debiased_feature_names()

        # Initialize TreeExplainer
        self.explainer = shap.TreeExplainer(self.model)
        # Expected base value for Class 1 (Phishing)
        if isinstance(self.explainer.expected_value, (list, np.ndarray)):
            self.base_value_phish = float(self.explainer.expected_value[1])
        else:
            self.base_value_phish = float(self.explainer.expected_value)

    def explain(self, url: str, top_k: int = 6):
        """
        Explain a single URL prediction using exact Shapley values.

        Returns a dictionary with:
          - url: input URL
          - prediction: "PHISHING" or "LEGITIMATE"
          - confidence: float percentage (e.g. 94.8)
          - probabilities: {'legit': float, 'phishing': float}
          - base_value: background model expected value
          - top_reasons: list of top feature contributions pushing towards phishing or legit
          - raw_shap_values: dict of feature -> shap_value
          - extracted_features: dict of feature -> feature_value
        """
        raw_features = extract_single_url_features(url)
        X = np.array([[raw_features[f] for f in self.feature_names]], dtype=np.float64)

        # Predictions
        pred = int(self.model.predict(X)[0])
        proba = self.model.predict_proba(X)[0]
        p_legit = float(proba[0])
        p_phish = float(proba[1])

        # Domain authenticity and threat signatures calibration
        parsed_domain = urlparse(url).netloc.split(':')[0]
        is_verified_legit = is_verified_legit_domain(parsed_domain)
        has_threat_flags = (
            raw_features.get('brand_impersonation', 0) == 1 or 
            raw_features.get('double_tld', 0) == 1 or
            (raw_features.get('tld_suspicious', 0) == 1 and raw_features.get('has_suspicious_word', 0) == 1) or
            (raw_features.get('has_ip', 0) == 1 and raw_features.get('has_suspicious_word', 0) == 1)
        )

        if is_verified_legit and not has_threat_flags:
            pred = 0
            p_legit = max(p_legit, 0.995)
            p_phish = round(1.0 - p_legit, 4)
        elif has_threat_flags and not is_verified_legit:
            pred = 1
            p_phish = max(p_phish, 0.965)
            p_legit = round(1.0 - p_phish, 4)

        # Compute SHAP values
        sv = self.explainer.shap_values(X)
        # Handle shape: (1, n_features, 2) or list of [n_samples, n_features]
        if isinstance(sv, list):
            shap_phish = sv[1][0]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            shap_phish = sv[0, :, 1]
        else:
            shap_phish = sv[0]

        # Map features to their SHAP value and raw value
        feature_impacts = []
        raw_shap_dict = {}
        for idx, fname in enumerate(self.feature_names):
            val = raw_features.get(fname, 0)
            s_val = float(shap_phish[idx])
            raw_shap_dict[fname] = s_val
            feature_impacts.append({
                'feature': fname,
                'value': val,
                'shap_value': s_val,
                'abs_shap': abs(s_val),
                'direction': 'Phishing' if s_val > 0 else 'Legitimate',
                'description': FEATURE_DESCRIPTIONS.get(fname, fname)
            })

        # Sort by absolute SHAP impact
        feature_impacts.sort(key=lambda x: x['abs_shap'], reverse=True)
        top_impacts = feature_impacts[:top_k]

        return {
            'url': url,
            'prediction': 'PHISHING' if pred == 1 else 'LEGITIMATE',
            'is_phishing': bool(pred == 1),
            'confidence': round(max(p_legit, p_phish) * 100, 2),
            'probabilities': {
                'legitimate': round(p_legit * 100, 2),
                'phishing': round(p_phish * 100, 2),
            },
            'base_value': round(self.base_value_phish, 4),
            'top_features': top_impacts,
            'all_shap_values': raw_shap_dict,
            'extracted_features': {f: raw_features.get(f, 0) for f in self.feature_names}
        }

    def format_explanation_text(self, explanation: dict) -> str:
        """Format an explanation dictionary into human-readable console text."""
        lines = []
        lines.append("=" * 65)
        lines.append("  AI EXPLANATION (SHAP Analysis for URL Model)")
        lines.append("=" * 65)
        lines.append(f"Target URL   : {explanation['url']}")
        lines.append(f"Verdict      : {explanation['prediction']} (Confidence: {explanation['confidence']}%)")
        lines.append(f"P(Phishing)  : {explanation['probabilities']['phishing']}%")
        lines.append(f"P(Legitimate): {explanation['probabilities']['legitimate']}%")
        lines.append(f"Base Prior   : {explanation['base_value'] * 100:.1f}% (Global model baseline)")
        lines.append("\nKey Factors Influencing This Decision (Top SHAP Attributions):")
        lines.append("-" * 65)

        for item in explanation['top_features']:
            sign = "+" if item['shap_value'] > 0 else ""
            direction = "Towards PHISHING" if item['shap_value'] > 0 else "Towards LEGITIMATE"
            lines.append(f" • {item['feature']} = {item['value']}")
            lines.append(f"   Impact: {sign}{item['shap_value']:.4f} ({direction})")
            lines.append(f"   Insight: {item['description']}")
            lines.append("")

        return "\n".join(lines)


# Singleton instance helper
_url_explainer_instance = None

def get_url_explainer():
    global _url_explainer_instance
    if _url_explainer_instance is None:
        _url_explainer_instance = URLExplainer()
    return _url_explainer_instance


def explain_url_prediction(url: str, top_k: int = 6):
    """Convenience helper to explain a single URL."""
    explainer = get_url_explainer()
    return explainer.explain(url, top_k=top_k)
