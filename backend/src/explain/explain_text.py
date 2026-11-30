"""
explain_text.py - LIME and Linear Attribution Explainability for the Text Spam/Phishing Model.

Provides:
  1. LIME (Local Interpretable Model-agnostic Explanations) via LimeTextExplainer.
  2. Exact Linear TF-IDF Feature Attribution from the Logistic Regression coefficients.
"""

import os
import sys
import joblib
import numpy as np
from lime.lime_text import LimeTextExplainer

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_prep.clean_data import clean_text
from features.text_features import evaluate_text_threat_intent

MODELS_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', 'models'))


class TextExplainer:
    """XAI explainer for the Text (SMS/Email) Classifier."""

    def __init__(self, model_path=None, vectorizer_path=None):
        if model_path is None:
            model_path = os.path.join(MODELS_DIR, 'text_model.pkl')
        if vectorizer_path is None:
            vectorizer_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')

        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError("Text model or TF-IDF vectorizer not found. Run main.py first.")

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())
        self.coefficients = self.model.coef_[0]
        self.intercept = float(self.model.intercept_[0])

        # Initialize LIME text explainer
        self.lime_explainer = LimeTextExplainer(
            class_names=['Legitimate', 'Spam/Phishing'],
            split_expression=r'\W+',
            random_state=42
        )

    def _predict_proba_pipeline(self, texts):
        """Pipeline prediction function required by LIME (takes raw text strings)."""
        cleaned = [clean_text(t) for t in texts]
        X = self.vectorizer.transform(cleaned)
        return self.model.predict_proba(X)

    def explain_linear(self, raw_text: str, top_k: int = 8):
        """
        Fast, exact linear feature attribution from Logistic Regression coefficients.
        For a cleaned document, contribution of token i is: weight_i * tfidf_i.
        """
        cleaned = clean_text(raw_text)
        X = self.vectorizer.transform([cleaned])
        feature_indices = X.nonzero()[1]
        tfidf_values = X.data

        attributions = []
        for idx, tfidf_val in zip(feature_indices, tfidf_values):
            feat_name = self.feature_names[idx]
            weight = self.coefficients[idx]
            impact = float(weight * tfidf_val)
            attributions.append({
                'token': feat_name,
                'tfidf': round(float(tfidf_val), 4),
                'coefficient': round(float(weight), 4),
                'impact': round(impact, 4),
                'direction': 'Spam/Phishing' if impact > 0 else 'Legitimate'
            })

        # Sort by impact
        attributions.sort(key=lambda x: abs(x['impact']), reverse=True)

        return {
            'cleaned_text': cleaned,
            'intercept': round(self.intercept, 4),
            'attributions': attributions[:top_k],
            'total_score_sum': round(float(self.intercept + sum(a['impact'] for a in attributions)), 4)
        }

    def explain(self, raw_text: str, num_features: int = 6, num_samples: int = 500):
        """
        Generate full explainability report combining model prediction,
        LIME perturbation weights, and exact linear token attributions.
        """
        cleaned = clean_text(raw_text)
        X = self.vectorizer.transform([cleaned])
        pred = int(self.model.predict(X)[0])
        proba = self.model.predict_proba(X)[0]
        p_legit = float(proba[0])
        p_phish = float(proba[1])

        # Threat Intent Calibration
        intent = evaluate_text_threat_intent(raw_text)
        if pred == 1 and not intent['has_actionable_threat'] and intent['has_innocent_context']:
            pred = 0
            p_legit = max(p_legit, 0.945)
            p_phish = round(1.0 - p_legit, 4)

        # LIME instance explanation
        exp = self.lime_explainer.explain_instance(
            raw_text,
            self._predict_proba_pipeline,
            num_features=num_features,
            num_samples=num_samples
        )
        lime_list = exp.as_list()

        lime_factors = []
        for token, weight in lime_list:
            lime_factors.append({
                'word': token,
                'weight': round(float(weight), 4),
                'direction': 'Spam/Phishing' if weight > 0 else 'Legitimate'
            })

        # Exact linear attributions for comparison
        linear_info = self.explain_linear(raw_text, top_k=num_features)

        return {
            'text': raw_text,
            'cleaned_text': cleaned,
            'prediction': 'SPAM / PHISHING' if pred == 1 else 'LEGITIMATE',
            'is_phishing': bool(pred == 1),
            'confidence': round(max(p_legit, p_phish) * 100, 2),
            'probabilities': {
                'legitimate': round(p_legit * 100, 2),
                'phishing': round(p_phish * 100, 2),
            },
            'lime_factors': lime_factors,
            'linear_factors': linear_info['attributions'],
            '_lime_exp_obj': exp  # retained for HTML export if needed
        }

    def save_html_report(self, explanation: dict, output_path: str):
        """Save interactive LIME visual explanation as an HTML document."""
        if '_lime_exp_obj' in explanation:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            explanation['_lime_exp_obj'].save_to_file(output_path)
            return output_path
        return None

    def format_explanation_text(self, explanation: dict) -> str:
        """Format an explanation dictionary into human-readable console text."""
        lines = []
        lines.append("=" * 65)
        lines.append("  AI EXPLANATION (LIME Analysis for Text Model)")
        lines.append("=" * 65)
        snippet = explanation['text'].replace('\n', ' ')
        if len(snippet) > 80:
            snippet = snippet[:77] + "..."
        lines.append(f"Input Text   : \"{snippet}\"")
        lines.append(f"Verdict      : {explanation['prediction']} (Confidence: {explanation['confidence']}%)")
        lines.append(f"P(Phishing)  : {explanation['probabilities']['phishing']}%")
        lines.append(f"P(Legitimate): {explanation['probabilities']['legitimate']}%")
        lines.append("\nKey Words Driving This Decision (LIME Perturbation Weights):")
        lines.append("-" * 65)

        for factor in explanation['lime_factors']:
            sign = "+" if factor['weight'] > 0 else ""
            direction = "Towards SPAM/PHISHING" if factor['weight'] > 0 else "Towards LEGITIMATE"
            lines.append(f" • \"{factor['word']}\" : {sign}{factor['weight']:.4f} ({direction})")

        return "\n".join(lines)


# Singleton helper
_text_explainer_instance = None

def get_text_explainer():
    global _text_explainer_instance
    if _text_explainer_instance is None:
        _text_explainer_instance = TextExplainer()
    return _text_explainer_instance


def explain_text_prediction(raw_text: str, num_features: int = 6):
    """Convenience helper to explain a single text."""
    explainer = get_text_explainer()
    return explainer.explain(raw_text, num_features=num_features)
