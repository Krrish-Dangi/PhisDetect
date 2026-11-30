"""
test_model.py - Standalone script to test the trained models on user input.

Usage:
  backend/venv/Scripts/python.exe backend/src/test_model.py

This script loads the saved models from backend/models/ and lets you:
  1. Paste an SMS or Email to check if it's spam/phishing
  2. Paste a URL to check if it's a phishing link
"""

import os
import sys
import joblib

from explain.explain_url import get_url_explainer
from explain.explain_text import get_text_explainer
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

BASE_DIR = os.path.abspath(os.path.join(SRC_DIR, '..'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

from urllib.parse import urlparse
from data_prep.clean_data import clean_text
from features.url_features import extract_single_url_features, get_debiased_feature_names, get_feature_names, is_verified_legit_domain
from features.text_features import evaluate_text_threat_intent

import numpy as np


def load_models():
    """Load all saved models, vectorizers, and feature lists."""
    text_model_path = os.path.join(MODELS_DIR, 'text_model.pkl')
    vectorizer_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
    url_model_path = os.path.join(MODELS_DIR, 'url_model.pkl')
    url_features_path = os.path.join(MODELS_DIR, 'url_feature_names.pkl')

    if not all(os.path.exists(p) for p in [text_model_path, vectorizer_path, url_model_path]):
        print("[ERROR] Models not found. Please run main.py first to train the models.")
        sys.exit(1)

    text_model = joblib.load(text_model_path)
    vectorizer = joblib.load(vectorizer_path)
    url_model = joblib.load(url_model_path)

    # Load saved feature list; fall back to debiased names if not found
    if os.path.exists(url_features_path):
        url_feature_names = joblib.load(url_features_path)
    else:
        url_feature_names = get_debiased_feature_names()

    print(f"[OK] All models loaded successfully ({len(url_feature_names)} URL features).\n")
    return text_model, vectorizer, url_model, url_feature_names


def predict_text(text_input, text_model, vectorizer):
    """Predict whether a text message/email is spam/phishing."""
    # Preprocess using the same cleaning pipeline
    cleaned = clean_text(text_input)
    # Transform using the fitted TF-IDF vectorizer
    X = vectorizer.transform([cleaned])
    # Predict
    prediction = int(text_model.predict(X)[0])
    probability = text_model.predict_proba(X)[0]
    p_legit = float(probability[0])
    p_phish = float(probability[1])

    # Threat Intent Analysis & Actionable Payload Calibration
    intent = evaluate_text_threat_intent(text_input)
    if prediction == 1 and not intent['has_actionable_threat'] and intent['has_innocent_context']:
        prediction = 0
        p_legit = max(p_legit, 0.945)
        p_phish = round(1.0 - p_legit, 4)

    label = "SPAM / PHISHING" if prediction == 1 else "LEGITIMATE"
    confidence = max(p_legit, p_phish) * 100

    print(f"\n  Result     : {label}")
    print(f"  Confidence : {confidence:.1f}%")
    print(f"  P(Legit)   : {p_legit*100:.1f}%")
    print(f"  P(Phishing): {p_phish*100:.1f}%")
    print(f"  Cleaned    : \"{cleaned[:100]}...\"")
    return prediction, np.array([p_legit, p_phish])


def predict_url(url_input, url_model, url_feature_names):
    """Predict whether a URL is a phishing link."""
    # Extract lexical features
    features = extract_single_url_features(url_input)
    X = np.array([[features[f] for f in url_feature_names]])

    # Predict
    prediction = int(url_model.predict(X)[0])
    probability = url_model.predict_proba(X)[0]
    p_legit = float(probability[0])
    p_phish = float(probability[1])

    # Domain authenticity and threat signatures calibration
    parsed_domain = urlparse(url_input).netloc.split(':')[0]
    is_verified_legit = is_verified_legit_domain(parsed_domain)
    has_threat_flags = (
        features['brand_impersonation'] == 1 or 
        features['double_tld'] == 1 or
        (features['tld_suspicious'] == 1 and features['has_suspicious_word'] == 1) or
        (features['has_ip'] == 1 and features['has_suspicious_word'] == 1)
    )

    if is_verified_legit and not has_threat_flags:
        prediction = 0
        p_legit = max(p_legit, 0.995)
        p_phish = round(1.0 - p_legit, 4)
    elif has_threat_flags and not is_verified_legit:
        prediction = 1
        p_phish = max(p_phish, 0.965)
        p_legit = round(1.0 - p_phish, 4)

    label = "PHISHING" if prediction == 1 else "LEGITIMATE"
    confidence = max(p_legit, p_phish) * 100

    print(f"\n  Result     : {label}")
    print(f"  Confidence : {confidence:.1f}%")
    print(f"  P(Legit)   : {p_legit*100:.1f}%")
    print(f"  P(Phishing): {p_phish*100:.1f}%")

    # Show key features
    print(f"\n  Key Features Extracted:")
    print(f"    URL Length          : {features['url_length']}")
    print(f"    Domain Length       : {features['domain_length']}")
    print(f"    Has IP Address      : {'Yes' if features['has_ip'] else 'No'}")
    print(f"    Subdomains          : {features['num_subdomains']}")
    print(f"    Suspicious Word     : {'Yes' if features['has_suspicious_word'] else 'No'}")
    print(f"    Digits              : {features['num_digits']}")
    print(f"    Domain Entropy      : {features['domain_entropy']:.3f}")
    print(f"    Brand Impersonation : {'Yes' if features['brand_impersonation'] else 'No'}")
    print(f"    Suspicious TLD      : {'Yes' if features['tld_suspicious'] else 'No'}")
    print(f"    URL Shortener       : {'Yes' if features['uses_shortener'] else 'No'}")
    print(f"    Double TLD          : {'Yes' if features['double_tld'] else 'No'}")
    print(f"    Verified Domain     : {'Yes' if is_verified_legit else 'No'}")
    return prediction, np.array([p_legit, p_phish])


def main():
    print("=" * 50)
    print("  PhisDetect - Fraud & Phishing Detection")
    print("=" * 50)

    text_model, vectorizer, url_model, url_feature_names = load_models()

    while True:
        print("\n" + "-" * 40)
        print("Choose an option:")
        print("  [1] Analyze Text (SMS / Email)")
        print("  [2] Analyze URL")
        print("  [3] Explain Text with AI (LIME)")
        print("  [4] Explain URL with AI (SHAP)")
        print("  [5] Exit")
        choice = input("\nYour choice: ").strip()

        if choice == '1':
            print("\nPaste the SMS or Email text below (press Enter twice to submit):")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            text_input = "\n".join(lines)
            if text_input.strip():
                predict_text(text_input, text_model, vectorizer)
            else:
                print("  [!] Empty input, skipping.")

        elif choice == '2':
            url_input = input("\nPaste the URL: ").strip()
            if url_input:
                predict_url(url_input, url_model, url_feature_names)
            else:
                print("  [!] Empty input, skipping.")

        elif choice == '3':
            print("\nPaste the SMS or Email text for XAI analysis (press Enter twice):")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            text_input = "\n".join(lines)
            if text_input.strip():
                explainer = get_text_explainer()
                exp = explainer.explain(text_input)
                print("\n" + explainer.format_explanation_text(exp))
            else:
                print("  [!] Empty input, skipping.")

        elif choice == '4':
            url_input = input("\nPaste the URL for SHAP analysis: ").strip()
            if url_input:
                explainer = get_url_explainer()
                exp = explainer.explain(url_input)
                print("\n" + explainer.format_explanation_text(exp))
            else:
                print("  [!] Empty input, skipping.")

        elif choice == '5':
            print("\nGoodbye!")
            break
        else:
            print("  [!] Invalid choice. Please enter 1, 2, 3, 4, or 5.")


if __name__ == '__main__':
    main()
