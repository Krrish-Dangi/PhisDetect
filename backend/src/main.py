"""
main.py - Master orchestrator for the Fraud & Phishing Detection AI/ML Pipeline.

Usage:
  backend/venv/Scripts/python.exe backend/src/main.py
"""

import os
import sys
import joblib

# Ensure backend/src is on the path so submodule imports work
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

BASE_DIR = os.path.abspath(os.path.join(SRC_DIR, '..'))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

from data_prep.clean_data import run_data_prep
from features.text_features import build_text_features
from features.url_features import build_url_features
from train.train_models import train_text_model, train_url_model


def run_pipeline():
    print("Starting the Fraud & Phishing Detection AI/ML Pipeline...\n")

    # --- Step 1: Data Preparation ---
    print("[1/6] Data Preparation...")
    sms_df, email_df, url_df = run_data_prep()

    # --- Step 2: Feature Engineering ---
    print("\n[2/6] Feature Engineering...")
    print("\n  --- Text Features (TF-IDF) ---")
    X_text, y_text, tfidf_vectorizer, text_df = build_text_features(sms_df, email_df)

    print("\n  --- URL Features (Lexical) ---")
    X_url, y_url, url_feature_names = build_url_features(url_df)

    # --- Step 3: Model Training ---
    print("\n[3/6] Model Training...")
    print("\n  --- Training Text Model ---")
    text_model, text_metrics, *_ = train_text_model(X_text, y_text)

    print("\n  --- Training URL Model ---")
    url_model, url_metrics, *_ = train_url_model(X_url, y_url)

    # --- Step 4: Saving Models ---
    print("\n[4/6] Saving Models...")

    joblib.dump(text_model, os.path.join(MODELS_DIR, 'text_model.pkl'))
    print(f"  Saved text model to models/text_model.pkl")

    joblib.dump(tfidf_vectorizer, os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'))
    print(f"  Saved TF-IDF vectorizer to models/tfidf_vectorizer.pkl")

    joblib.dump(url_model, os.path.join(MODELS_DIR, 'url_model.pkl'))
    print(f"  Saved URL model to models/url_model.pkl")

    joblib.dump(url_feature_names, os.path.join(MODELS_DIR, 'url_feature_names.pkl'))
    print(f"  Saved URL feature list to models/url_feature_names.pkl ({len(url_feature_names)} features)")

    print("\nPipeline completed successfully!")
    print(f"\nText Model F1: {text_metrics['f1']:.4f} | URL Model F1: {url_metrics['f1']:.4f}")


if __name__ == '__main__':
    run_pipeline()
