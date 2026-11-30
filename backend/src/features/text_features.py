"""
text_features.py - TF-IDF feature extraction for text data (SMS & Email).

This module:
  - Combines the cleaned SMS and Email DataFrames into a single text corpus
  - Fits a TF-IDF Vectorizer with uni-grams and bi-grams
  - Returns the feature matrix (X), labels (y), and the fitted vectorizer
"""

import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# --- Paths ---
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

# Regex patterns for actionable threat intent analysis
FINANCIAL_PATTERN = re.compile(
    r'(\$|\b(?:dollar|dollars|usd|eur|cash|funds?|wire|transfer|bitcoin|crypto|wallet|prize|lottery|winner|won|claim|fee|reward|bonus|inheritance|deposit|refund|invoice|payment|payout|loan|credit\s*card|debit\s*card|atm|bank|banking|bank\s*account|account\s*balance|balances?|financial)\b)',
    re.IGNORECASE
)
CREDENTIAL_PATTERN = re.compile(
    r'\b(?:password|passcode|pin|otp|security\s*code|verify|verification|suspended|suspend|locked?|unlock|unauthorized|login|signin|log\s*in|sign\s*in|security\s*alert|alerts?|ssn|social\s*security|confirm|confirmation|identity|update\s*billing|billing\s*info|unusual\s*activity|click\s*here|click\s*link|action\s*required|reactivate)\b',
    re.IGNORECASE
)
URL_PATTERN = re.compile(
    r'(https?://\S+|www\.\S+|\b[a-zA-Z0-9-]+\.(com|org|net|xyz|tk|info|online|site|ru|cn|buzz|top)\b|bit\.ly/\S+|tinyurl\.com/\S+)',
    re.IGNORECASE
)
PHONE_PATTERN = re.compile(
    r'(\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b|\b(?:call|dial|text|ring)\s+(?:us\s+at\s+)?(?:\d{3}[-.\s]?\d{3}[-.\s]?\d{4}|\d{5,7})\b)',
    re.IGNORECASE
)
INNOCENT_CONTEXT_PATTERN = re.compile(
    r'\b(?:homework|assignment|study|studying|exam|quiz|math|physics|chemistry|biology|history|essay|class|teacher|professor|school|college|university|lecture|grades?|mom|dad|brother|sister|grandma|grandpa|dinner|lunch|breakfast|groceries|dog|cat|ride|traffic|car\s*breakdown|keys|roommate|neighbor|workout|gym|doctor|appointment|meeting|notes)\b',
    re.IGNORECASE
)


def evaluate_text_threat_intent(text: str) -> dict:
    """
    Examines text for actionable attack vectors:
    - URL/link lures
    - Phone callback lures
    - Financial demands/prizes/wires
    - Credential theft/account takeover lures
    - Innocent personal/academic context
    """
    if not isinstance(text, str):
        return {
            'has_url': False, 'has_phone': False, 'has_financial': False,
            'has_credential': False, 'has_innocent_context': False,
            'threat_payload_count': 0, 'has_actionable_threat': False
        }

    has_url = bool(URL_PATTERN.search(text))
    has_phone = bool(PHONE_PATTERN.search(text))
    has_financial = bool(FINANCIAL_PATTERN.search(text))
    has_credential = bool(CREDENTIAL_PATTERN.search(text))
    has_innocent = bool(INNOCENT_CONTEXT_PATTERN.search(text))

    threat_payload_count = sum([has_url, has_phone, has_financial, has_credential])

    return {
        'has_url': has_url,
        'has_phone': has_phone,
        'has_financial': has_financial,
        'has_credential': has_credential,
        'has_innocent_context': has_innocent,
        'threat_payload_count': threat_payload_count,
        'has_actionable_threat': threat_payload_count > 0
    }


def build_text_features(sms_df, email_df, max_features=10000):
    """
    Build TF-IDF features from the cleaned SMS and Email DataFrames.

    Args:
        sms_df: Cleaned SMS DataFrame with columns ['message', 'label', 'source']
        email_df: Cleaned Email DataFrame with columns ['message', 'label', 'source']
        max_features: Maximum number of TF-IDF features to keep

    Returns:
        X_tfidf: Sparse TF-IDF feature matrix
        y: Label array (0=Legit, 1=Spam/Phishing)
        vectorizer: Fitted TfidfVectorizer (needed for inference)
        combined_df: The combined DataFrame (for reference)
    """
    # --- Combine SMS + Email into one corpus ---
    sms_subset = sms_df[['message', 'label', 'source']].copy()
    email_subset = email_df[['message', 'label', 'source']].copy()
    combined_df = pd.concat([sms_subset, email_subset], ignore_index=True)

    # Drop any rows with empty messages
    combined_df = combined_df[combined_df['message'].str.strip().astype(bool)].reset_index(drop=True)

    print(f"    Combined text corpus: {len(combined_df)} rows")
    print(f"    Label distribution: {dict(combined_df['label'].value_counts())}")

    # --- Fit TF-IDF Vectorizer ---
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),       # Uni-grams + Bi-grams
        min_df=2,                 # Ignore terms appearing in fewer than 2 documents
        max_df=0.95,              # Ignore terms appearing in more than 95% of documents
        sublinear_tf=True,        # Apply log normalization to term frequency
        strip_accents='unicode'
    )

    X_tfidf = vectorizer.fit_transform(combined_df['message'])
    y = combined_df['label'].values

    print(f"    TF-IDF matrix shape: {X_tfidf.shape}")
    print(f"    Vocabulary size: {len(vectorizer.vocabulary_)}")

    # --- Show top features per class ---
    feature_names = vectorizer.get_feature_names_out()

    # Top features for Spam/Phishing (label=1)
    phish_mask = (y == 1)
    legit_mask = (y == 0)

    phish_mean = np.asarray(X_tfidf[phish_mask].mean(axis=0)).flatten()
    legit_mean = np.asarray(X_tfidf[legit_mask].mean(axis=0)).flatten()

    top_phish_idx = phish_mean.argsort()[-10:][::-1]
    top_legit_idx = legit_mean.argsort()[-10:][::-1]

    print("\n    Top 10 TF-IDF features for SPAM/PHISHING:")
    for i in top_phish_idx:
        print(f"      - '{feature_names[i]}' (avg TF-IDF: {phish_mean[i]:.4f})")

    print("\n    Top 10 TF-IDF features for LEGITIMATE:")
    for i in top_legit_idx:
        print(f"      - '{feature_names[i]}' (avg TF-IDF: {legit_mean[i]:.4f})")

    return X_tfidf, y, vectorizer, combined_df
