"""
clean_data.py - Data loading and text preprocessing for the Fraud & Phishing Detection pipeline.

This module handles:
  - Loading raw datasets (SMS, Email, URL)
  - Standardizing column names and labels
  - Text cleaning (lowercasing, noise removal, stopword removal, lemmatization)
  - Saving processed DataFrames to backend/data/processed/
"""

import os
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- Paths ---
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
os.makedirs(PROCESSED_DIR, exist_ok=True)

# --- Download NLTK resources (one-time) ---
def _ensure_nltk():
    # Include workspace venv nltk_data if present
    workspace_nltk = os.path.join(BASE_DIR, 'venv', 'nltk_data')
    if os.path.exists(workspace_nltk) and workspace_nltk not in nltk.data.path:
        nltk.data.path.insert(0, workspace_nltk)

    for resource in ['stopwords', 'wordnet', 'omw-1.4']:
        try:
            nltk.data.find(f'corpora/{resource}')
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                pass

_ensure_nltk()

STOP_WORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()


# ============================================================
# Text Cleaning Utilities
# ============================================================

def clean_text(text):
    """
    Clean a single text string:
      1. Lowercase
      2. Remove URLs
      3. Remove HTML tags
      4. Remove email addresses
      5. Remove non-alphabetic characters (keep spaces)
      6. Remove stopwords
      7. Lemmatize
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' URL ', text)       # Replace URLs with token
    text = re.sub(r'<.*?>', ' ', text)                        # Remove HTML tags
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)                # Replace emails with token
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)                  # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()                   # Collapse whitespace

    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOP_WORDS and len(w) > 1]
    return ' '.join(tokens)


# ============================================================
# Dataset Loaders
# ============================================================

def load_and_clean_sms(save=True):
    """Load the UCI SMS Spam Collection and return a cleaned DataFrame."""
    path = os.path.join(RAW_DIR, 'sms_spam', 'SMSSpamCollection')
    df = pd.read_csv(path, sep='\t', names=['label', 'message'], encoding='latin-1')

    # Standardize labels: ham -> 0, spam -> 1
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # Store raw text for before/after comparison
    df['raw_message'] = df['message']

    # Clean text
    df['message'] = df['message'].apply(clean_text)

    # Drop any rows that became empty after cleaning
    df = df[df['message'].str.strip().astype(bool)].reset_index(drop=True)

    # Add source column
    df['source'] = 'sms'

    if save:
        out = os.path.join(PROCESSED_DIR, 'sms_cleaned.csv')
        df.to_csv(out, index=False)
        print(f"  [SMS] Saved {len(df)} rows to {out}")

    return df


def load_and_clean_emails(save=True):
    """Load the Phishing Email compilation dataset and return a cleaned DataFrame."""
    path = os.path.join(RAW_DIR, 'Phishing_Email.csv')
    df = pd.read_csv(path)

    # Standardize column names
    if 'text_combined' in df.columns:
        df = df.rename(columns={'text_combined': 'message'})
    elif 'Email Text' in df.columns:
        df = df.rename(columns={'Email Text': 'message'})

    if 'Email Type' in df.columns:
        df = df.rename(columns={'Email Type': 'label'})

    # Keep only needed columns
    df = df[['message', 'label']].dropna().reset_index(drop=True)

    # Store raw text
    df['raw_message'] = df['message']

    # Clean text
    df['message'] = df['message'].apply(clean_text)

    # Drop empty rows
    df = df[df['message'].str.strip().astype(bool)].reset_index(drop=True)

    # Add source column
    df['source'] = 'email'

    if save:
        out = os.path.join(PROCESSED_DIR, 'email_cleaned.csv')
        df.to_csv(out, index=False)
        print(f"  [Email] Saved {len(df)} rows to {out}")

    return df


def load_and_clean_urls(save=True, use_augmented=True):
    """
    Load URL dataset.
    If use_augmented=True and url_augmented.csv exists, load the augmented dataset
    (PhiUSIIL + diverse phishing/legit samples to fix dataset bias).
    Otherwise, load and clean the raw PhiUSIIL dataset.
    """
    augmented_path = os.path.join(PROCESSED_DIR, 'url_augmented.csv')
    if use_augmented and os.path.exists(augmented_path):
        df = pd.read_csv(augmented_path)
        print(f"  [URL] Loaded {len(df)} rows from augmented dataset: {augmented_path}")
        return df[['URL', 'label']].dropna().reset_index(drop=True)

    path = os.path.join(RAW_DIR, 'PhiUSIIL_Phishing_URL_Dataset.csv')
    df = pd.read_csv(path)

    # Keep only URL and label
    df = df[['URL', 'label']].dropna().reset_index(drop=True)

    if save:
        out = os.path.join(PROCESSED_DIR, 'url_cleaned.csv')
        df.to_csv(out, index=False)
        print(f"  [URL] Saved {len(df)} rows to {out}")

    return df


# ============================================================
# Master function called by main.py
# ============================================================

def run_data_prep():
    """Run the full data preparation step and return all three DataFrames."""
    print("  Loading and cleaning SMS data...")
    sms_df = load_and_clean_sms()

    print("  Loading and cleaning Email data...")
    email_df = load_and_clean_emails()

    print("  Loading and cleaning URL data...")
    url_df = load_and_clean_urls()

    return sms_df, email_df, url_df
