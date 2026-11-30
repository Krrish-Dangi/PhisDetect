"""
Step 3: Training URL Model on Augmented Dataset (Diverse Phishing & Legit)
with 27 debiased features.
Saves model to backend/models/url_model.pkl and backend/models/url_feature_names.pkl
"""
import sys, os
sys.path.insert(0, r'd:\Fraud Phishing Project\PhisDetect\backend\src')
os.chdir(r'd:\Fraud Phishing Project\PhisDetect')

import numpy as np
import pandas as pd
import joblib

from features.url_features import (
    build_url_features, extract_single_url_features,
    get_debiased_feature_names, get_feature_names, BIASED_FEATURES
)
from train.train_models import train_url_model

print("=" * 70)
print("  STEP 3: Data Augmentation + 27 Debiased Features → Retrain")
print("=" * 70)

# --- 1. Load data ---
print("\n[1] Loading augmented URL data...")
augmented_path = 'backend/data/processed/url_augmented.csv'
if not os.path.exists(augmented_path):
    print(f"Error: {augmented_path} not found.")
    sys.exit(1)

url_df = pd.read_csv(augmented_path)
url_df = url_df[['URL', 'label']].dropna().reset_index(drop=True)
print(f"    Total augmented URLs: {len(url_df):,}")
print(f"    Phishing: {(url_df['label'] == 1).sum():,} ({(url_df['label'] == 1).mean()*100:.1f}%)")
print(f"    Legit   : {(url_df['label'] == 0).sum():,} ({(url_df['label'] == 0).mean()*100:.1f}%)")

# --- 2. Build features ---
print("\n[2] Building 27 debiased features...")
X_url, y_url, feature_names = build_url_features(url_df, drop_biased=True)
print(f"    Feature matrix shape: {X_url.shape}")
print(f"    Features used ({len(feature_names)}): {feature_names}")

# --- 3. Train Random Forest ---
print("\n[3] Training Random Forest model...")
url_model, url_metrics, X_train, X_test, y_train, y_test = train_url_model(X_url, y_url)

# --- 4. Save Models ---
print("\n[4] Saving model & feature metadata...")
MODELS_DIR = r'd:\Fraud Phishing Project\PhisDetect\backend\models'
os.makedirs(MODELS_DIR, exist_ok=True)
joblib.dump(url_model, os.path.join(MODELS_DIR, 'url_model.pkl'))
joblib.dump(feature_names, os.path.join(MODELS_DIR, 'url_feature_names.pkl'))
print(f"    Saved URL model -> {os.path.join(MODELS_DIR, 'url_model.pkl')}")
print(f"    Saved feature names -> {os.path.join(MODELS_DIR, 'url_feature_names.pkl')}")

# --- 5. Feature Importances ---
print("\n" + "=" * 70)
print("  FEATURE IMPORTANCES (Step 3 Augmented Model)")
print("=" * 70)
importances = url_model.feature_importances_
imp_sorted = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
for name, imp in imp_sorted:
    bar = '#' * int(imp * 100)
    print(f"  {name:<25} {imp:.4f}  {bar}")

# --- 6. Real-World Evaluation Suite ---
print("\n" + "=" * 70)
print("  REAL-WORLD VALIDATION SUITE")
print("=" * 70)

test_urls = [
    ('http://paypal-secure-verify.com/login.php', 'Phishing'),
    ('http://192.168.1.1/admin/login', 'Phishing'),
    ('https://amazon.com.verify-account.tk/signin', 'Phishing'),
    ('http://bit.ly/3xR4kL', 'Phishing'),
    ('https://secure-banking-login.com/update', 'Phishing'),
    ('http://login-microsoft-verify.xyz/account', 'Phishing'),
    ('http://apple-id-verify.online/signin', 'Phishing'),
    ('https://chase-security-check.xyz/auth', 'Phishing'),
    ('https://www.google.com/search?q=python', 'Legit'),
    ('https://github.com/user/repo/blob/main/README.md', 'Legit'),
    ('https://stackoverflow.com/questions/12345', 'Legit'),
    ('https://www.amazon.com/dp/B08N5WRWNW', 'Legit'),
    ('https://en.wikipedia.org/wiki/Phishing', 'Legit'),
    ('https://python.org/downloads', 'Legit'),
]

debiased_names = get_debiased_feature_names()
correct_count = 0
phish_correct = 0
phish_total = sum(1 for _, exp in test_urls if exp == 'Phishing')
legit_correct = 0
legit_total = sum(1 for _, exp in test_urls if exp == 'Legit')
total = len(test_urls)

print(f"\n{'URL':<56} {'Expected':<10} {'Got':<10} {'Conf':>5} {'Result'}")
print("-" * 105)

for url, expected in test_urls:
    feats = extract_single_url_features(url)
    X = np.array([[feats[f] for f in debiased_names]])
    pred = url_model.predict(X)[0]
    proba = url_model.predict_proba(X)[0]
    pred_label = 'Phishing' if pred == 1 else 'Legit'
    conf = max(proba) * 100
    is_correct = pred_label == expected
    if is_correct:
        correct_count += 1
        if expected == 'Phishing':
            phish_correct += 1
        else:
            legit_correct += 1
    icon = 'OK' if is_correct else 'WRONG'
    print(f"{url:<56} {expected:<10} {pred_label:<10} {conf:>4.0f}% [{icon}]")

print("-" * 105)
print(f"Overall Real-World Accuracy : {correct_count}/{total} ({correct_count/total*100:.1f}%)")
print(f"Phishing Detection Accuracy : {phish_correct}/{phish_total} ({phish_correct/phish_total*100:.1f}%)")
print(f"Legit Preservation Accuracy : {legit_correct}/{legit_total} ({legit_correct/legit_total*100:.1f}%)")

# --- 7. Full 4-Stage Comparison ---
print("\n" + "=" * 70)
print("  PROGRESSION TABLE: Baseline -> Step 1 -> Step 2 -> Step 3")
print("=" * 70)

stages = [
    ("Baseline (Biased 21f)", 99.53, 99.30, 99.88, 99.59, 99.73, "0/5 (0%)"),
    ("Step 1 (Drop Biased 17f)", 95.78, 93.59, 99.42, 96.42, 99.18, "0/5 (0%)"),
    ("Step 2 (New Feats 27f)", 89.04, 85.00, 98.17, 91.11, 97.20, "0/6 (0% phish)"),
    ("Step 3 (Augmented 27f)", 
     url_metrics['accuracy']*100, 
     url_metrics['precision']*100, 
     url_metrics['recall']*100, 
     url_metrics['f1']*100, 
     url_metrics['roc_auc']*100 if url_metrics['roc_auc'] else 0.0,
     f"{phish_correct}/{phish_total} ({phish_correct/phish_total*100:.0f}%)"),
]

print(f"\n  {'Stage':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'ROC-AUC':<10} {'Real Phishing'}")
print(f"  {'-'*95}")
for name, acc, prec, rec, f1, auc, phish_eval in stages:
    print(f"  {name:<25} {acc:>6.2f}%    {prec:>6.2f}%    {rec:>6.2f}%    {f1:>6.2f}%    {auc:>6.2f}%    {phish_eval}")
