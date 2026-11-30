"""
run_explain_demo.py - Comprehensive demonstration of Explainable AI (SHAP & LIME)
for PhisDetect fraud & phishing models.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless backend
import matplotlib.pyplot as plt
import shap

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from explain.explain_url import URLExplainer
from explain.explain_text import TextExplainer
from features.url_features import extract_single_url_features

DOCS_IMG_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', '..', 'docs', 'images'))
os.makedirs(DOCS_IMG_DIR, exist_ok=True)


def run_demo():
    print("=" * 70)
    print("  PHISDETECT EXPLAINABLE AI (XAI) DEMONSTRATION")
    print("=" * 70)

    # ----------------------------------------------------
    # 1. URL Model Explanation (SHAP)
    # ----------------------------------------------------
    print("\n" + "#" * 70)
    print("  PART 1: URL MODEL EXPLANATIONS (SHAP TREEEXPLAINER)")
    print("#" * 70)

    url_explainer = URLExplainer()

    demo_urls = [
        "http://paypal-secure-verify.com/login.php",
        "http://192.168.1.1/admin/login",
        "https://www.google.com/search?q=python+security",
    ]

    for u in demo_urls:
        exp = url_explainer.explain(u, top_k=5)
        print("\n" + url_explainer.format_explanation_text(exp))

    # ----------------------------------------------------
    # 2. Text Model Explanation (LIME)
    # ----------------------------------------------------
    print("\n" + "#" * 70)
    print("  PART 2: TEXT MODEL EXPLANATIONS (LIME TEXTEXPLAINER)")
    print("#" * 70)

    text_explainer = TextExplainer()

    demo_texts = [
        (
            "URGENT: Your account has been suspended due to suspicious activity. "
            "Please click the link below to verify your login credentials immediately: "
            "http://security-update.online"
        ),
        (
            "Hi team, just a reminder about our project sync scheduled for tomorrow "
            "at 10:00 AM. Please review the attached slide deck beforehand. Thanks!"
        )
    ]

    for idx, t in enumerate(demo_texts, start=1):
        exp = text_explainer.explain(t, num_features=6)
        print("\n" + text_explainer.format_explanation_text(exp))

        # Save HTML interactive report for the phishing text
        if idx == 1:
            html_out = os.path.join(DOCS_IMG_DIR, 'lime_phishing_email.html')
            text_explainer.save_html_report(exp, html_out)
            print(f"  [Export] Saved interactive LIME HTML widget -> {html_out}")

    # ----------------------------------------------------
    # 3. Generate Global SHAP Feature Importance Plot
    # ----------------------------------------------------
    print("\n" + "#" * 70)
    print("  PART 3: COMPUTING GLOBAL SHAP SUMMARY PLOT")
    print("#" * 70)

    csv_path = os.path.abspath(os.path.join(SRC_DIR, '..', 'data', 'processed', 'url_augmented.csv'))
    if os.path.exists(csv_path):
        print(f"Loading sample URLs from {csv_path}...")
        df = pd.read_csv(csv_path)
        sample = df.sample(n=min(600, len(df)), random_state=42).reset_index(drop=True)
        
        feature_names = url_explainer.feature_names
        feat_rows = sample['URL'].apply(extract_single_url_features).tolist()
        feat_df = pd.DataFrame(feat_rows)[feature_names]
        X_sample = feat_df.values.astype(np.float64)

        print("Computing TreeExplainer SHAP values for 600 samples...")
        sv = url_explainer.explainer.shap_values(X_sample)
        if isinstance(sv, list):
            shap_matrix = sv[1]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            shap_matrix = sv[:, :, 1]
        else:
            shap_matrix = sv

        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_matrix,
            feat_df,
            feature_names=feature_names,
            show=False,
            max_display=12
        )
        plt.title("PhisDetect URL Model — Top 12 Features by Global SHAP Impact", fontsize=14, pad=15)
        plt.tight_layout()

        plot_path = os.path.join(DOCS_IMG_DIR, 'shap_url_summary.png')
        plt.savefig(plot_path, dpi=180, bbox_inches='tight')
        plt.close()
        print(f"  [Export] Saved SHAP Global Summary Plot -> {plot_path}")
    else:
        print("url_augmented.csv not found, skipping global plot.")

    print("\n" + "=" * 70)
    print("  XAI DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == '__main__':
    run_demo()
