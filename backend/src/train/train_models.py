"""
train_models.py - Baseline model training for text and URL classification.

Text Model:  Logistic Regression (fast, interpretable, great with TF-IDF)
URL Model:   Random Forest (strong on tabular/feature-engineered data)
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, recall_score, precision_score, roc_auc_score
)


def _print_evaluation(name, y_test, y_pred, y_proba=None):
    """Print a full evaluation report for a trained model."""
    print(f"\n    --- {name} Evaluation ---")
    print(f"    Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"    Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"    Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"    F1 Score  : {f1_score(y_test, y_pred):.4f}")
    if y_proba is not None:
        print(f"    ROC-AUC   : {roc_auc_score(y_test, y_proba):.4f}")
    print(f"\n    Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"      TN={cm[0][0]:>6}   FP={cm[0][1]:>6}")
    print(f"      FN={cm[1][0]:>6}   TP={cm[1][1]:>6}")
    print(f"\n    Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Spam/Phishing']))

    # Return metrics as a dict for documentation
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba) if y_proba is not None else None,
        'confusion_matrix': cm,
    }
    return metrics


def train_text_model(X_text, y_text, test_size=0.2, random_state=42):
    """
    Train a baseline Logistic Regression model on the TF-IDF text features.

    Returns:
        model: Trained LogisticRegression
        metrics: Dict of evaluation metrics
        X_train, X_test, y_train, y_test: Split data
    """
    print("    Splitting text data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y_text, test_size=test_size,
        random_state=random_state, stratify=y_text
    )
    print(f"    Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    print("    Training Logistic Regression (baseline)...")
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',   # Handle imbalanced SMS data
        solver='lbfgs',
        C=1.0,
        random_state=random_state
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = _print_evaluation("Text Model (Logistic Regression)", y_test, y_pred, y_proba)

    return model, metrics, X_train, X_test, y_train, y_test


def train_url_model(X_url, y_url, test_size=0.2, random_state=42):
    """
    Train a baseline Random Forest model on the URL lexical features.

    Returns:
        model: Trained RandomForestClassifier
        metrics: Dict of evaluation metrics
        X_train, X_test, y_train, y_test: Split data
    """
    print("    Splitting URL data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_url, y_url, test_size=test_size,
        random_state=random_state, stratify=y_url
    )
    print(f"    Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    print("    Training Random Forest (baseline)...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        class_weight='balanced',
        random_state=random_state,
        n_jobs=-1               # Use all CPU cores
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = _print_evaluation("URL Model (Random Forest)", y_test, y_pred, y_proba)

    return model, metrics, X_train, X_test, y_train, y_test
