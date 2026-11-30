# Baseline Model Training Report
## AI-Based Fraud and Phishing Detection System

**Date:** October 5, 2026  
**Author:** PhisDetect Team  
**Pipeline Stage:** Phase 3 — Model Training & Evaluation

---

## 1. Models Trained

| Model | Algorithm | Target Task | Training Data Size | Test Data Size |
|-------|-----------|-------------|-------------------|----------------|
| Text Model | Logistic Regression | SMS & Email Spam/Phishing Detection | 70,434 | 17,609 |
| URL Model | Random Forest (100 trees) | Phishing URL Detection | 188,636 | 47,159 |

**Data Split:** 80% Training / 20% Testing (stratified by label)

---

## 2. Text Model — Logistic Regression

### 2.1 Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Algorithm | Logistic Regression | Fast, interpretable, works well with high-dimensional TF-IDF |
| Solver | LBFGS | Efficient for large datasets |
| Max Iterations | 1000 | Ensures convergence on large corpus |
| Regularization (C) | 1.0 | Default; prevents overfitting |
| Class Weight | Balanced | Adjusts for SMS class imbalance (86% ham vs 14% spam) |
| Features | 10,000 TF-IDF features (unigrams + bigrams) | — |

### 2.2 Evaluation Metrics

| Metric | Score |
|--------|-------|
| **Accuracy** | 97.55% |
| **Precision** | 97.62% |
| **Recall** | 97.43% |
| **F1 Score** | 97.53% |
| **ROC-AUC** | 99.71% |

### 2.3 Confusion Matrix

|  | Predicted Legitimate | Predicted Spam/Phishing |
|--|---------------------|------------------------|
| **Actual Legitimate** | 8,675 (TN) | 207 (FP) |
| **Actual Spam/Phishing** | 224 (FN) | 8,503 (TP) |

### 2.4 Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Legitimate | 0.97 | 0.98 | 0.98 | 8,882 |
| Spam/Phishing | 0.98 | 0.97 | 0.98 | 8,727 |
| **Weighted Avg** | **0.98** | **0.98** | **0.98** | **17,609** |

### 2.5 Interpretation

- The text model achieves **97.5% F1 score** on the test set — an excellent baseline.
- **224 false negatives** (phishing emails classified as legitimate) — these are the most dangerous errors. Future improvements should target reducing this number.
- **207 false positives** (legitimate messages flagged as spam) — annoying but not dangerous.
- **ROC-AUC of 99.71%** indicates the model has outstanding class separation ability.

---

## 3. URL Model — Random Forest

### 3.1 Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Algorithm | Random Forest | Strong on tabular/feature-engineered data |
| Number of Trees | 100 | Good accuracy-speed tradeoff |
| Max Depth | 20 | Prevents overfitting while allowing complex patterns |
| Class Weight | Balanced | Adjusts for slight class imbalance (57% phishing vs 43% legit) |
| CPU Cores | All (n_jobs=-1) | Speeds up training |
| Features | 21 lexical URL features | — |

### 3.2 Evaluation Metrics

| Metric | Score |
|--------|-------|
| **Accuracy** | 99.53% |
| **Precision** | 99.30% |
| **Recall** | 99.88% |
| **F1 Score** | 99.59% |
| **ROC-AUC** | 99.73% |

### 3.3 Confusion Matrix

|  | Predicted Legitimate | Predicted Phishing |
|--|---------------------|-------------------|
| **Actual Legitimate** | 19,999 (TN) | 190 (FP) |
| **Actual Phishing** | 33 (FN) | 26,937 (TP) |

### 3.4 Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Legitimate | 1.00 | 0.99 | 0.99 | 20,189 |
| Phishing | 0.99 | 1.00 | 1.00 | 26,970 |
| **Weighted Avg** | **1.00** | **1.00** | **1.00** | **47,159** |

### 3.5 Interpretation

- The URL model achieves an exceptional **99.59% F1 score** with only 21 string-based features.
- **Only 33 false negatives** out of 26,970 phishing URLs — the model catches 99.88% of all phishing links.
- **190 false positives** — a small number of legitimate URLs flagged as phishing.
- This proves that **lexical features alone** (without any network requests) are highly effective for phishing URL detection.

---

## 4. Model Comparison Summary

| Metric | Text Model (LR) | URL Model (RF) |
|--------|-----------------|----------------|
| Accuracy | 97.55% | 99.53% |
| Precision | 97.62% | 99.30% |
| Recall | 97.43% | 99.88% |
| F1 Score | 97.53% | 99.59% |
| ROC-AUC | 99.71% | 99.73% |
| False Negatives | 224 | 33 |
| False Positives | 207 | 190 |

---

## 5. Saved Model Files

All trained models and artifacts are saved in `backend/models/`:

| File | Size | Description |
|------|------|-------------|
| `text_model.pkl` | — | Trained Logistic Regression model |
| `tfidf_vectorizer.pkl` | — | Fitted TF-IDF vectorizer (required for text inference) |
| `url_model.pkl` | — | Trained Random Forest model |

---

## 6. How to Test the Models

A standalone test script is available at `backend/src/test_model.py`. Run it with:

```
backend\venv\Scripts\python.exe backend\src\test_model.py
```

The script provides an interactive menu:
1. **Analyze Text** — Paste an SMS or email to check if it is spam/phishing
2. **Analyze URL** — Paste a URL to check if it is a phishing link

Each prediction returns a label, confidence score, and key features used.

---

## 7. Critical Finding: Dataset Bias in URL Model

During interactive manual testing via `test_model.py`, we discovered that despite achieving a 99.59% F1-score on the test set, the URL model fails to generalize to classic real-world phishing URLs (e.g., `http://paypal-secure-verify.com/login.php`). 

This is caused by **severe dataset bias** within the PhiUSIIL dataset. The Random Forest model memorized the flaws of the dataset collection method rather than learning generalizable phishing patterns:
1. **HTTPS Fallacy:** 100% of the phishing URLs in the training data use HTTPS, while only 49% of legitimate URLs do. The model incorrectly learned the rule: `HTTP = Legitimate`.
2. **Path Depth Bias:** The phishing URLs in the dataset are predominantly short domain-squatting links (zero path depth), whereas legitimate URLs have long, deep paths. Real-world phishing heavily utilizes deep paths (e.g., `/admin/login.php`), but the model learned the rule: `Long Paths = Legitimate`.
3. **Keyword Paradox:** Legitimate URLs in the dataset unexpectedly contain more suspicious keywords (10%) than the phishing URLs (1%). Thus, providing a URL with the word "login" actually shifts the model's prediction toward Legitimate.

**Resolution Plan for Future Iterations:**
- Source a more representative and diverse phishing URL dataset (e.g., PhishTank, OpenPhish).
- Drop heavily biased features (e.g., `is_https`) during feature engineering to force the model to rely on actual structural anomalies rather than collection artifacts.

---

## 8. Next Steps (Future Improvements)

- **Hyperparameter Tuning:** Use GridSearchCV/RandomizedSearchCV to optimize model parameters.
- **Additional Models:** Experiment with SVM, XGBoost, or LightGBM for potential accuracy gains.
- **Explainable AI (XAI):** Integrate SHAP for the URL model and LIME for the text model to explain individual predictions.
- **Cross-Validation:** Run 5-fold CV to get more robust performance estimates.
- **Threshold Tuning:** Adjust the decision threshold (default 0.5) to optimize for recall (catch more phishing) at the cost of precision.
