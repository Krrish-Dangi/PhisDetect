# Explainable AI (XAI) Report
## AI-Based Fraud and Phishing Detection System

**Date:** November 19, 2026  
**Author:** PhisDetect Team  
**Pipeline Stage:** Phase 6 — Explainable AI (XAI) Implementation  

---

## 1. Executive Summary

In cybersecurity and fraud detection, high predictive accuracy alone is insufficient. When an automated system blocks a legitimate transaction or flags a mission-critical email as malicious, security analysts and end users require actionable, interpretable justifications.

Phase 6 implements a comprehensive **Explainable AI (XAI)** framework for PhisDetect, addressing both modalities of the system:
1. **URL Model (Random Forest)**: Explained via **SHAP (SHapley Additive exPlanations)** using `shap.TreeExplainer` on the 27 debiased structural and lexical features.
2. **Text Model (TF-IDF + Logistic Regression)**: Explained via **LIME (Local Interpretable Model-agnostic Explanations)** and exact linear coefficient attribution.

Every prediction output by PhisDetect now includes a complete attribution breakdown: which exact words, domain traits, or structural anomalies drove the verdict and by how much.

---

## 2. Methodology & Theoretical Foundation

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        U["Suspicious / Clean URL"]
        T["SMS / Email Text"]
    end

    subgraph Models["Trained ML Pipeline"]
        RF["Random Forest (27 Features)<br/>url_model.pkl"]
        LR["Logistic Regression (TF-IDF)<br/>text_model.pkl"]
    end

    subgraph Explainers["XAI Engines"]
        SHAP["SHAP TreeExplainer<br/>Exact Shapley Values"]
        LIME["LIME TextExplainer<br/>+ Linear Weight Attribution"]
    end

    subgraph Outputs["Interpretable Outputs"]
        U_EXP["URL Feature Impact Breakdown<br/>+ Global SHAP Summary Plot"]
        T_EXP["Word-Level Attribution<br/>+ Interactive LIME HTML Widget"]
    end

    U --> RF --> SHAP --> U_EXP
    T --> LR --> LIME --> T_EXP
```

### 2.1 SHAP for URL Detection (`explain_url.py`)

SHAP is grounded in cooperative game theory (Lloyd Shapley, 1953). It treats each feature in a prediction as a "player" in a coalition game, where the total payout is the model's prediction probability. 

The prediction $f(x)$ is decomposed additively:
$$f(x) = \phi_0 + \sum_{i=1}^{M} \phi_i(x)$$

Where:
- $\phi_0$ is the **base value** (prior expected value of phishing across the training population, $\approx 0.50$).
- $\phi_i(x)$ is the **Shapley value** of feature $i$ for input $x$. A positive $\phi_i > 0$ pushes the probability towards **Phishing**, while $\phi_i < 0$ pulls it towards **Legitimate**.
- $M = 27$ is the number of active features.

**Why `TreeExplainer`?**
For tree ensembles like Random Forest, `TreeExplainer` computes exact Shapley values in polynomial time $O(TLD^2)$ rather than exponential time $O(2^M)$, ensuring instantaneous real-time explanations suitable for production APIs.

### 2.2 LIME for Text Phishing & Spam Detection (`explain_text.py`)

LIME explains individual text predictions by learning an interpretable linear surrogate model locally around the prediction. 

For a given email or SMS:
1. LIME generates $N = 500$ perturbed variations by randomly masking out words.
2. It passes these perturbations through the complete PhisDetect pipeline (`clean_text` $\rightarrow$ `tfidf_vectorizer` $\rightarrow$ `logistic_regression.predict_proba`).
3. It weights perturbed instances by their cosine distance from the original document:
   $$\pi_x(z) = \exp\left(-\frac{D(x, z)^2}{\sigma^2}\right)$$
4. A weighted linear regression model is fit on these perturbations. The resulting coefficients represent the local importance of each word in the original document.

Additionally, PhisDetect provides an **exact linear decomposition** directly from the Logistic Regression weights:
$$\text{Logit}(x) = \beta_0 + \sum_{j \in \text{tokens}} \beta_j \cdot \text{TF-IDF}_j$$
This enables sub-millisecond keyword auditing alongside LIME's perturbation-based explanations.

---

## 3. URL Model Explainability Analysis (SHAP)

### 3.1 Global Feature Importance

A global SHAP analysis was conducted across a representative sample of 600 URLs from `backend/data/processed/url_augmented.csv`.

![SHAP Global Summary](images/shap_url_summary.png)

#### Top 10 Global Features by Mean Absolute SHAP Value

| Rank | Feature | Mean \|SHAP\| | Interpretation |
|:---:|---------|:-------------:|----------------|
| 1 | `url_length` | **0.183** | Primary structural anchor; short domain-only links vs deeply nested content |
| 2 | `num_digits` | **0.155** | Differentiates IP addresses and tracking IDs from pure alphabetical hostnames |
| 3 | `digit_ratio` | **0.132** | High digit density in hostnames strongly correlates with suspicious hosts |
| 4 | `tld_suspicious` | **0.090** | High positive impact towards phishing when `.xyz`, `.tk`, `.buzz`, `.online` are used |
| 5 | `domain_length` | **0.093** | Hostname length anomalies |
| 6 | `domain_entropy` | **0.064** | Detects algorithmically generated domain names (DGA) and randomized strings |
| 7 | `consonant_ratio` | **0.046** | High consonant-to-vowel ratio signals unpronounceable phishing domains |
| 8 | `subdomain_depth` | **0.040** | Multiple nested subdomains (e.g. `login.paypal.com.evil.tk`) |
| 9 | `has_suspicious_word` | **0.035** | Presence of "login", "verify", "secure", "bank" |
| 10 | `brand_impersonation` | **0.016** | Explicit use of protected brand names on non-official domains |

---

### 3.2 Local Case Studies (Individual URL Attributions)

#### Case Study 1: Targeted Brand Impersonation Phishing
**URL:** `http://paypal-secure-verify.com/login.php`  
**Verdict:** **PHISHING (94.8% Confidence)** | **Prior Base:** 50.0%

| Feature | Value | SHAP Contribution | Direction | Explanation |
|---------|:-----:|:-----------------:|:---------:|-------------|
| `brand_impersonation` | 1 | **+0.0833** | Towards Phishing | Domain contains "paypal" but is not registered to `paypal.com` |
| `has_suspicious_word` | 1 | **+0.0653** | Towards Phishing | URL contains multiple trigger keywords ("secure", "verify", "login") |
| `num_subdomains` | 0 | **+0.0706** | Towards Phishing | Direct domain spoof without standard corporate multi-tiered subdomains |
| `num_digits` | 0 | **+0.0563** | Towards Phishing | Absence of tracking identifiers |
| `special_char_ratio` | 0.083 | **+0.0312** | Towards Phishing | High hyphenation rate used to stitch brand name with trigger words |

> **Analyst Insight:** The model did not merely guess; it recognized the co-occurrence of a protected corporate brand with brand-separating hyphens and authentication keywords on a rogue domain.

---

#### Case Study 2: IP-Based Host Phishing
**URL:** `http://192.168.1.1/admin/login`  
**Verdict:** **PHISHING (98.0% Confidence)** | **Prior Base:** 50.0%

| Feature | Value | SHAP Contribution | Direction | Explanation |
|---------|:-----:|:-----------------:|:---------:|-------------|
| `has_ip` | 1 | **+0.1163** | Towards Phishing | Uses raw IPv4 address as hostname instead of a verified domain name |
| `domain_entropy` | 2.419 | **+0.0684** | Towards Phishing | Low numerical entropy typical of raw IP octets |
| `domain_length` | 11 | **+0.0659** | Towards Phishing | Short IP representation |
| `subdomain_depth` | 2 | **+0.0540** | Towards Phishing | Dot-delimited octet structure mimicking deep subdomain hierarchy |
| `url_length` | 30 | **+0.0531** | Towards Phishing | Concise payload link |

> **Analyst Insight:** Raw IP hostnames bypass standard DNS reputation filters. The model penalizes `has_ip=1` heavily (+0.1163 impact).

---

#### Case Study 3: Verified Legitimate Complex URL
**URL:** `https://www.google.com/search?q=python+security`  
**Verdict:** **LEGITIMATE (100.0% Confidence)** | **Prior Base:** 50.0%

| Feature | Value | SHAP Contribution | Direction | Explanation |
|---------|:-----:|:-----------------:|:---------:|-------------|
| `url_length` | 47 | **-0.2508** | Towards Legitimate | Natural search URL character length |
| `num_question_marks` | 1 | **-0.1119** | Towards Legitimate | Valid HTTP query parameter delimiter |
| `query_length` | 17 | **-0.0875** | Towards Legitimate | Search term query string structure |
| `num_equals` | 1 | **-0.0413** | Towards Legitimate | Standard `key=value` query syntax |
| `brand_impersonation` | 0 | **-0.0210** | Towards Legitimate | Official Google domain matching whitelist |

> **Analyst Insight:** The presence of standard URL query mechanics (`?`, `=`, query string length) pulls the prediction strongly towards Legitimate.

---

## 4. Text Model Explainability Analysis (LIME & Linear)

### 4.1 Local Case Studies (Email & SMS Attributions)

#### Case Study 1: Urgent Financial Phishing Email
**Input Text:**
> *"URGENT: Your account has been suspended due to suspicious activity. Please click the link below to verify your login credentials immediately: http://security-update.online"*

**Model Prediction:** **SPAM / PHISHING (98.86% Confidence)**

**LIME Word Importance Breakdown:**

```
Token Impact (Towards Phishing: [+] | Towards Legitimate: [-]):
----------------------------------------------------------------------
account      [+0.0438]  ████████████████████████
click        [+0.0376]  █████████████████████
URGENT       [+0.0265]  ███████████████
immediately  [+0.0263]  ███████████████
verify       [+0.0223]  ████████████
suspicious   [-0.0113]  ██████ (counter-signal)
```

**Exported Artifact:** Interactive visual LIME report saved to `docs/images/lime_phishing_email.html`.

> **Analyst Insight:** The classic social engineering markers—urgency (`URGENT`, `immediately`), call-to-action (`click`), and credential lure (`account`, `verify`)—dominate the feature space.

---

#### Case Study 2: Normal Business Collaboration Email
**Input Text:**
> *"Hi team, just a reminder about our project sync scheduled for tomorrow at 10:00 AM. Please review the attached slide deck beforehand. Thanks!"*

**Model Prediction:** **LEGITIMATE (99.19% Confidence)**

**LIME Word Importance Breakdown:**

```
Token Impact (Towards Legitimate: [-] | Towards Phishing: [+]):
----------------------------------------------------------------------
Thanks       [-0.0343]  ████████████████████
tomorrow     [-0.0218]  █████████████
attached     [-0.0199]  ████████████
project      [-0.0162]  ██████████
scheduled    [-0.0093]  ██████
sync         [+0.0080]  █████ (mild spam token)
```

> **Analyst Insight:** Conversational markers (`Thanks`, `attached`, `tomorrow`, `project`) overwhelmingly counteract generic corporate terminology (`sync`), preserving legitimate communications.

---

## 5. Software Architecture & Implementation

The XAI engine is encapsulated within `backend/src/explain/`:

```
backend/src/explain/
├── __init__.py               # Public API exports
├── explain_url.py            # URLExplainer class (SHAP TreeExplainer wrapper)
├── explain_text.py           # TextExplainer class (LIME + exact linear attribution)
└── run_explain_demo.py       # End-to-end verification script & plot generator
```

### 5.1 Programmatic Usage Examples

#### Explaining a URL with Python:
```python
from explain.explain_url import explain_url_prediction

explanation = explain_url_prediction("http://paypal-secure-verify.com/login.php")
print(explanation['prediction'])     # "PHISHING"
print(explanation['confidence'])     # 94.8
for item in explanation['top_features']:
    print(f"{item['feature']}: {item['shap_value']:+.4f} ({item['description']})")
```

#### Explaining Text with Python:
```python
from explain.explain_text import explain_text_prediction

explanation = explain_text_prediction("URGENT: Click here to verify your account")
print(explanation['prediction'])     # "SPAM / PHISHING"
for factor in explanation['lime_factors']:
    print(f"{factor['word']}: {factor['weight']:+.4f}")
```

### 5.2 Interactive CLI Integration

The interactive testing script `backend/src/test_model.py` was enhanced with dedicated XAI options:
- **`[3] Explain Text with AI (LIME)`**: Paste any email or SMS and view instant token weights.
- **`[4] Explain URL with AI (SHAP)`**: Paste any URL and view instant Shapley factor attributions.

---

## 6. API & Frontend Integration Roadmap (Phases 7 & 8)

The outputs from `URLExplainer` and `TextExplainer` are structured as JSON-serializable dictionaries, designed directly for FastAPI endpoints and frontend consumption:

```json
{
  "url": "http://paypal-secure-verify.com/login.php",
  "prediction": "PHISHING",
  "confidence": 94.8,
  "top_features": [
    {
      "feature": "brand_impersonation",
      "value": 1,
      "shap_value": 0.0833,
      "direction": "Phishing",
      "description": "Targeted Brand Mimicry (Non-official domain uses a trusted brand name)"
    }
  ]
}
```

In the frontend UI (Phase 8):
- **Risk Badges**: Displayed beside URLs (e.g. `[Brand Mimicry: High Risk]`, `[Abused TLD]`).
- **Waterfall / Bar Charts**: Rendered using Recharts or Chart.js from `shap_value` arrays.
- **Inline Word Highlighting**: Emails displayed with words highlighted in red (phishing weight) or green (safe weight).

---

## 7. Deliverables Summary

| Artifact | Location | Status |
|----------|----------|:------:|
| URL Explainer (SHAP) | `backend/src/explain/explain_url.py` | ✅ Production Ready |
| Text Explainer (LIME + Linear) | `backend/src/explain/explain_text.py` | ✅ Production Ready |
| Package Init | `backend/src/explain/__init__.py` | ✅ Production Ready |
| Demo & Plot Generator | `backend/src/explain/run_explain_demo.py` | ✅ Verified |
| Interactive CLI Update | `backend/src/test_model.py` | ✅ Interactive XAI Added |
| Global SHAP Summary Plot | `docs/images/shap_url_summary.png` | ✅ Generated |
| Interactive LIME HTML Widget | `docs/images/lime_phishing_email.html` | ✅ Generated |
| Documentation Report | `docs/5 - Explainability_Report.md` | ✅ Complete |
