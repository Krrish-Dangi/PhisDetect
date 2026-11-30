# Data Preprocessing Report
## AI-Based Fraud and Phishing Detection System

**Date:** October 5, 2026  
**Author:** PhisDetect Team  
**Pipeline Stage:** Phase 1 — Data Preparation

---

## 1. Datasets Used

| # | Dataset | Source | Purpose |
|---|---------|--------|---------|
| 1 | SMS Spam Collection | UCI Machine Learning Repository | SMS fraud/spam detection |
| 2 | Phishing Email Dataset (Compilation) | Kaggle (naserabdullahalam) | Email phishing detection |
| 3 | PhiUSIIL Phishing URL Dataset | UCI / Kaggle (shashwatwork) | URL phishing detection |

---

## 2. Preprocessing Steps Applied (Text Data — SMS & Emails)

The following NLP preprocessing pipeline was applied to all text-based datasets (SMS and Email):

1. **Lowercasing** — All text converted to lowercase for uniformity.
2. **URL Replacement** — Any URLs found inside the text body were replaced with a generic `URL` token.
3. **HTML Tag Removal** — HTML tags (e.g., `<br>`, `<div>`) were stripped out.
4. **Email Address Replacement** — Email addresses were replaced with a generic `EMAIL` token.
5. **Non-Alphabetic Character Removal** — Numbers, punctuation, and special characters were removed. Only letters and spaces were retained.
6. **Whitespace Normalization** — Multiple spaces collapsed into single spaces; leading/trailing spaces trimmed.
7. **Stopword Removal** — Common English stopwords (e.g., "the", "is", "at", "on") were removed using NLTK's stopword corpus.
8. **Lemmatization** — Words reduced to their dictionary base form using NLTK's WordNet Lemmatizer (e.g., "strategies" → "strategy", "euros" → "euro").

**Tools Used:** Python 3.13, NLTK (stopwords, WordNet Lemmatizer), Regular Expressions (re module).

---

## 3. SMS Spam Collection — Before vs After

### 3.1 Dataset Overview

| Property | Value |
|----------|-------|
| Total Rows (after cleaning) | 5,559 |
| Rows Dropped (empty after cleaning) | 13 |
| Label: Legitimate (ham) | 4,812 (86.6%) |
| Label: Spam/Fraud | 747 (13.4%) |
| Class Balance | Imbalanced — will require class weighting during training |

### 3.2 Statistical Comparison

| Metric | Before (Raw) | After (Cleaned) | Reduction |
|--------|-------------|-----------------|-----------|
| Average Character Length | 81 | 48 | -40.7% |
| Average Word Count | 15.6 | 8.5 | -45.5% |

### 3.3 Sample Transformations

**Sample 1 — Legitimate Message:**
- **Before:** `"Aiyo u so poor thing... Then u dun wan 2 eat? U bathe already?"`
- **After:** `"aiyo poor thing dun wan eat bathe already"`
- **Changes:** Stopwords "u", "so", "then" removed. Numbers and punctuation removed.

**Sample 2 — Legitimate Message:**
- **Before:** `"U coming back 4 dinner rite? Dad ask me so i re confirm wif u..."`
- **After:** `"coming back dinner rite dad ask confirm wif"`
- **Changes:** Pronouns/stopwords "U", "me", "so", "i" removed. Number "4" removed.

**Sample 3 — Legitimate Message:**
- **Before:** `"Fun fact: although you would think armand would eventually build up a tolerance or some shit considering how much he smokes, he gets fucked up in like 2 hits"`
- **After:** `"fun fact although would think armand would eventually build tolerance shit considering much smoke get fucked like hit"`
- **Changes:** Lemmatization applied ("smokes" → "smoke", "gets" → "get", "hits" → "hit"). Number "2" removed.

---

## 4. Phishing Email Dataset — Before vs After

### 4.1 Dataset Overview

| Property | Value |
|----------|-------|
| Total Rows (after cleaning) | 82,484 |
| Rows Dropped (empty after cleaning) | 2 |
| Label: Phishing/Spam | 42,889 (52.0%) |
| Label: Legitimate | 39,595 (48.0%) |
| Class Balance | Well balanced |

### 4.2 Statistical Comparison

| Metric | Before (Raw) | After (Cleaned) | Reduction |
|--------|-------------|-----------------|-----------|
| Average Character Length | 1,289 | 1,095 | -15.1% |
| Average Word Count | 160.6 | 150.0 | -6.6% |

**Note:** The reduction is smaller compared to SMS because emails are longer and contain proportionally fewer stopwords relative to content words.

### 4.3 Sample Transformations

**Sample 1 — Legitimate Email:**
- **Before:** `"...hedges new power company warrants monetized hawaii 125 0 mcgarret swaps put october 4 september accordingly recalculated..."`
- **After:** `"...hedge new power company warrant monetized hawaii mcgarret swap put october september accordingly recalculated..."`
- **Changes:** Lemmatized ("hedges" → "hedge", "warrants" → "warrant", "swaps" → "swap"). Numbers "125", "0", "4" removed.

**Sample 2 — Phishing Email:**
- **Before:** `"...receive 300 euros free first deposit wed 06 aug 2008 170354 0000 best places play best strategies win..."`
- **After:** `"...receive euro free first deposit wed aug best place play best strategy win..."`
- **Changes:** Numbers removed. Lemmatized ("euros" → "euro", "places" → "place", "strategies" → "strategy").

**Sample 3 — Phishing Email:**
- **Before:** `"...2 pills day incredible quick gains length thickness gains permanent results guarante..."`
- **After:** `"...pill day incredible quick gain length thickness gain permanent result guaranteed..."`
- **Changes:** Lemmatized ("pills" → "pill", "gains" → "gain", "results" → "result"). Number "2" removed.

---

## 5. PhiUSIIL Phishing URL Dataset — Summary

### 5.1 Dataset Overview

| Property | Value |
|----------|-------|
| Total URLs | 235,795 |
| Label: Phishing | 134,850 (57.2%) |
| Label: Legitimate | 100,945 (42.8%) |
| Class Balance | Well balanced |
| Average URL Length | 35 characters |

### 5.2 Preprocessing Applied

No text-level NLP preprocessing was applied to URLs. The raw URL strings are preserved as-is because:
- URL structure and special characters carry important signals (e.g., number of dots, slashes, presence of `@`).
- Feature extraction (URL length, character counts, IP detection, etc.) will be performed in Phase 2 — Feature Engineering.

### 5.3 Sample URLs

| # | Label | URL |
|---|-------|-----|
| 1 | Phishing | `https://www.northcm.ac.th` |
| 2 | Legitimate | `https://unitedmartialartscenters.com/at0/mygov/personal.html` |
| 3 | Legitimate | `https://email.mail1.onesignal.os.tc/c/ejwcz02untamqo...` |

---

## 6. Summary of Cleaned Data Files

All cleaned datasets were saved to `backend/data/processed/`:

| File | Rows | Columns |
|------|------|---------|
| `sms_cleaned.csv` | 5,559 | label, message, raw_message, source |
| `email_cleaned.csv` | 82,484 | message, label, raw_message, source |
| `url_cleaned.csv` | 235,795 | URL, label |

---

## 7. Next Steps

- **Phase 2:** Feature Engineering — TF-IDF vectorization for text; lexical feature extraction for URLs.
- **Phase 3:** Model Training — Train classifiers (Logistic Regression, SVM, Random Forest).
- **Phase 4:** Model Evaluation — Compute Recall, Precision, F1-Score, ROC-AUC.
- **Phase 5:** Explainable AI — Integrate SHAP (for URLs) and LIME (for text).
- **Phase 6:** Serialization — Save trained models for deployment.
