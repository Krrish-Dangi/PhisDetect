# Feature Engineering Report
## AI-Based Fraud and Phishing Detection System

**Date:** October 5, 2026  
**Author:** PhisDetect Team  
**Pipeline Stage:** Phase 2 — Feature Engineering

---

## 1. Overview

Feature Engineering converts raw text and URLs into numerical representations that machine learning models can process. Two separate pipelines were built:

1. **Text Features (TF-IDF)** — For SMS messages and Emails
2. **URL Features (Lexical Extraction)** — For phishing URL detection

---

## 2. Text Feature Engineering (TF-IDF)

### 2.1 Approach

We used **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert cleaned text into numerical feature vectors. TF-IDF assigns higher weights to words that are frequent in a specific document but rare across the overall corpus, making it excellent at identifying discriminative words like "verify", "click", or "replica".

### 2.2 Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `max_features` | 10,000 | Limits vocabulary to the top 10K most informative terms |
| `ngram_range` | (1, 2) | Captures both single words (unigrams) and two-word phrases (bigrams) |
| `min_df` | 2 | Ignores terms appearing in fewer than 2 documents (removes noise) |
| `max_df` | 0.95 | Ignores terms appearing in more than 95% of documents (removes overly common words) |
| `sublinear_tf` | True | Applies logarithmic scaling to term frequency (dampens effect of very frequent terms) |

### 2.3 Corpus Statistics

| Metric | Value |
|--------|-------|
| Combined corpus size (SMS + Email) | 88,043 documents |
| Legitimate messages | 44,407 (50.4%) |
| Spam/Phishing messages | 43,636 (49.6%) |
| TF-IDF matrix shape | 88,043 rows x 10,000 features |
| Vocabulary size | 10,000 terms |

### 2.4 Top Discriminative Features

#### Top 10 TF-IDF Features for SPAM/PHISHING

| Rank | Feature | Avg TF-IDF Score |
|------|---------|-----------------|
| 1 | `aug` | 0.0366 |
| 2 | `url` | 0.0347 |
| 3 | `wed aug` | 0.0215 |
| 4 | `wed` | 0.0214 |
| 5 | `watch` | 0.0202 |
| 6 | `thu` | 0.0195 |
| 7 | `thu aug` | 0.0195 |
| 8 | `replica` | 0.0179 |
| 9 | `email` | 0.0169 |
| 10 | `click` | 0.0155 |

**Observations:**
- Words like `replica`, `click`, and `watch` are classic spam/phishing indicators.
- Day-of-week tokens (`wed`, `thu`) and month tokens (`aug`) appear due to email header timestamps commonly found in spam email datasets.
- The `url` token appears because our preprocessing replaced embedded links with a "URL" placeholder — phishing emails contain more embedded links.

#### Top 10 TF-IDF Features for LEGITIMATE

| Rank | Feature | Avg TF-IDF Score |
|------|---------|-----------------|
| 1 | `url` | 0.0227 |
| 2 | `enron` | 0.0194 |
| 3 | `wrote` | 0.0169 |
| 4 | `list` | 0.0164 |
| 5 | `would` | 0.0164 |
| 6 | `please` | 0.0163 |
| 7 | `aug` | 0.0153 |
| 8 | `thanks` | 0.0148 |
| 9 | `message` | 0.0145 |
| 10 | `know` | 0.0143 |

**Observations:**
- `enron` appears because a significant portion of legitimate emails come from the Enron Email Dataset.
- Words like `wrote`, `thanks`, `please`, and `would` are characteristic of professional, conversational email exchanges.

---

## 3. URL Feature Engineering (Lexical Extraction)

### 3.1 Approach

We extract **21 structural and lexical features** directly from the URL string using Python's `urllib.parse` module and regular expressions. **No network requests or DNS lookups are performed**, ensuring the feature extraction is:
- **Instant** — Works in milliseconds per URL
- **Reliable** — Never fails due to network issues or offline phishing sites
- **Lightweight** — No external API dependencies

### 3.2 Complete Feature List

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | `url_length` | Integer | Total character count of the URL |
| 2 | `domain_length` | Integer | Character count of the domain portion |
| 3 | `path_length` | Integer | Character count of the path portion |
| 4 | `num_dots` | Integer | Count of `.` characters |
| 5 | `num_hyphens` | Integer | Count of `-` characters |
| 6 | `num_underscores` | Integer | Count of `_` characters |
| 7 | `num_slashes` | Integer | Count of `/` characters |
| 8 | `num_question_marks` | Integer | Count of `?` characters |
| 9 | `num_equals` | Integer | Count of `=` characters |
| 10 | `num_at_signs` | Integer | Count of `@` characters |
| 11 | `num_ampersands` | Integer | Count of `&` characters |
| 12 | `num_digits` | Integer | Count of digit characters (0-9) |
| 13 | `digit_ratio` | Float | Ratio of digits to total URL length |
| 14 | `num_subdomains` | Integer | Number of subdomains (e.g., `a.b.example.com` = 2) |
| 15 | `has_ip` | Binary | Whether the domain is a raw IP address (e.g., `192.168.1.1`) |
| 16 | `is_https` | Binary | Whether the URL uses HTTPS protocol |
| 17 | `has_port` | Binary | Whether a non-standard port is specified |
| 18 | `path_depth` | Integer | Number of directory levels in the path |
| 19 | `query_length` | Integer | Character count of the query string |
| 20 | `fragment_length` | Integer | Character count of the URL fragment |
| 21 | `has_suspicious_word` | Binary | Whether URL contains keywords like "login", "verify", "secure", "bank", etc. |

### 3.3 Dataset Statistics

| Metric | Value |
|--------|-------|
| Total URLs processed | 235,795 |
| Feature matrix shape | 235,795 rows x 21 features |
| Phishing URLs | 134,850 (57.2%) |
| Legitimate URLs | 100,945 (42.8%) |

### 3.4 Feature Comparison: Phishing vs Legitimate

| Feature | Phishing (Avg) | Legitimate (Avg) | Difference |
|---------|---------------|-----------------|------------|
| `url_length` | 27.23 | 46.24 | -19.01 |
| `domain_length` | 19.23 | 24.46 | -5.23 |
| `path_length` | 0.00 | 8.73 | -8.73 |
| `num_dots` | 2.16 | 2.38 | -0.22 |
| `num_hyphens` | 0.08 | 0.71 | -0.62 |
| `num_slashes` | 2.00 | 3.02 | -1.02 |
| `num_digits` | 0.05 | 4.34 | -4.29 |
| `digit_ratio` | 0.00 | 0.06 | -0.06 |
| `is_https` | 1.00 | 0.49 | **+0.51** |
| `path_depth` | 0.00 | 0.59 | -0.59 |
| `query_length` | 0.00 | 5.17 | -5.17 |
| `has_suspicious_word` | 0.01 | 0.10 | -0.09 |

### 3.5 Key Insights from URL Features

1. **Phishing URLs are shorter and simpler:** In this dataset, phishing URLs (avg 27 chars) are significantly shorter than legitimate URLs (avg 46 chars). This is because many phishing URLs in the dataset are clean-looking domain-only URLs designed to impersonate real brands (e.g., `https://www.bikeseoul.com`), while legitimate URLs often include complex paths, query parameters, and tracking codes.

2. **HTTPS is NOT a safety indicator:** 100% of phishing URLs use HTTPS (`is_https = 1.00`) vs only 49% of legitimate URLs. This confirms a well-known modern trend — attackers now routinely obtain free SSL certificates (e.g., Let's Encrypt) to appear trustworthy.

3. **Legitimate URLs are more complex:** They have deeper paths (`path_depth: 0.59 vs 0.00`), longer query strings (`query_length: 5.17 vs 0.00`), more digits, and more hyphens — reflecting real-world URL structures with tracking parameters and content paths.

4. **Suspicious keywords are rare overall:** Only ~1% of phishing and ~10% of legitimate URLs contain keywords like "login" or "verify". This shows that keyword-based detection alone is insufficient, validating our multi-feature approach.

---

## 4. Tools and Libraries Used

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.13 | Runtime |
| scikit-learn | 1.9.1 | TfidfVectorizer |
| NLTK | Latest | Stopwords, Lemmatization (in preprocessing) |
| pandas | 3.0.6 | Data manipulation |
| NumPy | 2.5.3 | Numerical operations |
| urllib.parse | stdlib | URL parsing |

---

## 5. Output Files

| Output | Location | Description |
|--------|----------|-------------|
| TF-IDF Vectorizer | In-memory (serialized in Phase 6) | Fitted vectorizer for text inference |
| URL Feature Matrix | In-memory (used in Phase 3) | 235,795 x 21 NumPy array |
| Text Feature Matrix | In-memory (used in Phase 3) | 88,043 x 10,000 sparse matrix |

---

## 6. Next Steps

- **Phase 3:** Model Training — Split data, train classifiers (Logistic Regression, SVM, Random Forest), hyperparameter tuning.
- **Phase 4:** Model Evaluation — Compute Recall, Precision, F1-Score, ROC-AUC on held-out test set.
- **Phase 5:** Explainable AI — Integrate SHAP (for URL model) and LIME (for text model).
- **Phase 6:** Serialization — Save trained models and vectorizers to `backend/models/`.
