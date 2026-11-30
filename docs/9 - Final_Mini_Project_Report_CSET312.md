# PHISDETECT: EXPLAINABLE AI-BASED MULTI-MODAL FRAUD AND PHISHING DETECTION SYSTEM
### A MINI-PROJECT REPORT (CSET312)

**Submitted By:**
1. **Krrish Kumar Dangi** — `S24CSEU2369`
2. **Om Negi** — `S24CSEU0980`
3. **Rahul Kumar Agrawal** — `S24CSEU0305`
4. **Pratyush Dev** — `S24CSEU2393`
5. **Abhay Modanwal** — `S24CSEU2399`

**Submitted To:**  
School of Computer Science Engineering and Technology, Bennett University  
Greater Noida, 201310, Uttar Pradesh, India  
**Dec 2026**  
**GitHub Repository:** https://github.com/Krrish-Dangi/PhisDetect

> **Word Document Export:** A fully formatted, Times New Roman printable Microsoft Word report matching the Bennett University CSET312 template (including Cover Page, Declaration, Acknowledgement, TOC, List of Tables/Figures/Abbreviations, Abstract, Chapters 1–5, and all 20 embedded figures) is saved at [PhisDetect_Mini_Project_Report_Team Red.docx](file:///d:/Fraud%20Phishing%20Project/PhisDetect/docs/PhisDetect_Mini_Project_Report_Team%20Red.docx).

---

## DECLARATION

I/We hereby declare that the work which is being presented in the report entitled **"PHISDETECT: EXPLAINABLE AI-BASED MULTI-MODAL FRAUD AND PHISHING DETECTION SYSTEM"**, is an authentic record of my/our own work carried out during the period from August 2026 to December 2026 at School of Computer Science Engineering and Technology, Bennett University, Greater Noida.

The matters and the results presented in this report have not been submitted by me/us for the award of any other degree elsewhere.

| Candidate Name | Enrollment / Roll No. |
|---|---|
| Krrish Kumar Dangi | S24CSEU2369 |
| Om Negi | S24CSEU0980 |
| Rahul Kumar Agrawal | S24CSEU0305 |
| Pratyush Dev | S24CSEU2393 |
| Abhay Modanwal | S24CSEU2399 |

---

## ACKNOWLEDGEMENT

We would like to take this opportunity to express our deepest gratitude to our mentor, **[Mentor Name & Designation, SCSET, Bennett University]**, for guiding, supporting, and helping us in every possible way. We were extremely fortunate to have their mentorship, as their insightful solutions to challenges faced during dataset debiasing, explainable AI integration, and system engineering contributed immensely towards the completion of this mini-project. We would also like to express our deepest gratitude to the Vice Chancellor, Dean, Head of Department, faculty members, and peers who helped us in the successful completion of this project.

---

## ABSTRACT

Digital communication channels including email, Short Message Service (SMS), and web hyperlinks remain the primary infection and credential-harvesting vectors in contemporary cybercrime. Traditional perimeter defenses rely heavily on static signature blocklists and domain reputation feeds, which fail to stop zero-day phishing infrastructure and short-lived social engineering campaigns. Conversely, conventional machine learning classifiers frequently act as opaque black boxes and suffer from severe generalization failures caused by dataset collection artifacts or isolated keyword overfitting. This mini-project presents PhisDetect, an end-to-end, explainable, multi-modal fraud and phishing detection system combining lightweight Natural Language Processing, debiased lexical URL inspection, security invariant calibration, and interactive interpretability.

For textual threat detection across SMS and email bodies, a combined corpus of 88,043 cleaned messages was vectorized using sublinear Term Frequency-Inverse Document Frequency across 10,000 unigrams and bigrams and classified with class-balanced Logistic Regression. On a stratified held-out split of 17,609 messages, the text classifier achieved 97.55 percent accuracy, 97.53 percent F1-score, and 99.71 percent area under the receiver operating characteristic curve. To eliminate false positives on benign urgent conversations lacking attack payloads, an Actionable Threat Intent Analyzer was integrated to verify the presence of links, callback numbers, financial hooks, or credential lures.

For URL threat detection, diagnostic auditing revealed that the 235,795-sample PhiUSIIL dataset induced backward rules equating deep paths and plain HTTP with legitimacy, causing the baseline Random Forest model to miss all tested real-world phishing URLs. By removing four biased attributes, engineering ten discriminative anti-bias features capturing Shannon domain entropy, brand impersonation, abused top-level domains, punycode, and URL shorteners, augmenting the corpus to 248,472 URLs, and normalizing standard www prefixes, held-out evaluation reached 92.40 percent accuracy, 98.99 percent recall, and 98.51 percent ROC-AUC, while real-world phishing detection jumped from zero percent to 100 percent across a 14-scenario adversarial suite. Finally, exact Shapley Additive Explanations and Local Interpretable Model-agnostic Explanations were exposed alongside fast-path inference through a FastAPI microservice and a React web dashboard, achieving sub-three-millisecond prediction latency.

---

## 1. INTRODUCTION

Phishing and digital social engineering remain the most pervasive initial-access mechanisms targeting enterprises, financial institutions, and individual consumers worldwide. Adversaries leverage urgency, authority impersonation, free SSL certificates, URL shorteners, and throwaway TLDs (`.tk`, `.xyz`, `.online`, `.top`) delivered seamlessly via emails, SMS (smishing), and hyperlinks. Traditional static blocklists lag behind newly minted domains, while synchronous DNS/WHOIS queries introduce unacceptable latency and external dependency failures.

### 1.1. Problem Statement
1. **Dataset Collection Bias in URL Corpora:** In PhiUSIIL, 100% of phishing URLs use HTTPS and have zero path depth, causing naive Random Forests (99.59% test F1) to learn backward rules (`HTTP = Legit`, `Deep Path = Legit`) and fail (0%) on real-world phishing URLs.
2. **False Positives on Benign Urgent Texts & Root Domains:** Isolated urgency weights (`urgent`, `help`) flag messages like `"URGENT!! I need help with my homework"` as fraud, while un-normalized `www.` prefixes flag `https://www.google.com` as phishing.
3. **Black-Box Opacity:** Security teams need exact feature and word attributions (SHAP/LIME) to trust and audit decisions.

---

## 2. BACKGROUND RESEARCH

### 2.1. Literature Review (10 Peer-Reviewed Works)
1. **Prasad & Chandra (2024) [1]:** Introduced PhiUSIIL (235,795 URLs); our audit identified structural collection bias resolved via feature debiasing.
2. **Sahingoz et al. (2019) [2]:** Showed Random Forests over zero-network lexical features excel in real-time URL detection.
3. **Verma & Das (2017) [3]:** Demonstrated Shannon entropy captures DGA randomness in phishing hostnames.
4. **Almeida et al. (2011) [4]:** Curated the UCI SMS Spam Collection (5,572 samples) and highlighted sparse TF-IDF linear classification.
5. **Jain & Gupta (2018) [5]:** Combined ML classifiers with official domain whitelist checks to curb false positives on major brands.
6. **Rao & Pais (2019) [6]:** Identified raw IP hosts, abused TLDs, double TLDs, and shorteners as key zero-day phishing cues.
7. **Bahnsen et al. (2017) [7]:** Benchmarked LSTMs vs. Random Forests, showing tree ensembles offer superior CPU speed and interpretability.
8. **Lundberg & Lee (2017) [8]:** Introduced SHAP and polynomial-time `TreeExplainer` ($O(TLD^2)$) for exact Shapley attributions.
9. **Ribeiro et al. (2016) [9]:** Formulated LIME perturbation surrogate explanations for text classifiers.
10. **Apruzzese et al. (2023) [10]:** Documented spurious dataset bias pitfalls in cybersecurity ML pipelines.

### 2.2. Quantifiable Objectives

| # | Goal / Objective | Target Metric / Acceptance Criterion |
|---|---|---|
| 1 | Multi-modal SMS & Email spam/phishing detection | F1-Score >= 95%, ROC-AUC >= 99% |
| 2 | Eliminate PhiUSIIL URL dataset bias | Real-world phishing detection >= 85% (from 0%) |
| 3 | Zero false positives on root domains & innocent urgent texts | 100% pass on `google.com`, `microsoft.com`, homework plea |
| 4 | Zero-network inference speed | 0 external DNS/HTTP calls; fast-path < 5 ms |
| 5 | Full XAI transparency | SHAP (URL) & LIME/Linear weights (Text) < 100 ms |
| 6 | Production REST API & React UI | FastAPI (5 endpoints, 100% tests) + React 19 dashboard |

---

## 3. METHODOLOGY

### 3.1. System Architecture & Dataset EDA

![System Architecture](images/report/diag01_system_architecture.png)
*Figure 1: PhisDetect 3-Tier Full-Stack & ML/XAI System Architecture*

| Dataset | Modality | Cleaned Records | Legitimate (Ham) | Spam / Phishing |
|---|---|---|---|---|
| UCI SMS Spam Collection | Mobile SMS | 5,559 | 4,812 (86.6%) | 747 (13.4%) |
| Kaggle & Enron Emails | Email Body | 82,484 | 39,595 (48.0%) | 42,889 (52.0%) |
| Combined Text Corpus | SMS + Email | 88,043 | 44,407 (50.4%) | 43,636 (49.6%) |
| PhiUSIIL Raw URLs | URL Strings | 235,795 | 100,945 (42.8%) | 134,850 (57.2%) |
| Augmented URL Dataset | URL Strings | 248,472 | 105,702 (42.5%) | 142,770 (57.5%) |

![Dataset EDA](images/report/diag06_dataset_eda.png)
*Figure 2: Dataset Class Distributions and NLP Preprocessing Noise Reduction*

### 3.2. Detailed Workflow & Design Diagrams

![Workflow](images/report/diag02_detailed_workflow.png)
*Figure 3: Dual-Pipeline Processing, Debiasing & Calibration Workflow*

![Use-Case Diagram](images/report/diag03_use_case_diagram.png)
*Figure 4: UML Use-Case Diagram*

![Class Diagram](images/report/diag04_class_diagram.png)
*Figure 5: UML Class Diagram*

![ER Diagram](images/report/diag05_er_data_diagram.png)
*Figure 6: Entity-Relationship & Data Flow Schema*

### 3.3. User Interface & REST API

![UI Dashboard](images/report/diag07_ui_dashboard_mockup.png)
*Figure 7: Rendered UI View of PhisDetect React Dashboard*

| Method | Endpoint | Schema | Function |
|---|---|---|---|
| `GET` | `/api/health` | `HealthResponse` | Model readiness status |
| `POST` | `/api/predict/url` | `URLPredictRequest` -> `Response` | Fast URL verdict & lexical flags |
| `POST` | `/api/predict/text` | `TextPredictRequest` -> `Response` | Fast SMS/Email verdict & intent |
| `POST` | `/api/explain/url` | `URLExplainRequest` -> `Response` | Exact SHAP feature attributions |
| `POST` | `/api/explain/text` | `TextExplainRequest` -> `Response` | LIME + linear token weights |

---

## 3.7. Experimental Results, Graphs & Statistics

### Text Model Performance (17,609 Test Samples)
* **Accuracy:** $97.55\%$ | **Precision:** $97.62\%$ | **Recall:** $97.43\%$ | **Specificity:** $97.67\%$ | **F1-Score:** $97.53\%$ | **ROC-AUC:** $99.71\%$ | **MCC:** $0.9510$

![Text Confusion Matrix](images/fig01_text_confusion_matrix.png)
*Figure 8: Text Model Confusion Matrix*

![Text ROC PR](images/fig02_text_roc_pr_curves.png)
*Figure 9: Text ROC-AUC (99.71%) & Precision-Recall Curve*

![Text Top Coefficients](images/fig03_text_top_coefficients.png)
*Figure 10: Top 15 Phishing vs. Legitimate TF-IDF N-Grams*

### URL Model Performance (49,695 Test Samples)
* **Accuracy:** $92.40\%$ | **Precision:** $89.02\%$ | **Recall:** $98.99\%$ | **Specificity:** $83.50\%$ | **F1-Score:** $93.74\%$ | **ROC-AUC:** $98.51\%$ | **MCC:** $0.8491$

![URL Confusion Matrix](images/fig04_url_confusion_matrix.png)
*Figure 11: URL Model Confusion Matrix*

![URL ROC PR](images/fig05_url_roc_pr_curves.png)
*Figure 12: URL ROC-AUC (98.51%) & Precision-Recall Curve*

![URL Feature Importance](images/fig06_url_feature_importance.png)
*Figure 13: All 27 URL Feature Importances Categorized*

![URL Model Evolution](images/fig07_url_model_evolution.png)
*Figure 14: Debiasing Evolution — Synthetic F1 vs. Real-World Detection (0% -> 100%)*

### Explainable AI (SHAP & LIME)

![Global SHAP](images/shap_url_summary.png)
*Figure 15: Global SHAP Summary Plot Across 600 URLs*

![Local SHAP](images/fig08_shap_url_attribution.png)
*Figure 16: Local SHAP Attribution — PayPal Spoof vs. Google Root*

![LIME Attribution](images/report/diag08_lime_word_attribution.png)
*Figure 17: LIME Phishing Attribution vs. Intent-Calibrated Innocent Urgent Text*

### Real-World Benchmarks, Remediation & Latency

![Benchmark Matrix](images/fig10_real_world_benchmark_matrix.png)
*Figure 18: 14/14 Real-World Adversarial Benchmark Scorecard*

![FP Remediation](images/fig09_false_positive_remediation.png)
*Figure 19: False Positive Remediation (Before vs. After Calibration)*

![Latency](images/fig11_latency_benchmark.png)
*Figure 20: Inference Latency Benchmark (Fast Path = 2.34 ms)*

---

## 4. CONCLUSION & REFERENCES

PhisDetect successfully resolves dataset bias, false-positive edge cases, and black-box opacity in multi-modal phishing detection, achieving **97.55% accuracy** on SMS/email text, **98.99% recall** on URLs, **100% (14/14)** on adversarial real-world benchmarks, and **< 2.5 ms** fast-path inference latency.

### Key References
1. A. Prasad and S. Chandra, "PhiUSIIL," *Computers & Security*, vol. 136, p. 103545, 2024.
2. O. K. Sahingoz et al., "Machine learning based phishing detection from URLs," *Expert Systems with Applications*, vol. 117, pp. 345-357, 2019.
3. R. Verma and A. Das, "What's in a URL: Fast feature extraction and malicious URL detection," *ACM IWSPA*, 2017.
4. T. A. Almeida et al., "Contributions to the study of SMS spam filtering," *ACM DocEng*, 2011.
5. A. K. Jain and B. B. Gupta, "Towards detection of phishing websites on client-side," *Telecommunication Systems*, vol. 68, 2018.
6. R. S. Rao and A. R. Pais, "Detection of phishing websites using an efficient feature-based ML framework," *Neural Computing & Applications*, vol. 31, 2019.
7. A. C. Bahnsen et al., "Classifying phishing URLs using recurrent neural networks," *IEEE APWG eCrime*, 2017.
8. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
9. M. T. Ribeiro et al., "'Why should I trust you?': Explaining the predictions of any classifier," *ACM SIGKDD*, 2016.
10. G. Apruzzese et al., "The role of machine learning in cybersecurity," *Digital Threats*, vol. 4, no. 1, 2023.
