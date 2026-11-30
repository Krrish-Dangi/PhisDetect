# PhisDetect: Explainable AI-Based Multi-Modal Fraud and Phishing Detection System

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61DAFB.svg)](https://react.dev/)
[![XAI](https://img.shields.io/badge/Explainability-SHAP%20%26%20LIME-6366f1.svg)](#explainable-ai-xai)

**PhisDetect** is a full-stack, zero-network machine learning cybersecurity platform that detects **phishing URLs**, **fraudulent emails**, and **SMS spam/smishing** in real time ($< 2.5\text{ ms}$ fast path) while providing transparent **SHAP** and **LIME** feature attributions for every verdict.

> **Bennett University Mini-Project (CSET312 — Dec 2026)**  
> **Team Members:**
> 1. **Krrish Kumar Dangi** (`S24CSEU2369`)
> 2. **Om Negi** (`S24CSEU0980`)
> 3. **Rahul Kumar Agrawal** (`S24CSEU0305`)
> 4. **Pratyush Dev** (`S24CSEU2393`)
> 5. **Abhay Modanwal** (`S24CSEU2399`)

---

## Key Capabilities & Model Performance

| Module | Algorithm & Feature Space | Accuracy | Recall | F1-Score | ROC-AUC | Fast-Path Latency |
|---|---|---|---|---|---|---|
| **SMS & Email Scanner** | Logistic Regression + TF-IDF ($10\text{k}$ $1\text{–}2$ n-grams) + Intent Guard | $97.55\%$ | $97.43\%$ | $97.53\%$ | $99.71\%$ | $0.42\text{ ms}$ |
| **URL Threat Inspector** | Random Forest ($100$ trees, $27$ debiased lexical features) + Authority Invariant | $92.40\%$ | $98.99\%$ | $93.74\%$ | $98.51\%$ | $1.92\text{ ms}$ |
| **Explainable AI (XAI)** | `shap.TreeExplainer` (URL) & `LimeTextExplainer` + Linear Weights (Text) | — | — | — | — | $34.2\text{–}78.5\text{ ms}$ |
| **Adversarial Benchmark** | $14$ real-world attacks + false-positive edge cases | **$100\%$ ($14/14$)** | **$100\%$** | **$100\%$** | — | $< 2.5\text{ ms}$ |

### Highlights
* **Zero External Network Dependencies:** Purely lexical URL parsing (Shannon entropy, brand impersonation, abused TLDs, consonant ratio, shorteners, `www.` normalization) and local NLP TF-IDF inference.
* **Dataset Debiasing:** Eliminated PhiUSIIL collection bias (`is_https`, `path_length`, `path_depth`, `num_slashes`), raising real-world phishing detection from $0\%$ to $100\%$.
* **False-Positive Calibration:** Combines ML probabilities with Verified Domain Authority checks (preventing false alarms on root domains like `https://www.google.com`) and an Actionable Threat Intent Analyzer (preventing false alarms on benign urgent messages like `"URGENT!! I need help with my homework"`).

---

## Repository Structure

```text
PhisDetect/
├── backend/
│   ├── app/                  # FastAPI server, Pydantic schemas, routes, test_api.py
│   ├── data/
│   │   ├── raw/              # SMSSpamCollection, Phishing_Email.csv.zip, PhiUSIIL*.csv.zip
│   │   └── processed/        # sms_cleaned.csv, url_cleaned.csv, url_augmented.csv, email_cleaned.csv.zip
│   ├── models/               # Pre-trained .pkl artifacts (ready for immediate API inference)
│   ├── src/
│   │   ├── data_prep/        # Cleaning, EDA, and URL data augmentation scripts
│   │   ├── features/         # 27-feature URL extractor & TF-IDF / Threat Intent analyzer
│   │   ├── train/            # Training & Step 3 debiased retraining scripts
│   │   ├── explain/          # SHAP (TreeExplainer) & LIME (TextExplainer) modules
│   │   └── test_model.py     # Interactive CLI testing tool
│   └── requirements.txt
├── frontend/                 # React 19 + Vite dark cybersecurity dashboard
├── notebooks/
│   ├── Model_Evaluation_and_Results.ipynb  # Complete evaluation notebook with embedded plots & tables
│   └── figures/              # High-DPI charts (confusion matrices, ROC/PR, SHAP, benchmarks)
├── docs/
│   ├── PhisDetect_Mini_Project_Report_Team Red.docx # Full Bennett University CSET312 report
│   ├── 1 - 9 *.md            # Phase-by-phase technical & evaluation reports
│   └── images/               # Architecture, UML, UI mockups, and ML result figures
├── run_backend.py            # Convenience launcher for FastAPI backend
└── README.md
```

---

## Quick Start

### 1. Backend Setup (FastAPI + ML/XAI)
```bash
cd backend
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
cd ..
python run_backend.py
```
The API server starts at `http://127.0.0.1:8000` with interactive Swagger documentation at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup (React 19 + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

### 3. Run Automated API Tests or Interactive CLI
```bash
# Run all 8 FastAPI endpoint tests
python backend/app/test_api.py

# Run interactive terminal analyzer (SMS/Email + URL + SHAP/LIME)
python backend/src/test_model.py
```

### 4. Extracting Compressed Datasets (Optional — Only for Retraining)
Pre-trained `.pkl` models are already included in `backend/models/`, so inference works immediately. If you wish to re-run preprocessing or retraining from scratch, unzip the three large email/PhiUSIIL archives:
- `backend/data/raw/Phishing_Email.csv.zip` $\rightarrow$ `backend/data/raw/Phishing_Email.csv`
- `backend/data/raw/PhiUSIIL_Phishing_URL_Dataset.csv.zip` $\rightarrow$ `backend/data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`
- `backend/data/processed/email_cleaned.csv.zip` $\rightarrow$ `backend/data/processed/email_cleaned.csv`

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Model readiness status & loaded metadata |
| `POST` | `/api/predict/url` | Fast URL classification & 11 lexical diagnostics |
| `POST` | `/api/predict/text` | Fast SMS/Email classification & Threat Intent flags |
| `POST` | `/api/explain/url` | Exact SHAP `TreeExplainer` feature attributions |
| `POST` | `/api/explain/text` | LIME perturbation weights + linear token impacts |

---

## Evaluation Notebook & Reports
* **Jupyter Evaluation Notebook:** [notebooks/Model_Evaluation_and_Results.ipynb](notebooks/Model_Evaluation_and_Results.ipynb)
* **Formal Mini-Project Report (Word):** [docs/PhisDetect_Mini_Project_Report_Team Red.docx](docs/PhisDetect_Mini_Project_Report_Team%20Red.docx)
* **Test Examples & Scenarios:** [docs/7 - Best_Test_Examples_and_Scenarios.md](docs/7%20-%20Best_Test_Examples_and_Scenarios.md)
