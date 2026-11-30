# API & Frontend Integration Report
## AI-Based Fraud and Phishing Detection System

**Date:** November 19, 2026  
**Author:** PhisDetect Team  
**Pipeline Stages:** Phase 7 (REST API) & Phase 8 (React Frontend)

---

## 1. System Architecture Overview

```mermaid
flowchart TD
    subgraph Client["Frontend Layer (React 19 + Vite)"]
        UI["PhisDetect Cyber Dashboard<br/>(Port 5173)"]
        Tab1["Tab 1: URL Threat Inspector (SHAP)"]
        Tab2["Tab 2: SMS & Email Scanner (LIME)"]
        Tab3["Tab 3: System Specs & Metrics"]
        UI --> Tab1
        UI --> Tab2
        UI --> Tab3
    end

    subgraph API["Backend API Layer (FastAPI + Uvicorn)"]
        Gate["CORS & Lifespan Service<br/>(Port 8000)"]
        H["GET /api/health"]
        P1["POST /api/predict/url"]
        P2["POST /api/predict/text"]
        E1["POST /api/explain/url"]
        E2["POST /api/explain/text"]
        Gate --> H
        Gate --> P1
        Gate --> P2
        Gate --> E1
        Gate --> E2
    end

    subgraph Models["ML & XAI Engine"]
        RF["Random Forest (27 Features)<br/>url_model.pkl"]
        LR["Logistic Regression (TF-IDF)<br/>text_model.pkl"]
        SHAP["SHAP TreeExplainer"]
        LIME["LIME TextExplainer"]
    end

    Tab1 -->|JSON Request| P1
    Tab1 -->|JSON Request| E1
    Tab2 -->|JSON Request| P2
    Tab2 -->|JSON Request| E2

    P1 --> RF
    E1 --> SHAP
    P2 --> LR
    E2 --> LIME
```

---

## 2. Phase 7 — REST API Implementation (FastAPI)

The backend service is located in `backend/app/` and built with FastAPI. It handles model loading once on server startup via lifespan events and provides sub-millisecond predictions.

### 2.1 API Endpoint Reference

| Method | Endpoint | Description | Request Body | Response Model |
|:---:|---|---|---|---|
| `GET` | `/` | Root endpoint & metadata | None | API Info & Documentation link |
| `GET` | `/api/health` | Health & model readiness status | None | `HealthResponse` |
| `POST` | `/api/predict/url` | Fast URL phishing classification | `URLPredictRequest` | `URLPredictResponse` |
| `POST` | `/api/predict/text` | Fast SMS/Email spam classification | `TextPredictRequest` | `TextPredictResponse` |
| `POST` | `/api/explain/url` | URL explainability via SHAP | `URLExplainRequest` | `URLExplainResponse` |
| `POST` | `/api/explain/text` | Text explainability via LIME | `TextExplainRequest` | `TextExplainResponse` |

---

### 2.2 Schemas & Data Contracts (`backend/app/schemas.py`)

#### URL Predict Request & Response:
```json
// Request POST /api/predict/url
{
  "url": "http://paypal-secure-verify.com/login.php"
}

// Response
{
  "url": "http://paypal-secure-verify.com/login.php",
  "prediction": "PHISHING",
  "is_phishing": true,
  "confidence": 94.8,
  "probabilities": {
    "legitimate": 5.2,
    "phishing": 94.8
  },
  "key_features": {
    "url_length": 41,
    "domain_length": 24,
    "domain_entropy": 3.584,
    "brand_impersonation": true,
    "has_suspicious_word": true,
    "tld_suspicious": false,
    "has_ip": false,
    "uses_shortener": false,
    "num_subdomains": 0,
    "num_digits": 0
  }
}
```

#### URL Explain Response (SHAP):
```json
// Response POST /api/explain/url
{
  "url": "http://paypal-secure-verify.com/login.php",
  "prediction": "PHISHING",
  "is_phishing": true,
  "confidence": 94.8,
  "base_value": 0.5,
  "top_features": [
    {
      "feature": "brand_impersonation",
      "value": 1,
      "shap_value": 0.0833,
      "direction": "Phishing",
      "description": "Targeted Brand Mimicry (Non-official domain uses a trusted brand name)"
    },
    {
      "feature": "has_suspicious_word",
      "value": 1,
      "shap_value": 0.0653,
      "direction": "Phishing",
      "description": "Presence of Phishing Trigger Keywords (login, verify, secure, account, update)"
    }
  ]
}
```

---

### 2.3 Verification & Integration Testing (`test_api.py`)

All endpoints were tested using an automated test runner:
- `[PASS]` Root Endpoint (`GET /`)
- `[PASS]` Health Check (`GET /api/health` -> Models verified)
- `[PASS]` Phishing URL Prediction (`http://paypal-secure-verify.com/login.php` -> PHISHING 94.8%)
- `[PASS]` Legitimate URL Prediction (`https://www.google.com/search?q=cybersecurity` -> LEGITIMATE 99.0%)
- `[PASS]` SHAP URL Attribution (`has_ip=1`, `domain_entropy` -> Phishing)
- `[PASS]` Phishing Text Prediction (`account suspended lure` -> SPAM / PHISHING 99.7%)
- `[PASS]` Legitimate Text Prediction (`meeting invitation` -> LEGITIMATE 98.5%)
- `[PASS]` LIME Text Attribution (`account`, `funds`, `URGENT`, `immediately` highlighted)

**Result: 8/8 Tests Passed (100% Success).**

---

## 3. Phase 8 — React Frontend Implementation

The frontend is built using **React 19 + Vite** inside the `frontend/` directory with a modern cybersecurity theme.

### 3.1 Features & UI Components

1. **Header & Status Monitor**:
   - Displays real-time FastAPI connection state (`FastAPI Backend Online` pill).
   - Polled on application load.

2. **Tab 1 — URL Threat Inspector**:
   - URL input with real-time scan and explain button.
   - Quick-load test presets: `PayPal Spoof`, `IP Host Login`, `Shortened Link`, `Google Search`, `GitHub Repo`.
   - Verdict Banner: Color-coded `PHISHING` (Red) or `LEGITIMATE` (Green) with confidence score.
   - Probability Meter Bar: Visual distribution of $P(\text{Phishing})$ vs $P(\text{Legitimate})$.
   - Extracted Structural Signatures Grid: Displays entropy, brand mimicry, suspicious TLD, and raw IP flags.
   - **Interactive SHAP Waterfall Section**: Lists the top features contributing to the decision with direction indicators and plain-English security explanations.

3. **Tab 2 — SMS & Email Scanner**:
   - Large text area for pasting messages or email bodies.
   - Quick-load presets: `Account Locked Lure`, `Crypto Wallet Scam`, `Corporate Meeting`, `Delivery Notification`.
   - Token Preprocessing Preview: Shows the normalized NLP tokens.
   - **Interactive LIME Attribution Cloud**: Color-coded word chips with red badges for threat lures (`URGENT`, `click`, `verify`, `account`) and green badges for safe context words.

4. **Tab 3 — Architecture & Specs**:
   - Live interactive specification table detailing model algorithms, datasets, accuracy, F1-scores, and ROC-AUC.
   - Highlights the 3-step debiasing process.

---

## 4. How to Run the Full Stack Application

### 1. Start the FastAPI Backend
```powershell
# Option A (Recommended - Dedicated Starter Script):
backend\venv\Scripts\python.exe run_backend.py

# Option B (Direct Uvicorn with --app-dir flag):
backend\venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```
- API Root: `http://127.0.0.1:8000`
- Interactive OpenAPI Docs (Swagger): `http://127.0.0.1:8000/docs`
- ReDoc Documentation: `http://127.0.0.1:8000/redoc`

### 2. Start the React Frontend
```powershell
# In a separate terminal, from the frontend directory:
cd frontend
npm run dev
```
- Web Application UI: `http://localhost:5173`

---

## 5. Deliverables Summary

| Artifact | Location | Purpose |
|---|---|---|
| FastAPI Application | `backend/app/main.py` | API server entrypoint with CORS & Lifespan |
| API Configuration | `backend/app/config.py` | Environment constants & CORS origins |
| Data Schemas | `backend/app/schemas.py` | Pydantic request & response validation |
| ML Services Layer | `backend/app/services.py` | High-performance inference & explainer caching |
| API Route Modules | `backend/app/routes/` | Modular `/health`, `/predict`, `/explain` endpoints |
| Endpoint Test Suite | `backend/app/test_api.py` | End-to-end integration verification |
| React Application | `frontend/src/App.jsx` | Full-featured cybersecurity dashboard |
| UI Stylesheet | `frontend/src/index.css` | High-contrast cyber-themed design |
| Vite Configuration | `frontend/vite.config.js` | Dev server with backend proxy integration |
| Integration Report | `docs/6 - API_and_Frontend_Integration_Report.md` | Comprehensive Phase 7 & 8 documentation |
