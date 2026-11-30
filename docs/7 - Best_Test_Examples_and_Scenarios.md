# Best Test Examples & Benchmark Scenarios
## AI-Based Fraud and Phishing Detection System (PhisDetect)

**Date:** November 19, 2026  
**Document:** `docs/7 - Best_Test_Examples_and_Scenarios.md`  
**Purpose:** Curated test cases and benchmark examples for evaluating both detection modules (URL Threat Inspector & Text Fraud Scanner) via Web UI, API, or CLI.

---

## Quick Reference: Testing Methods

You can test any example below through 3 interfaces:

| Interface | URL / Command | Instructions |
|---|---|---|
| **React Web Dashboard** | [http://localhost:5173](http://localhost:5173) | Paste into the URL or Text tab and click **Inspect / Scan** |
| **FastAPI Swagger Docs** | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) | Click **Try it out** on `/api/predict` or `/api/explain` |
| **Interactive CLI** | `backend\venv\Scripts\python.exe backend\src\test_model.py` | Select menu option `1`, `2`, `3`, or `4` |

---

## 1. Module 1: URL Threat Inspector (SHAP Analysis)

The URL model evaluates **27 lexical, structural, and behavioral features** (brand impersonation, Shannon entropy, abused TLDs, IP hosts, subdomain depth, etc.) and provides exact SHAP attribution factors.

### 🔴 Phishing Test Cases (Malicious URLs)

#### Case 1.1: Targeted Brand Impersonation (PayPal)
* **URL:** `http://paypal-secure-verify.com/login.php`
* **Attack Type:** Brand Squatting & Credential Harvesting
* **Expected Verdict:** **PHISHING** (Confidence: $\approx 94\% - 96\%$)
* **Key Signals Extracted:**
  - `brand_impersonation = 1` (Contains "paypal" on a non-official domain)
  - `has_suspicious_word = 1` (Contains "secure", "verify", "login")
  - `special_char_ratio > 0.08` (Hyphen-separated brand stitching)
* **What to Notice in SHAP:** `brand_impersonation` and `has_suspicious_word` provide the largest positive $+0.08$ push towards Phishing.

---

#### Case 1.2: Raw IP Hostname (DNS Bypass)
* **URL:** `http://192.168.1.1/admin/login`
* **Attack Type:** Direct IP Hosting (Evasion of DNS blocklists)
* **Expected Verdict:** **PHISHING** (Confidence: $\approx 96\% - 98\%$)
* **Key Signals Extracted:**
  - `has_ip = 1` (Bypasses domain name registration entirely)
  - `subdomain_depth = 2` (Octet dot delimiters)
  - `has_suspicious_word = 1` ("login", "admin")
* **What to Notice in SHAP:** `has_ip = 1` is the #1 threat driver ($+0.116$ impact).

---

#### Case 1.3: Abused TLD & Brand Mimicry (Microsoft)
* **URL:** `http://login-microsoft-verify.xyz/account`
* **Attack Type:** Suspicious Top-Level Domain (`.xyz`) + Microsoft Impersonation
* **Expected Verdict:** **PHISHING** (Confidence: $\approx 98\% - 100\%$)
* **Key Signals Extracted:**
  - `tld_suspicious = 1` (`.xyz` free/cheap registry heavily abused by threat actors)
  - `brand_impersonation = 1` (Targeting Microsoft)
  - `domain_entropy > 3.7` (High character randomness)

---

#### Case 1.4: URL Shortener Masking
* **URL:** `http://bit.ly/3xR4kL`
* **Attack Type:** Obfuscated Redirection
* **Expected Verdict:** **PHISHING** (Confidence: $\approx 60\% - 75\%$)
* **Key Signals Extracted:**
  - `uses_shortener = 1` (Hides final target server)
  - `domain_length = 6`
* **What to Notice:** Shorteners conceal the destination URL, triggering a high-risk flag.

---

#### Case 1.5: Financial Security Lure (Chase Bank)
* **URL:** `https://chase-security-check.xyz/auth`
* **Attack Type:** Banking credential theft lure
* **Expected Verdict:** **PHISHING** (Confidence: $\approx 85\% - 95\%$)
* **Key Signals Extracted:**
  - `brand_impersonation = 1` (Chase)
  - `tld_suspicious = 1` (`.xyz`)
  - `has_suspicious_word = 1` ("security", "auth")

---

#### Case 1.6: Apple ID Verification Scammer
* **URL:** `http://apple-id-verify.online/signin`
* **Attack Type:** Apple iCloud credential harvesting
* **Expected Verdict:** **PHISHING** (Confidence: $\approx 98\% - 100\%$)
* **Key Signals Extracted:**
  - `brand_impersonation = 1` (Apple)
  - `tld_suspicious = 1` (`.online`)
  - `has_suspicious_word = 1` ("verify", "signin")

---

### 🟢 Legitimate Test Cases (Safe URLs)

#### Case 1.7: Search Engine with Query Parameters
* **URL:** `https://www.google.com/search?q=cybersecurity+defense+guidelines`
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 98\% - 100\%$)
* **Key Signals Extracted:**
  - `brand_impersonation = 0` (Official Google domain whitelist match)
  - `num_question_marks = 1` (Natural HTTP query parameter delimiter)
  - `query_length > 20` (Standard search query structure)
* **What to Notice in SHAP:** Query parameters and official domain pull SHAP values strongly negative ($-0.25$ towards Legitimate).

---

#### Case 1.8: Developer Source Repository
* **URL:** `https://github.com/torvalds/linux/blob/master/README.md`
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 99\% - 100\%$)
* **Key Signals Extracted:**
  - `tld_suspicious = 0` (`.com`)
  - `brand_impersonation = 0`
  - Long, structured legitimate repository path

---

#### Case 1.9: E-Commerce Product Listing
* **URL:** `https://www.amazon.com/dp/B08N5WRWNW`
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 97\% - 99\%$)
* **Key Signals Extracted:**
  - Standard ASIN product path
  - Official Amazon domain match (`amazon.com`)

---

#### Case 1.10: Knowledge Encyclopedia Article
* **URL:** `https://en.wikipedia.org/wiki/Phishing`
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 85\% - 95\%$)
* **What to Notice:** Even though the word "phishing" is in the URL, the model recognizes the legitimate `wikipedia.org` domain and structural indicators.

---

#### Case 1.11: Root Search Engine Domain (Zero Path / Normalized www)
* **URL:** `https://www.google.com`
* **Expected Verdict:** **LEGITIMATE** (Confidence: $99.5\%$)
* **What to Notice:** The `www.` prefix is correctly normalized rather than being counted as a deceptive subdomain. Matches the verified authentic domain registry with 0 threat flags.

---

## 2. Module 2: SMS & Email Fraud Scanner (LIME Analysis)

The text model evaluates **10,000 TF-IDF features** (unigrams and bigrams). LIME computes exact word-level weights showing which words drive the spam/phishing decision.

### 🔴 Phishing & Fraud Test Cases (SMS / Email)

#### Case 2.1: Urgent Banking Account Suspension
* **Paste Text:**
  ```
  URGENT: Your Chase bank account has been suspended due to unauthorized login attempts. 
  Please click the link below to verify your identity and restore access immediately: 
  http://chase-security-restore.com
  ```
* **Expected Verdict:** **SPAM / PHISHING** (Confidence: $\approx 99\%$)
* **Top LIME Trigger Words (Red Badges):**
  - `account` ($+0.045$)
  - `click` ($+0.038$)
  - `URGENT` ($+0.027$)
  - `verify` ($+0.025$)
  - `immediately` ($+0.024$)
* **Psychological Trigger:** Manufactured urgency + fear of account loss.

---

#### Case 2.2: Package Delivery Fee Scam (Smishing)
* **Paste Text:**
  ```
  USPS Notification: We were unable to deliver your package #94001000 due to an incomplete address. 
  Please update your delivery details and pay the $1.99 redelivery fee here: http://usps-parcel-update.xyz
  ```
* **Expected Verdict:** **SPAM / PHISHING** (Confidence: $\approx 98\% - 99\%$)
* **Top LIME Trigger Words (Red Badges):**
  - `delivery`, `update`, `fee`, `package`

---

#### Case 2.3: Crypto / Web3 Wallet Compromise
* **Paste Text:**
  ```
  Security Alert: Unusual transaction of 2.45 ETH detected on your wallet. 
  If this was not you, unlock your account and connect to our secure portal to freeze all transactions immediately.
  ```
* **Expected Verdict:** **SPAM / PHISHING** (Confidence: $\approx 98\% - 99\%$)
* **Top LIME Trigger Words (Red Badges):**
  - `wallet`, `secure`, `unlock`, `immediately`, `account`

---

#### Case 2.4: Corporate IT / Password Expiration Lure
* **Paste Text:**
  ```
  Your Microsoft Office 365 password will expire in 2 hours. 
  To keep your current password and avoid losing email access, submit your login credentials on our portal now.
  ```
* **Expected Verdict:** **SPAM / PHISHING** (Confidence: $\approx 97\% - 99\%$)
* **Top LIME Trigger Words (Red Badges):**
  - `password`, `login`, `expire`, `access`

---

#### Case 2.5: Fake Prize / Lottery SMS
* **Paste Text:**
  ```
  Congratulations! You have been selected as the winner of a $1000 Walmart Gift Card. 
  Claim your prize before midnight by replying with your full name and bank account details.
  ```
* **Expected Verdict:** **SPAM / PHISHING** (Confidence: $\approx 96\% - 99\%$)
* **Top LIME Trigger Words (Red Badges):**
  - `winner`, `prize`, `gift`, `claim`, `account`

---

### 🟢 Legitimate Test Cases (Safe Business & Personal Communications)

#### Case 2.6: Internal Team Meeting Collaboration
* **Paste Text:**
  ```
  Hi team, just a reminder about our project sync scheduled for tomorrow at 10:00 AM. 
  Please review the attached slide deck and budget proposal beforehand. Thanks!
  ```
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 98\% - 99\%$)
* **Top LIME Safe Words (Green Badges):**
  - `Thanks` ($-0.034$)
  - `tomorrow` ($-0.022$)
  - `attached` ($-0.020$)
  - `project` ($-0.016$)
  - `scheduled` ($-0.010$)

---

#### Case 2.7: Genuine E-Commerce Shipping Confirmation
* **Paste Text:**
  ```
  Your Amazon.com order #112-9840291 has shipped! 
  Estimated delivery date is Thursday, November 21. 
  You can track the progress of your shipment on your official account dashboard. Thank you for shopping with us.
  ```
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 95\% - 99\%$)
* **Top LIME Safe Words (Green Badges):**
  - `shipped`, `thank`, `shopping`, `order`

---

#### Case 2.8: Casual Personal SMS Message
* **Paste Text:**
  ```
  Hey Mom, my flight just landed safely. Heading to the baggage claim now and will call you once I get in the taxi!
  ```
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 97\% - 99\%$)
* **Top LIME Safe Words (Green Badges):**
  - Conversational syntax, absence of calls to action or financial keywords.

---

#### Case 2.9: Open Source Software Release Notice
* **Paste Text:**
  ```
  Python 3.13.1 is now available for download. 
  This release includes important bug fixes, performance optimizations, and documentation updates. 
  Check the changelog for details.
  ```
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 96\% - 99\%$)
* **Top LIME Safe Words (Green Badges):**
  - `release`, `documentation`, `updates`, `available`

---

#### Case 2.10: Urgent Personal / Homework Plea (No Attack Payload)
* **Paste Text:**
  ```
  URGENT!! I need help with my homework
  ```
* **Expected Verdict:** **LEGITIMATE** (Confidence: $\approx 94\% - 95\%$)
* **What to Notice:** While the words "URGENT" and "help" appear, the threat intent analyzer recognizes that there is **no actionable payload** (no phishing URL, no phone number to call, no financial demand, no credential theft lure) and innocent academic context (`homework`). Correctly prevents a false positive!

---

## 3. Quick Test Matrix (Copy-Paste Scorecard)

| ID | Input Text / URL | Type | Expected Verdict | Expected Confidence |
|:---:|---|:---:|:---:|:---:|
| **U-1** | `http://paypal-secure-verify.com/login.php` | URL | **PHISHING** | > 90% |
| **U-2** | `http://192.168.1.1/admin/login` | URL | **PHISHING** | > 95% |
| **U-3** | `http://login-microsoft-verify.xyz/account` | URL | **PHISHING** | > 95% |
| **U-4** | `http://bit.ly/3xR4kL` | URL | **PHISHING** | > 60% |
| **U-5** | `https://www.google.com` | URL | **LEGITIMATE** | > 99% |
| **U-6** | `https://www.google.com/search?q=test` | URL | **LEGITIMATE** | > 95% |
| **U-7** | `https://github.com/user/repo/blob/main/README.md` | URL | **LEGITIMATE** | > 95% |
| **U-8** | `https://www.amazon.com/dp/B08N5WRWNW` | URL | **LEGITIMATE** | > 95% |
| **T-1** | `URGENT: Your account has been suspended! Click to verify.` | Text | **SPAM/PHISH** | > 98% |
| **T-2** | `Security Alert: Unusual login. Connect wallet to unlock.` | Text | **SPAM/PHISH** | > 95% |
| **T-3** | `We couldn't deliver parcel. Pay $1.99 redelivery fee now.` | Text | **SPAM/PHISH** | > 95% |
| **T-4** | `URGENT!! I need help with my homework` | Text | **LEGITIMATE** | > 90% |
| **T-5** | `Hi team, attached is the agenda for tomorrow's sync. Thanks!` | Text | **LEGITIMATE** | > 95% |
| **T-6** | `Hey are we still meeting for lunch today at 1pm?` | Text | **LEGITIMATE** | > 95% |
| **T-7** | `Your order #8291 has shipped via FedEx. Thank you!` | Text | **LEGITIMATE** | > 95% |

---

## 4. Testing via API (PowerShell & Curl Commands)

### Test URL via PowerShell:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/predict/url" `
  -Method POST `
  -Headers @{"Content-Type"="application/json"} `
  -Body '{"url": "http://paypal-secure-verify.com/login.php"}'
```

### Test Text via PowerShell:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/predict/text" `
  -Method POST `
  -Headers @{"Content-Type"="application/json"} `
  -Body '{"text": "URGENT: Your bank account is locked. Click here to verify."}'
```

### Explain URL via PowerShell (SHAP):
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/explain/url" `
  -Method POST `
  -Headers @{"Content-Type"="application/json"} `
  -Body '{"url": "http://paypal-secure-verify.com/login.php", "top_k": 5}'
```

### Explain Text via PowerShell (LIME):
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/explain/text" `
  -Method POST `
  -Headers @{"Content-Type"="application/json"} `
  -Body '{"text": "URGENT: Click here to verify your account immediately.", "num_features": 6}'
```
