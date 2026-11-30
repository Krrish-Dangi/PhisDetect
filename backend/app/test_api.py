"""
test_api.py - Direct API endpoint verification testing.
Tests routes, request parsing, response schemas, and inference pipelines.
"""

import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(APP_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.schemas import (
    URLPredictRequest, TextPredictRequest,
    URLExplainRequest, TextExplainRequest
)
from app.routes.health import health_check
from app.routes.predict import predict_url_endpoint, predict_text_endpoint
from app.routes.explain import explain_url_endpoint, explain_text_endpoint
from app.main import root


def run_all_tests():
    print("=" * 65)
    print("  PHISDETECT FASTAPI ENDPOINTS VERIFICATION")
    print("=" * 65)

    # 1. Root
    print("\n[1] Testing Root Endpoint GET / ...")
    root_res = root()
    assert root_res["status"] == "online"
    print("    [PASS] Root:", root_res["name"], f"(v{root_res['version']})")

    # 2. Health
    print("\n[2] Testing Health Endpoint GET /api/health ...")
    health = health_check()
    assert health["status"] == "healthy"
    print("    [PASS] Status:", health["status"], "| Models:", health["models_loaded"])

    # 3. URL Predict (Phishing)
    print("\n[3] Testing POST /api/predict/url (Phishing) ...")
    req = URLPredictRequest(url="http://paypal-secure-verify.com/login.php")
    res = predict_url_endpoint(req)
    assert res["prediction"] == "PHISHING"
    assert res["is_phishing"] is True
    print(f"    [PASS] URL: {res['url']}")
    print(f"           Verdict: {res['prediction']} ({res['confidence']}%)")

    # 4. URL Predict (Legitimate)
    print("\n[4] Testing POST /api/predict/url (Legitimate) ...")
    req = URLPredictRequest(url="https://www.google.com/search?q=cybersecurity")
    res = predict_url_endpoint(req)
    assert res["prediction"] == "LEGITIMATE"
    assert res["is_phishing"] is False
    print(f"    [PASS] URL: {res['url']}")
    print(f"           Verdict: {res['prediction']} ({res['confidence']}%)")

    # 5. URL Explain (SHAP)
    print("\n[5] Testing POST /api/explain/url (SHAP Attribution) ...")
    req = URLExplainRequest(url="http://192.168.1.1/admin/login", top_k=4)
    res = explain_url_endpoint(req)
    assert len(res["top_features"]) == 4
    print(f"    [PASS] Verdict: {res['prediction']} (Base: {res['base_value']})")
    for f in res["top_features"]:
        print(f"           • {f['feature']} = {f['value']}: {f['shap_value']:+.4f} ({f['direction']})")

    # 6. Text Predict (Phishing/Spam)
    print("\n[6] Testing POST /api/predict/text (Phishing Lure) ...")
    req = TextPredictRequest(text="URGENT: Your bank account has been suspended! Click here to verify.")
    res = predict_text_endpoint(req)
    assert res["is_phishing"] is True
    print(f"    [PASS] Verdict: {res['prediction']} ({res['confidence']}%)")

    # 7. Text Predict (Legitimate)
    print("\n[7] Testing POST /api/predict/text (Legitimate Business) ...")
    req = TextPredictRequest(text="Hi Sarah, please review the attached budget proposal before tomorrow's meeting. Thanks!")
    res = predict_text_endpoint(req)
    assert res["is_phishing"] is False
    print(f"    [PASS] Verdict: {res['prediction']} ({res['confidence']}%)")

    # 8. Text Explain (LIME)
    print("\n[8] Testing POST /api/explain/text (LIME Attribution) ...")
    req = TextExplainRequest(text="URGENT: Verify your account immediately or your funds will be frozen.", num_features=4)
    res = explain_text_endpoint(req)
    assert len(res["lime_factors"]) > 0
    print(f"    [PASS] Verdict: {res['prediction']}")
    for factor in res["lime_factors"]:
        print(f"           • \"{factor['word']}\": {factor['weight']:+.4f} ({factor['direction']})")

    print("\n" + "=" * 65)
    print("  ALL 8 ENDPOINT TESTS COMPLETED SUCCESSFULLY (100% PASS)!")
    print("=" * 65)


if __name__ == '__main__':
    run_all_tests()
