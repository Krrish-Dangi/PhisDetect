"""
run_backend.py - Standalone starter script for the PhisDetect FastAPI backend.

Usage:
  backend\\venv\\Scripts\\python.exe run_backend.py

Runs the server at http://127.0.0.1:8000 with interactive docs at http://127.0.0.1:8000/docs
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(BASE_DIR, 'backend')
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import uvicorn

if __name__ == '__main__':
    print("=" * 60)
    print("  Starting PhisDetect FastAPI Server...")
    print("  - API:  http://127.0.0.1:8000")
    print("  - Docs: http://127.0.0.1:8000/docs")
    print("=" * 60)
    uvicorn.run("app.main:app", app_dir=BACKEND_DIR, host="127.0.0.1", port=8000, reload=True)
