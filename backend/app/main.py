"""
main.py - FastAPI Application Entrypoint for PhisDetect.

Run with:
  backend/venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
"""

import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure backend/app and backend/src are importable
APP_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(APP_DIR)
SRC_DIR = os.path.join(BACKEND_DIR, 'src')

for p in [APP_DIR, BACKEND_DIR, SRC_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app.config import API_TITLE, API_DESCRIPTION, API_VERSION, CORS_ORIGINS
from app.services import service
from app.routes.health import router as health_router
from app.routes.predict import router as predict_router
from app.routes.explain import router as explain_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load machine learning models into memory on server startup."""
    print("=" * 60)
    print("  Starting PhisDetect API Server...")
    print("=" * 60)
    try:
        service.load_all()
        print("[OK] Models and explainers loaded successfully.")
    except Exception as e:
        print(f"[WARNING] Could not preload models: {e}")
    yield
    print("[Shutdown] Cleaning up API resources.")


# Create FastAPI instance
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules
app.include_router(health_router)
app.include_router(predict_router)
app.include_router(explain_router)


@app.get("/", tags=["System"])
def root():
    """Root entrypoint with API metadata and documentation links."""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "status": "online",
        "documentation": "/docs",
        "endpoints": {
            "health": "GET /api/health",
            "predict_url": "POST /api/predict/url",
            "predict_text": "POST /api/predict/text",
            "explain_url": "POST /api/explain/url",
            "explain_text": "POST /api/explain/text"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
