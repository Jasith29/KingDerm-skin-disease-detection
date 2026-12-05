"""
test_auth_app.py
─────────────────
TEMPORARY file — only for testing routers/auth.py in isolation.
Run with: uvicorn test_auth_app:app --reload --port 8001
Then open: http://127.0.0.1:8001/docs

Delete this file once Phase 8 wires the real auth router into app.py.
"""

from fastapi import FastAPI
from backend.routers.auth import router as auth_router

app = FastAPI(title="Auth test")
app.include_router(auth_router)
