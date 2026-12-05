"""
test_connection.py
───────────────────
Run this file on its own, once, to confirm FastAPI/SQLAlchemy can actually
reach your Supabase database. It does NOT touch the ML model or the rest
of the app — it's just a connectivity check for Phase 2.

Run with:
    python test_connection.py
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path when script is executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sqlalchemy import text
from backend.database import engine

try:
    with engine.connect() as conn:
        result = conn.execute(text("SELECT version();"))
        version = result.scalar()
        print("[OK] Connected to Supabase Postgres successfully!")
        print(f"[INFO] Server version: {version}")
except Exception as e:
    print("[FAILED] Could not connect to the database.")
    print(f"[ERROR] {e}")
