"""
init_db.py
───────────
Run this ONCE to create the `users` and `predictions` tables in your
Supabase database, based on the definitions in models.py.

Run with:
    python init_db.py

Safe to re-run: create_all() only creates tables that don't already exist,
it won't overwrite or drop existing data.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path when script is executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.database import Base, engine
import backend.models as models  # noqa: F401  (import needed so SQLAlchemy registers the tables)

print("[INFO] Creating tables in Supabase (if they don't already exist)...")
Base.metadata.create_all(bind=engine)
print("[OK] Tables ready: users, predictions")
