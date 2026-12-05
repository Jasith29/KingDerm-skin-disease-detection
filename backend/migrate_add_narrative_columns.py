"""
migrate_add_narrative_columns.py
───────────────────────────────────
One-time migration: adds `ai_explanation` and `ai_precautions` columns to
the existing `predictions` table. These store the LLM-generated text
ONCE (at prediction time), so downloading a report repeatedly never
re-calls the AI model — saving your free-tier quota.

Run with:
    python migrate_add_narrative_columns.py

Safe to re-run — checks if each column already exists first.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path when script is executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text
from backend.database import engine

COLUMNS_TO_ADD = ["ai_explanation", "ai_precautions"]

with engine.connect() as conn:
    for col in COLUMNS_TO_ADD:
        result = conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name='predictions' AND column_name=:col
        """), {"col": col})
        if result.first():
            print(f"[INFO] Column '{col}' already exists. Skipping.")
        else:
            conn.execute(text(f"ALTER TABLE predictions ADD COLUMN {col} TEXT"))
            conn.commit()
            print(f"[OK] Added '{col}' column to predictions table.")
