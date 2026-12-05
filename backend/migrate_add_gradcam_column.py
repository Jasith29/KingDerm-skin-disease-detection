"""
migrate_add_gradcam_column.py
───────────────────────────────
One-time migration: your `predictions` table already exists in Supabase
from an earlier phase, so SQLAlchemy's create_all() won't add the new
`gradcam_base64` column to it automatically (create_all only creates
brand-new tables, it never alters existing ones).

Run this ONCE:
    python migrate_add_gradcam_column.py

Safe to re-run — it checks if the column already exists first.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path when script is executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text
from backend.database import engine

with engine.connect() as conn:
    result = conn.execute(text("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name='predictions' AND column_name='gradcam_base64'
    """))
    if result.first():
        print("[INFO] Column 'gradcam_base64' already exists. Nothing to do.")
    else:
        conn.execute(text("ALTER TABLE predictions ADD COLUMN gradcam_base64 TEXT"))
        conn.commit()
        print("[OK] Added 'gradcam_base64' column to predictions table.")
