"""
schemas.py
───────────
Pydantic models — these define the "shape" of data going in and out of
the API. They are separate from models.py (SQLAlchemy) on purpose:
  - models.py    = what's stored in the database
  - schemas.py   = what the API accepts/returns over HTTP

This keeps us from ever accidentally sending `hashed_password` back to
a client, and lets us validate incoming data (e.g. password length)
before it ever touches the database.
"""

from datetime import datetime
from pydantic import BaseModel, EmailStr, field_validator


# ── Registration ─────────────────────────────────────────────────────────
class UserCreate(BaseModel):
    username: str
    email: EmailStr
    password: str
    confirm_password: str

    @field_validator("username")
    @classmethod
    def username_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Username is required")
        return v.strip()

    @field_validator("password")
    @classmethod
    def password_min_length(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters")
        return v

    @field_validator("confirm_password")
    @classmethod
    def passwords_match(cls, v: str, info) -> str:
        if "password" in info.data and v != info.data["password"]:
            raise ValueError("Passwords do not match")
        return v


# ── Login ─────────────────────────────────────────────────────────────────
class UserLogin(BaseModel):
    # Accepts EITHER a username or an email in this one field, as requested.
    username_or_email: str
    password: str


# ── User info returned to the client (never includes the password) ──────
class UserOut(BaseModel):
    id: int
    username: str
    email: str
    created_at: datetime

    model_config = {"from_attributes": True}  # allows .from_orm-style conversion


# ── JWT token response ───────────────────────────────────────────────────
class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ── Prediction history item returned to the dashboard ────────────────────
class PredictionOut(BaseModel):
    id: int
    image_name: str
    disease: str
    full_name: str
    confidence: float
    severity: str
    prediction_time: datetime

    model_config = {"from_attributes": True}


# ── Combined dashboard response ──────────────────────────────────────────
class DashboardOut(BaseModel):
    username: str
    email: str
    total_predictions: int
    predictions: list[PredictionOut]
