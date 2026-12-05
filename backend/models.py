"""
models.py
──────────
SQLAlchemy ORM table definitions.

Two tables:
    User        — one row per registered person
    Prediction  — one row per saved skin-lesion prediction, linked to a User

Relationship: One User → Many Predictions (via user_id foreign key).

This file does NOT touch app.py, model.py, GradCAM, or the inference logic.
"""

from datetime import datetime, timezone

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship

from backend.database import Base


class User(Base):
    __tablename__ = "users"

    id              = Column(Integer, primary_key=True, index=True)
    username        = Column(String, unique=True, index=True, nullable=False)
    email           = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    created_at      = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # One User -> Many Predictions.
    # cascade="all, delete-orphan": if a user is ever deleted, their
    # predictions are cleaned up too instead of becoming orphaned rows.
    predictions = relationship(
        "Prediction",
        back_populates="user",
        cascade="all, delete-orphan",
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id              = Column(Integer, primary_key=True, index=True)
    user_id         = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)

    image_name      = Column(String, nullable=False)
    disease         = Column(String, nullable=False)       # short code, e.g. 'mel'
    full_name       = Column(String, nullable=False)       # e.g. 'Melanoma'
    confidence      = Column(Float, nullable=False)
    severity        = Column(String, nullable=False)       # 'High' / 'Medium' / 'Low' / 'Unknown'
    gradcam_base64  = Column(Text, nullable=True)           # stored so PDF reports can be regenerated later
    ai_explanation  = Column(Text, nullable=True)           # generated ONCE at prediction time, reused on every download
    ai_precautions  = Column(Text, nullable=True)
    prediction_time = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Many Predictions -> One User
    user = relationship("User", back_populates="predictions")