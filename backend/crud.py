"""
crud.py
────────
All direct database read/write operations live here — routers (Phase 7+)
call these functions instead of touching SQLAlchemy sessions directly.
Keeping this separate makes routes thinner and logic reusable/testable.
"""

from sqlalchemy.orm import Session
from sqlalchemy import or_

from backend.models import User, Prediction
from backend.schemas import UserCreate
from backend.auth import hash_password


# ── User operations ───────────────────────────────────────────────────────
def get_user_by_username(db: Session, username: str) -> User | None:
    return db.query(User).filter(User.username == username).first()


def get_user_by_email(db: Session, email: str) -> User | None:
    return db.query(User).filter(User.email == email).first()


def get_user_by_username_or_email(db: Session, identifier: str) -> User | None:
    """Used at login, since the user can type either their username or email."""
    return db.query(User).filter(
        or_(User.username == identifier, User.email == identifier)
    ).first()


def create_user(db: Session, user_in: UserCreate) -> User:
    """
    Create a new user row. Duplicate-username/email checks happen in the
    router (Phase 7) BEFORE calling this, so this function assumes the
    data is already validated as unique.
    """
    db_user = User(
        username=user_in.username,
        email=user_in.email,
        hashed_password=hash_password(user_in.password),
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user


# ── Prediction operations ─────────────────────────────────────────────────
def create_prediction(
    db: Session,
    user_id: int,
    image_name: str,
    disease: str,
    full_name: str,
    confidence: float,
    severity: str,
    gradcam_base64: str | None = None,
    ai_explanation: str | None = None,
    ai_precautions: str | None = None,
) -> Prediction:
    """
    Save one prediction result, tied to the logged-in user.
    Called from /predict AFTER inference completes — never changes
    what /predict returns to the client.
    The AI explanation/precautions are generated ONCE here and reused
    on every future PDF download, instead of re-calling the LLM each time.
    """
    db_prediction = Prediction(
        user_id=user_id,
        image_name=image_name,
        disease=disease,
        full_name=full_name,
        confidence=confidence,
        severity=severity,
        gradcam_base64=gradcam_base64,
        ai_explanation=ai_explanation,
        ai_precautions=ai_precautions,
    )
    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)
    return db_prediction


def get_predictions_for_user(db: Session, user_id: int) -> list[Prediction]:
    """Newest first, for the dashboard history list."""
    return (
        db.query(Prediction)
        .filter(Prediction.user_id == user_id)
        .order_by(Prediction.prediction_time.desc())
        .all()
    )


def get_prediction_by_id(db: Session, prediction_id: int, user_id: int) -> Prediction | None:
    """
    Fetch one prediction for the PDF report endpoint.
    Filtered by user_id too, so a user can never generate a report for
    someone else's prediction just by guessing an id.
    """
    return (
        db.query(Prediction)
        .filter(Prediction.id == prediction_id, Prediction.user_id == user_id)
        .first()
    )