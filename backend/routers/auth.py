"""
routers/auth.py
─────────────────
Registration and login endpoints.

POST /auth/register  — create a new user (validates duplicates, hashes password)
POST /auth/login     — verify credentials, issue a JWT access token
GET  /auth/me         — return the currently logged-in user (used by dashboard)

This file has ZERO knowledge of the ML model, GradCAM, or /predict —
it only deals with users and tokens.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import UserCreate, UserLogin, UserOut, Token
from backend.auth import verify_password, create_access_token, decode_access_token
from backend import crud

router = APIRouter(prefix="/auth", tags=["auth"])

# Used by FastAPI's auto-generated docs (Swagger "Authorize" button) and by
# get_current_user below to pull the token out of the Authorization header.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(user_in: UserCreate, db: Session = Depends(get_db)):
    """
    Register a new user.
    Pydantic (schemas.UserCreate) already checked: username not blank,
    password >= 8 chars, and password == confirm_password.
    Here we additionally check for duplicate username/email in the DB.
    """
    if crud.get_user_by_username(db, user_in.username):
        raise HTTPException(status_code=400, detail="Username already taken")

    if crud.get_user_by_email(db, user_in.email):
        raise HTTPException(status_code=400, detail="Email already registered")

    new_user = crud.create_user(db, user_in)
    return new_user


@router.post("/login", response_model=Token)
def login(credentials: UserLogin, db: Session = Depends(get_db)):
    """
    Log in with EITHER username or email (credentials.username_or_email),
    plus password. Returns a JWT access token on success.
    """
    user = crud.get_user_by_username_or_email(db, credentials.username_or_email)

    if not user or not verify_password(credentials.password, user.hashed_password):
        # Deliberately vague: don't reveal whether the username/email
        # existed or the password was wrong — avoids leaking which part
        # was incorrect to an attacker.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username/email or password",
        )

    access_token = create_access_token(data={"sub": user.username})
    return Token(access_token=access_token)


# ── Shared dependency: get the currently logged-in user from a JWT ───────
def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    """
    Decodes the JWT from the Authorization header, looks up the user,
    and returns it. Used by protected routes (e.g. /predict, dashboard)
    via: current_user = Depends(get_current_user)
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    payload = decode_access_token(token)
    if payload is None:
        raise credentials_exception

    username: str = payload.get("sub")
    if username is None:
        raise credentials_exception

    user = crud.get_user_by_username(db, username)
    if user is None:
        raise credentials_exception

    return user


@router.get("/me", response_model=UserOut)
def read_current_user(current_user=Depends(get_current_user)):
    """Handy endpoint for the frontend to check 'am I still logged in?'"""
    return current_user
