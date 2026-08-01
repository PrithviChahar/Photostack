"""Google Photos Picker integration: OAuth 2.0 and picker session lifecycle.

OAuth 2.0 (authorization code + PKCE, offline access):
    login_url()        -> Google consent page (user picks account, grants scope)
    exchange_code()    -> POST code to the token endpoint; stores tokens in DB
    get_access_token() -> returns a valid access token, refreshing if expired

Picker API (photospicker.googleapis.com/v1):
    create_session()   -> {id, pickerUri, ...}; user opens pickerUri to select
    get_session()      -> poll until mediaItemsSet is true
    delete_session()   -> cleanup (Google recommends deleting sessions)
    list_media_items() -> PickedMediaItem list (paginated, after completion)
    download_bytes()   -> fetch original bytes from an item's baseUrl (=d)

Tokens live in the google_token table (single row, id=1). Pending OAuth
login state (state -> PKCE code_verifier) lives in oauth_state.
"""

import base64
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

import requests
from sqlalchemy.orm import Session

from app.config import settings
from app.db import SessionLocal
from app.models import GoogleToken, OAuthState

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
PICKER_BASE = "https://photospicker.googleapis.com/v1"
SCOPE = "https://www.googleapis.com/auth/photospicker.mediaitems.readonly"
REFRESH_SKEW = timedelta(seconds=60)


class GoogleAuthError(Exception):
    """Raised for OAuth/token problems; routers map it to 401/502."""


def is_configured() -> bool:
    return bool(settings.google_client_id and settings.google_client_secret)


def new_pkce() -> tuple[str, str]:
    """Return (code_verifier, code_challenge) for the S256 PKCE method."""
    verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .rstrip(b"=")
        .decode()
    )
    return verifier, challenge


def start_login(db: Session) -> str:
    """Create an OAuthState row and return the consent URL to redirect to."""
    state = secrets.token_urlsafe(32)
    verifier, challenge = new_pkce()
    db.add(OAuthState(state=state, code_verifier=verifier))
    db.commit()
    params = {
        "client_id": settings.google_client_id,
        "redirect_uri": settings.google_redirect_uri,
        "response_type": "code",
        "scope": SCOPE,
        "access_type": "offline",  # issues a refresh token
        "prompt": "consent",  # forces re-consent so refresh token is re-issued
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    return f"{AUTH_URL}?{urlencode(params)}"


def exchange_code(db: Session, code: str, code_verifier: str) -> None:
    """Exchange the authorization code for tokens and store them (row id=1)."""
    resp = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "client_id": settings.google_client_id,
            "client_secret": settings.google_client_secret,
            "redirect_uri": settings.google_redirect_uri,
            "code_verifier": code_verifier,
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise GoogleAuthError(f"token exchange failed: {resp.status_code} {resp.text[:300]}")
    data = resp.json()
    row = db.get(GoogleToken, 1)
    if row is None:
        row = GoogleToken(id=1)
        db.add(row)
    row.access_token = data["access_token"]
    if data.get("refresh_token"):
        row.refresh_token = data["refresh_token"]
    row.expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=int(data.get("expires_in", 3600))
    )
    row.scope = data.get("scope")
    db.commit()


def get_access_token(db: Session | None = None) -> str:
    """Return a valid access token, refreshing it from the refresh token if
    close to expiry. Raises GoogleAuthError when not authorized."""
    own = db is None
    if own:
        db = SessionLocal()
    try:
        row = db.get(GoogleToken, 1)
        if row is None or not row.access_token:
            raise GoogleAuthError(
                "not authorized — open /auth/google/login in a browser first"
            )
        if row.expires_at and row.expires_at > datetime.now(timezone.utc) + REFRESH_SKEW:
            return row.access_token
        if not row.refresh_token:
            raise GoogleAuthError(
                "access token expired and no refresh token — re-authorize via /auth/google/login"
            )
        resp = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": row.refresh_token,
                "client_id": settings.google_client_id,
                "client_secret": settings.google_client_secret,
            },
            timeout=30,
        )
        if resp.status_code != 200:
            if "invalid_grant" in resp.text:
                row.access_token = None
                row.refresh_token = None
                db.commit()
                raise GoogleAuthError(
                    "Google tokens were revoked — re-authorize via /auth/google/login"
                )
            raise GoogleAuthError(
                f"token refresh failed: {resp.status_code} {resp.text[:300]}"
            )
        data = resp.json()
        row.access_token = data["access_token"]
        row.expires_at = datetime.now(timezone.utc) + timedelta(
            seconds=int(data.get("expires_in", 3600))
        )
        db.commit()
        return row.access_token
    finally:
        if own:
            db.close()


def clear_tokens(db: Session) -> None:
    row = db.get(GoogleToken, 1)
    if row is not None:
        row.access_token = None
        row.refresh_token = None
        db.commit()


def _picker_call(method: str, path: str, token: str, **kwargs) -> dict:
    """Call the Picker API with the bearer token; raise on non-2xx."""
    resp = requests.request(
        method,
        f"{PICKER_BASE}{path}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
        **kwargs,
    )
    if resp.status_code >= 400:
        raise GoogleAuthError(
            f"Google Picker API {method} {path} failed: "
            f"{resp.status_code} {resp.text[:300]}"
        )
    return resp.json() if resp.content else {}


def create_session(token: str, max_items: int | None = None) -> dict:
    body = {}
    if max_items:
        body["pickingConfig"] = {"maxItemCount": str(max_items)}
    return _picker_call("POST", "/sessions", token, json=body)


def get_session(token: str, session_id: str) -> dict:
    return _picker_call("GET", f"/sessions/{session_id}", token)


def delete_session(token: str, session_id: str) -> None:
    _picker_call("DELETE", f"/sessions/{session_id}", token)


def list_media_items(token: str, session_id: str) -> list[dict]:
    """All picked media items for a completed session (paginated, max 100/page)."""
    items = []
    page_token = None
    while True:
        params = {"sessionId": session_id, "pageSize": 100}
        if page_token:
            params["pageToken"] = page_token
        data = _picker_call("GET", "/mediaItems", token, params=params)
        items.extend(data.get("mediaItems", []))
        page_token = data.get("nextPageToken")
        if not page_token:
            return items


def download_bytes(base_url: str, token: str) -> bytes:
    """Download original bytes of a picked item.

    Picker baseUrls need the =d suffix (original, EXIF except location kept)
    AND an Authorization header; they expire ~60 minutes after the session.
    """
    resp = requests.get(
        f"{base_url}=d", headers={"Authorization": f"Bearer {token}"}, timeout=120
    )
    if resp.status_code != 200:
        raise GoogleAuthError(
            f"media download failed: {resp.status_code} {resp.text[:300]}"
        )
    return resp.content
