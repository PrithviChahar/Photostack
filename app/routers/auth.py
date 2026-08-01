from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse

from app.db import get_db
from app.google import (
    GoogleAuthError,
    clear_tokens,
    exchange_code,
    is_configured,
    start_login,
)
from app.models import GoogleToken, OAuthState

router = APIRouter(prefix="/auth/google", tags=["auth"])

_SUCCESS_HTML = """
<html><body style="font-family:sans-serif;text-align:center;padding-top:4rem">
<h2>Google Photos authorized</h2>
<p>You can close this tab. Create a picker session with <code>POST /picker/sessions</code>.</p>
</body></html>
"""

_FAILURE_HTML = """
<html><body style="font-family:sans-serif;text-align:center;padding-top:4rem">
<h2>Authorization failed</h2><p>{message}</p>
</body></html>
"""


@router.get("/login")
def login(db=Depends(get_db)):
    if not is_configured():
        raise HTTPException(
            status_code=503,
            detail="Google OAuth not configured — set GOOGLE_CLIENT_ID and "
                   "GOOGLE_CLIENT_SECRET in .env (see .env.example)",
        )
    url = start_login(db)
    return RedirectResponse(url, status_code=302)


@router.get("/callback")
def callback(
    code: str | None = Query(None),
    state: str | None = Query(None),
    error: str | None = Query(None),
    db=Depends(get_db),
):
    if error:
        return HTMLResponse(
            _FAILURE_HTML.format(message=f"Google returned: {error}"),
            status_code=400,
        )
    if not code or not state:
        raise HTTPException(status_code=400, detail="missing code or state")
    row = db.get(OAuthState, state)
    if row is None:
        raise HTTPException(status_code=400, detail="invalid state parameter")
    db.delete(row)
    db.commit()
    try:
        exchange_code(db, code, row.code_verifier)
    except GoogleAuthError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return HTMLResponse(_SUCCESS_HTML)


@router.get("/status")
def status(db=Depends(get_db)):
    row = db.get(GoogleToken, 1)
    return {
        "configured": is_configured(),
        "authorized": bool(row and row.access_token),
        "token_expires_at": row.expires_at if row else None,
        "scope": row.scope if row else None,
    }


@router.post("/logout")
def logout(db=Depends(get_db)):
    clear_tokens(db)
    return {"ok": True}
