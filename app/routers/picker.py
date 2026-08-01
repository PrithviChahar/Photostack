from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import RedirectResponse

from app.db import get_db
from app.google import GoogleAuthError, create_session, delete_session, get_access_token, get_session
from app.ingest_google import PickerNotReady, import_session

router = APIRouter(prefix="/picker", tags=["picker"])


def _token(db):
    try:
        return get_access_token(db)
    except GoogleAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc))


def _picker_error(exc: GoogleAuthError) -> HTTPException:
    return HTTPException(status_code=502, detail=str(exc))


@router.post("/sessions")
def new_session(db=Depends(get_db)):
    token = _token(db)
    try:
        session = create_session(token)
    except GoogleAuthError as exc:
        raise _picker_error(exc)
    return {
        "session_id": session["id"],
        "picker_uri": session["pickerUri"],
        "media_items_set": session.get("mediaItemsSet", False),
        "expire_time": session.get("expireTime"),
    }


@router.get("/sessions/{session_id}/pick")
def open_picker(session_id: str, db=Depends(get_db)):
    """Redirect the browser straight to the Google picker UI.

    The pickerUri is very long and easy to truncate when copy-pasting, so
    this short URL is the reliable way to open it.
    """
    token = _token(db)
    try:
        session = get_session(token, session_id)
    except GoogleAuthError as exc:
        raise _picker_error(exc)
    picker_uri = session.get("pickerUri")
    if not picker_uri:
        raise HTTPException(
            status_code=409,
            detail="session has no picker URI (picking already finished?)",
        )
    return RedirectResponse(picker_uri, status_code=302)


@router.get("/sessions/{session_id}")
def poll_session(session_id: str, db=Depends(get_db)):
    token = _token(db)
    try:
        session = get_session(token, session_id)
    except GoogleAuthError as exc:
        raise _picker_error(exc)
    polling = session.get("pollingConfig") or {}
    out = {
        "session_id": session["id"],
        "media_items_set": session.get("mediaItemsSet", False),
        "expire_time": session.get("expireTime"),
        "poll_interval_ms": _duration_ms(polling.get("pollInterval")),
        "timeout_in": polling.get("timeoutIn"),
    }
    return out


@router.delete("/sessions/{session_id}")
def close_session(session_id: str, db=Depends(get_db)):
    token = _token(db)
    try:
        delete_session(token, session_id)
    except GoogleAuthError as exc:
        raise _picker_error(exc)
    return {"ok": True}


@router.post("/sessions/{session_id}/import")
def import_picked(session_id: str, db=Depends(get_db)):
    try:
        counts = import_session(session_id, db=db)
    except PickerNotReady as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except GoogleAuthError as exc:
        raise _picker_error(exc)
    return counts


def _duration_ms(duration: str | None) -> int | None:
    """Parse protobuf durations like '3.5s' into milliseconds."""
    if not duration:
        return None
    try:
        return int(float(duration.rstrip("s")) * 1000)
    except ValueError:
        return None
