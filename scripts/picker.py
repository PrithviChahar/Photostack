"""Google Photos Picker CLI — headless counterpart of the /picker API.

Usage (from the photostack dir, with the server running or not):

    python -m scripts.picker login              # prints the consent URL to open
    python -m scripts.picker status             # authorized? token expiry?
    python -m scripts.picker create             # create session, print pickerUri
    python -m scripts.picker wait <session_id>  # poll until picking is done
    python -m scripts.picker import <session_id>
    python -m scripts.picker delete <session_id>
"""

import argparse
import sys
import time

from app.db import SessionLocal
from app.google import (
    GoogleAuthError,
    create_session,
    delete_session,
    get_access_token,
    get_session,
    is_configured,
    start_login,
)
from app.ingest_google import PickerNotReady, import_session

DEFAULT_WAIT_SECONDS = 600


def cmd_login(_args) -> int:
    db = SessionLocal()
    try:
        url = start_login(db)
    finally:
        db.close()
    print("Open this URL in your browser and grant access:")
    print(url)
    print("\nAfter the callback page says 'Authorized', run: python -m scripts.picker status")
    return 0


def cmd_status(_args) -> int:
    from app.models import GoogleToken

    db = SessionLocal()
    try:
        row = db.get(GoogleToken, 1)
        authorized = bool(row and row.access_token)
        print(f"configured: {is_configured()}")
        print(f"authorized: {authorized}")
        if row and row.expires_at:
            print(f"access token expires: {row.expires_at.isoformat()}")
    finally:
        db.close()
    return 0


def cmd_create(_args) -> int:
    db = SessionLocal()
    try:
        token = get_access_token(db)
        session = create_session(token)
    except GoogleAuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
    print(f"session_id: {session['id']}")
    print(f"picker_uri: {session['pickerUri']}")
    print("\nOpen the picker_uri in a browser, select photos, hit Done.")
    print("Then run: python -m scripts.picker wait <session_id>")
    return 0


def cmd_wait(args) -> int:
    db = SessionLocal()
    try:
        token = get_access_token(db)
        deadline = time.monotonic() + args.timeout
        interval = 2.0
        while time.monotonic() < deadline:
            session = get_session(token, args.session_id)
            if session.get("mediaItemsSet"):
                print("picking complete — ready to import")
                return 0
            polling = session.get("pollingConfig") or {}
            try:
                interval = float(polling.get("pollInterval", "2s").rstrip("s"))
            except ValueError:
                pass
            state = "waiting for user to pick photos..."
            print(state, flush=True)
            time.sleep(interval)
    except GoogleAuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
    print(f"timed out after {args.timeout}s — poll again with 'wait {args.session_id}'",
          file=sys.stderr)
    return 1


def cmd_import(args) -> int:
    db = SessionLocal()
    try:
        counts = import_session(args.session_id, db=db)
    except PickerNotReady as exc:
        print(f"not ready: {exc}", file=sys.stderr)
        return 1
    except GoogleAuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
    print("import summary:")
    for key, value in counts.items():
        print(f"  {key}: {value}")
    return 0


def cmd_delete(args) -> int:
    db = SessionLocal()
    try:
        token = get_access_token(db)
        delete_session(token, args.session_id)
    except GoogleAuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        db.close()
    print("session deleted")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Google Photos Picker CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("login", help="print the OAuth consent URL")
    sub.add_parser("status", help="show auth state")

    p = sub.add_parser("create", help="create a picker session")
    p = sub.add_parser("wait", help="poll a session until picking is done")
    p.add_argument("session_id")
    p.add_argument("--timeout", type=int, default=DEFAULT_WAIT_SECONDS)

    p = sub.add_parser("import", help="download + ingest picked photos")
    p.add_argument("session_id")

    p = sub.add_parser("delete", help="delete a picker session")
    p.add_argument("session_id")

    args = parser.parse_args()
    return {
        "login": cmd_login,
        "status": cmd_status,
        "create": cmd_create,
        "wait": cmd_wait,
        "import": cmd_import,
        "delete": cmd_delete,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
