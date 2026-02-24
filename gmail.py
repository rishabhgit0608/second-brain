"""
gmail.py — Gmail OAuth2 integration + email fetching.

Flow:
  1. User clicks "Connect Gmail" in the UI
  2. GET /gmail/auth  → redirects to Google OAuth2 consent screen
  3. Google redirects to GET /gmail/callback?code=...&state=...
  4. We exchange the code for tokens, save to gmail_token.json
  5. Subsequent calls load + auto-refresh the token from disk

Scope: gmail.readonly  (read-only, minimum required permission)

Setup (one-time, ~5 min):
  • console.cloud.google.com → New project → Enable Gmail API
  • APIs & Services → Credentials → Create OAuth 2.0 Client ID (Web app)
  • Authorized redirect URI: http://localhost:8000/gmail/callback
  • Copy Client ID + Secret into .env
"""

# oauthlib raises a hard error when Google returns extra scopes (e.g. calendar,
# gmail.modify) beyond what we requested. This tells it to accept a broader grant.
import os
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

import base64
import logging
import re
import secrets
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Optional

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

logger = logging.getLogger(__name__)

# Suppress the noisy "file_cache only supported with oauth2client<4" warning
logging.getLogger("googleapiclient.discovery_cache").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCOPES       = ["https://www.googleapis.com/auth/gmail.readonly"]
TOKEN_PATH   = Path("gmail_token.json")
REDIRECT_URI = "http://localhost:8000/gmail/callback"
MAX_BODY_CHARS = 4000   # truncate very long emails (newsletters, threads)

# In-memory CSRF state for the OAuth2 round-trip
_oauth_state: Optional[str] = None


# ---------------------------------------------------------------------------
# Credentials helpers
# ---------------------------------------------------------------------------

def _client_config() -> dict:
    client_id     = os.environ.get("GOOGLE_CLIENT_ID", "")
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "")
    if not client_id or not client_secret:
        raise EnvironmentError(
            "GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET must be set in .env. "
            "See .env.example for setup instructions."
        )
    return {
        "web": {
            "client_id":     client_id,
            "client_secret": client_secret,
            "auth_uri":      "https://accounts.google.com/o/oauth2/auth",
            "token_uri":     "https://oauth2.googleapis.com/token",
            "redirect_uris": [REDIRECT_URI],
        }
    }


def _load_credentials() -> Optional[Credentials]:
    """Load stored credentials from disk, refreshing if expired."""
    if not TOKEN_PATH.exists():
        return None
    try:
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    except Exception:
        return None

    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            TOKEN_PATH.write_text(creds.to_json())
        except RefreshError:
            TOKEN_PATH.unlink(missing_ok=True)
            return None

    return creds if creds.valid else None


def _save_credentials(creds: Credentials) -> None:
    TOKEN_PATH.write_text(creds.to_json())


# ---------------------------------------------------------------------------
# Public auth API
# ---------------------------------------------------------------------------

def is_connected() -> bool:
    return _load_credentials() is not None


def get_connected_email() -> Optional[str]:
    """Return the Gmail address of the connected account, or None."""
    creds = _load_credentials()
    if not creds:
        return None
    try:
        svc   = build("gmail", "v1", credentials=creds)
        profile = svc.users().getProfile(userId="me").execute()
        return profile.get("emailAddress")
    except Exception:
        return None


def get_auth_url() -> str:
    """
    Build the Google OAuth2 consent URL.
    Stores a CSRF state token in memory for verification in the callback.
    """
    global _oauth_state
    flow = Flow.from_client_config(_client_config(), scopes=SCOPES, redirect_uri=REDIRECT_URI)
    _oauth_state = secrets.token_urlsafe(16)
    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",       # always show consent so we get a refresh_token
        state=_oauth_state,
    )
    return auth_url


def exchange_code(code: str, state: str) -> None:
    """
    Exchange the auth code for tokens and persist them.
    Raises ValueError on CSRF state mismatch.
    """
    global _oauth_state
    if state != _oauth_state:
        raise ValueError("OAuth2 state mismatch — possible CSRF. Please try connecting again.")

    flow = Flow.from_client_config(
        _client_config(), scopes=SCOPES, redirect_uri=REDIRECT_URI, state=state
    )
    flow.fetch_token(code=code)
    _save_credentials(flow.credentials)
    _oauth_state = None   # consumed


def disconnect() -> None:
    """Remove stored token, effectively disconnecting Gmail."""
    TOKEN_PATH.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Gmail API service
# ---------------------------------------------------------------------------

def _get_service():
    creds = _load_credentials()
    if not creds:
        raise ValueError("Gmail not connected. Authenticate first via /gmail/auth.")
    return build("gmail", "v1", credentials=creds)


# ---------------------------------------------------------------------------
# Email fetching
# ---------------------------------------------------------------------------

def fetch_emails(
    max_results: int = 20,
    label:       str = "INBOX",
    query:       str = "",
) -> list[dict]:
    """
    Return a list of parsed email dicts from the specified label.
    Body is included and truncated to MAX_BODY_CHARS chars.
    """
    svc = _get_service()

    list_params: dict = {"userId": "me", "maxResults": min(max_results, 50)}
    if label and label != "ALL":
        list_params["labelIds"] = [label]
    if query:
        list_params["q"] = query

    try:
        result   = svc.users().messages().list(**list_params).execute()
        msg_refs = result.get("messages", [])
    except HttpError as e:
        logger.error("Gmail list error: %s", e)
        raise

    emails = []
    for ref in msg_refs:
        try:
            msg = svc.users().messages().get(
                userId="me", id=ref["id"], format="full"
            ).execute()
            emails.append(_parse_message(msg))
        except HttpError as e:
            logger.warning("Skipping message %s: %s", ref["id"], e)

    return emails


def fetch_email_by_id(message_id: str) -> dict:
    """Fetch a single email by its Gmail message ID."""
    svc = _get_service()
    msg = svc.users().messages().get(
        userId="me", id=message_id, format="full"
    ).execute()
    return _parse_message(msg)


# ---------------------------------------------------------------------------
# Message parsing
# ---------------------------------------------------------------------------

def _parse_message(msg: dict) -> dict:
    headers = {
        h["name"]: h["value"]
        for h in msg["payload"].get("headers", [])
    }

    subject = headers.get("Subject", "(no subject)")
    sender  = headers.get("From",    "Unknown")
    date_str = headers.get("Date",   "")

    # Parse RFC 2822 date → ISO string, fallback to now
    try:
        dt = parsedate_to_datetime(date_str)
        iso_date = dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        iso_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    body = _extract_body(msg["payload"])
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n\n[…truncated]"

    return {
        "id":       msg["id"],
        "subject":  subject,
        "sender":   sender,
        "date":     date_str,
        "iso_date": iso_date,
        "body":     body,
        "snippet":  msg.get("snippet", ""),
    }


def _extract_body(payload: dict) -> str:
    """
    Recursively walk a Gmail MIME payload tree.
    Prefers text/plain; falls back to stripped text/html.
    Returns empty string if nothing usable is found.
    """
    mime = payload.get("mimeType", "")

    if mime == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")

    if mime == "text/html":
        data = payload.get("body", {}).get("data", "")
        if data:
            html = base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
            return _strip_html(html)

    # Multipart: try text/plain parts first, then anything else
    parts = payload.get("parts", [])
    for part in parts:
        if part.get("mimeType") == "text/plain":
            result = _extract_body(part)
            if result:
                return result

    for part in parts:
        result = _extract_body(part)
        if result:
            return result

    return ""


def _strip_html(html: str) -> str:
    """Minimal HTML → plain text conversion."""
    # Drop entire script / style blocks
    html = re.sub(
        r"<(script|style)[^>]*>.*?</(script|style)>",
        " ", html, flags=re.DOTALL | re.IGNORECASE,
    )
    # Replace block-level tags with newlines for readability
    html = re.sub(r"<(br|p|div|li|tr|h[1-6])\b[^>]*>", "\n", html, flags=re.IGNORECASE)
    # Strip remaining tags
    html = re.sub(r"<[^>]+>", " ", html)
    # Decode common HTML entities
    for ent, char in [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
                      ("&nbsp;", " "), ("&quot;", '"'), ("&#39;", "'")]:
        html = html.replace(ent, char)
    # Collapse whitespace but preserve intentional newlines
    lines = [re.sub(r" {2,}", " ", line).strip() for line in html.splitlines()]
    html  = "\n".join(line for line in lines if line)
    return html.strip()


# ---------------------------------------------------------------------------
# Format email as an entry
# ---------------------------------------------------------------------------

def email_to_entry_content(email: dict) -> str:
    """Build the content string stored in the entries table."""
    return (
        f"From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Date: {email['date']}\n\n"
        f"{email['body']}"
    )
