import base64
from email.message import EmailMessage
import json
import os
from typing import Any, Dict, List, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def _get_credentials() -> Credentials:
    """Load OAuth user credentials from GMAIL_TOKEN_JSON env var or token.json."""
    token_json_env = os.environ.get("GMAIL_TOKEN_JSON", "").strip()
    token_file = os.environ.get("GMAIL_TOKEN_FILE", "token.json")

    creds: Optional[Credentials] = None
    if token_json_env:
        info = json.loads(token_json_env)
        creds = Credentials.from_authorized_user_info(info, SCOPES)
    elif os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, SCOPES)
    else:
        raise RuntimeError(
            "Gmail credentials not found. Set GMAIL_TOKEN_JSON or provide token.json."
        )

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        if not token_json_env and token_file:
            with open(token_file, "w", encoding="utf-8") as f:
                f.write(creds.to_json())

    return creds


def _get_service():
    creds = _get_credentials()
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def _extract_headers(headers: List[Dict[str, str]]) -> Dict[str, str]:
    result = {}
    for h in headers or []:
        name = (h.get("name") or "").lower()
        if name in {"subject", "from", "to", "date"}:
            result[name] = h.get("value", "")
    return result


SMS_MAX_LENGTH = 160
SMS_SIGN_OFF = "*Send reply to 949.620.0762 or assistant.cora@gmail.com"
SMS_SEPARATOR = "\n"

GSM_7_BASIC_CHARS = set(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?"
    "¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñü Side"
    .replace(" Side", "")
)
# Exact GSM-7 basic character set (excluding extended escape chars)
GSM_7_CHARS = set(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?"
    "¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñü§"
)

_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
}


def find_non_gsm7_characters(text: str) -> List[str]:
    """Return unique non-GSM-7 characters present in text."""
    found: List[str] = []
    seen = set()
    for ch in text:
        if ch not in GSM_7_CHARS and ch not in seen:
            seen.add(ch)
            found.append(ch)
    return found


def normalize_sms_text(text: str) -> str:
    """Replace common curly/typographic characters with ASCII equivalents and collapse whitespace."""
    normalized = text or ""
    for src, dst in _REPLACEMENTS.items():
        normalized = normalized.replace(src, dst)
    normalized = " ".join(normalized.split())
    return normalized.strip()


def prepare_sms_message(body: str) -> Dict[str, Any]:
    """Validate and assemble an outbound SMS with mandatory sign-off and 160-char hard limit.

    Blocks sending and returns a warning (with non-GSM-7 character details) if the
    assembled message exceeds 160 characters. No auto-truncation or force-send override.
    """
    raw_body = body or ""
    non_gsm_raw = find_non_gsm7_characters(raw_body)
    normalized_body = normalize_sms_text(raw_body)
    non_gsm_normalized = find_non_gsm7_characters(normalized_body)

    assembled = f"{normalized_body}{SMS_SEPARATOR}{SMS_SIGN_OFF}" if normalized_body else SMS_SIGN_OFF
    total_length = len(assembled)
    max_body_length = SMS_MAX_LENGTH - len(SMS_SEPARATOR) - len(SMS_SIGN_OFF)

    warnings: List[str] = []
    if non_gsm_raw:
        warnings.append(
            f"Non-GSM-7/curly characters detected: {', '.join(repr(c) for c in non_gsm_raw)}"
        )

    if total_length > SMS_MAX_LENGTH:
        warnings.append(
            f"Message exceeds {SMS_MAX_LENGTH}-character limit "
            f"(current total: {total_length} chars; max body length with sign-off: {max_body_length} chars). "
            "Edit the message manually before sending."
        )
        return {
            "allowed": False,
            "blocked": True,
            "message": assembled,
            "body": normalized_body,
            "sign_off": SMS_SIGN_OFF,
            "total_length": total_length,
            "max_length": SMS_MAX_LENGTH,
            "max_body_length": max_body_length,
            "non_gsm7_chars": non_gsm_normalized or non_gsm_raw,
            "warnings": warnings,
        }

    return {
        "allowed": True,
        "blocked": False,
        "message": assembled,
        "body": normalized_body,
        "sign_off": SMS_SIGN_OFF,
        "total_length": total_length,
        "max_length": SMS_MAX_LENGTH,
        "max_body_length": max_body_length,
        "non_gsm7_chars": non_gsm_normalized,
        "warnings": warnings,
    }


def read_recent_emails(
    max_results: int = 5, query: str = "in:inbox"
) -> List[Dict[str, Any]]:
    """Return recent Gmail messages matching query."""
    service = _get_service()
    resp = (
        service.users()
        .messages()
        .list(userId="me", q=query, maxResults=max_results)
        .execute()
    )
    messages = resp.get("messages", [])
    results: List[Dict[str, Any]] = []

    for msg_ref in messages:
        msg_id = msg_ref["id"]
        msg = (
            service.users()
            .messages()
            .get(
                userId="me",
                id=msg_id,
                format="metadata",
                metadataHeaders=["Subject", "From", "To", "Date"],
            )
            .execute()
        )
        payload = msg.get("payload", {})
        headers = _extract_headers(payload.get("headers", []))
        results.append(
            {
                "id": msg_id,
                "thread_id": msg.get("threadId", ""),
                "subject": headers.get("subject", "(No Subject)"),
                "from": headers.get("from", ""),
                "to": headers.get("to", ""),
                "date": headers.get("date", ""),
                "snippet": msg.get("snippet", ""),
            }
        )

    return results


def send_email_message(
    to: str, subject: str, body: str, thread_id: Optional[str] = None
) -> Dict[str, Any]:
    """Send an email message via Gmail API."""
    service = _get_service()
    mime_msg = EmailMessage()
    mime_msg["To"] = to
    mime_msg["Subject"] = subject
    mime_msg.set_content(body)

    raw_bytes = base64.urlsafe_b64encode(mime_msg.as_bytes()).decode("utf-8")
    payload: Dict[str, Any] = {"raw": raw_bytes}
    if thread_id:
        payload["threadId"] = thread_id

    sent = service.users().messages().send(userId="me", body=payload).execute()
    return {
        "status": "sent",
        "id": sent.get("id", ""),
        "thread_id": sent.get("threadId", ""),
    }


def trash_email_message(message_id: str) -> Dict[str, Any]:
    """Move a Gmail message to Trash."""
    service = _get_service()
    trashed = (
        service.users().messages().trash(userId="me", id=message_id).execute()
    )
    return {
        "status": "trashed",
        "id": trashed.get("id", message_id),
        "label_ids": trashed.get("labelIds", []),
    }


def read_full_email_message(message_id: str) -> Dict[str, Any]:
    """Return full Gmail message headers and decoded body text."""
    service = _get_service()
    msg = (
        service.users()
        .messages()
        .get(userId="me", id=message_id, format="full")
        .execute()
    )
    payload = msg.get("payload", {})
    headers = _extract_headers(payload.get("headers", []))

    def _decode_parts(part: Dict[str, Any]) -> str:
        mime = (part.get("mimeType") or "").lower()
        body = part.get("body") or {}
        data = body.get("data")
        if data and mime in {"text/plain", "text/html"}:
            return base64.urlsafe_b64decode(data.encode("utf-8")).decode("utf-8", errors="replace")
        for sub in part.get("parts") or []:
            txt = _decode_parts(sub)
            if txt:
                return txt
        return ""

    body_text = (_decode_parts(payload) or msg.get("snippet", "")).strip()
    return {
        "id": msg.get("id", message_id),
        "thread_id": msg.get("threadId", ""),
        "subject": headers.get("subject", "(No Subject)"),
        "from": headers.get("from", ""),
        "to": headers.get("to", ""),
        "date": headers.get("date", ""),
        "snippet": msg.get("snippet", ""),
        "body": body_text[:4000],
    }


def _batch_delete_by_label(label_id: str) -> Dict[str, Any]:
    service = _get_service()
    deleted_count = 0
    page_token: Optional[str] = None
    while True:
        resp = (
            service.users()
            .messages()
            .list(
                userId="me",
                labelIds=[label_id],
                maxResults=100,
                pageToken=page_token,
                includeSpamTrash=True,
            )
            .execute()
        )
        refs = resp.get("messages") or []
        ids = [r["id"] for r in refs if r.get("id")]
        if ids:
            service.users().messages().batchDelete(userId="me", body={"ids": ids}).execute()
            deleted_count += len(ids)
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return {"status": "emptied", "label": label_id, "deleted_count": deleted_count}


def empty_trash_folder() -> Dict[str, Any]:
    """Permanently empty Gmail Trash."""
    return _batch_delete_by_label("TRASH")


def empty_spam_folder() -> Dict[str, Any]:
    """Permanently empty Gmail Spam folder."""
    return _batch_delete_by_label("SPAM")
