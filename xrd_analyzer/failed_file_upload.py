"""Send a file that failed to import to the developer's server (no Qt dependency).

Nothing here runs by itself: the window calls it only after the user presses the
send button in the import-failure dialog, which states what will be sent.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit

from xrd_telemetry.upload import (
    EVENTS_PATH, MAX_UPLOAD_BYTES, UPLOAD_PATH, encode_body, safe_file_name, upload_extension, validate_upload_fields,
)

UPLOAD_TIMEOUT_SECONDS = 60.0
MAX_FILES_PER_SEND = 20
_MAX_REPLY_BYTES = 4096

# Reasons a file was not sent; the window turns them into messages.
TOO_LARGE = "too_large"
UNREADABLE = "unreadable"
EMPTY = "empty"
REFUSED = "refused"
BUSY = "busy"
NETWORK = "network"


class UploadError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def upload_endpoint(telemetry_endpoint: str) -> str:
    """The upload address beside the statistics address; empty when there is none."""
    if not isinstance(telemetry_endpoint, str) or not telemetry_endpoint:
        return ""
    parts = urlsplit(telemetry_endpoint)
    if not parts.path.endswith(EVENTS_PATH) or parts.query:
        return ""
    return urlunsplit((parts.scheme, parts.netloc, parts.path[: -len(EVENTS_PATH)] + UPLOAD_PATH, "", ""))


def send_failed_file(endpoint: str, path: str, *, app_version: str, error_code: str,
                     install_id: str | None = None, session_id: str | None = None,
                     timeout: float = UPLOAD_TIMEOUT_SECONDS) -> bool:
    """Upload one file. True when stored, False when the server already had it."""
    file_path = Path(path)
    try:
        if file_path.stat().st_size > MAX_UPLOAD_BYTES:
            raise UploadError(TOO_LARGE)
        with file_path.open("rb") as stream:
            content = stream.read(MAX_UPLOAD_BYTES + 1)
    except OSError:
        raise UploadError(UNREADABLE) from None
    if len(content) > MAX_UPLOAD_BYTES:
        raise UploadError(TOO_LARGE)
    if not content:
        raise UploadError(EMPTY)
    body, encoding = encode_body(content)
    fields = {"app_id": "xrd", "app_version": app_version, "extension": upload_extension(file_path.name),
              "error_code": error_code, "encoding": encoding, "name": safe_file_name(file_path.name)}
    if install_id:
        fields["install_id"] = install_id
    if session_id:
        fields["session_id"] = session_id
    try:
        validate_upload_fields(fields)
    except ValueError:
        raise UploadError(REFUSED) from None
    request = urllib.request.Request(
        f"{endpoint}?{urlencode(fields)}", data=body, method="POST",
        headers={"Content-Type": "application/octet-stream", "User-Agent": f"XRD-Telemetry/{app_version}"},
    )
    try:
        with urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
            reply = json.loads(response.read(_MAX_REPLY_BYTES))
    except urllib.error.HTTPError as error:
        if error.code == 413:
            raise UploadError(TOO_LARGE) from None
        if error.code in (429, 503, 507):
            raise UploadError(BUSY) from None
        raise UploadError(REFUSED) from None
    except (OSError, ValueError):
        raise UploadError(NETWORK) from None
    if type(reply) is not dict or reply.get("stored") is not True:
        raise UploadError(REFUSED)
    return not reply.get("duplicate")


def send_failed_files(endpoint: str, files: list[tuple[str, str]], *, app_version: str,
                      install_id: str | None = None, session_id: str | None = None,
                      progress=None) -> list[tuple[str, str]]:
    """Upload ``(path, error_code)`` pairs in turn; returns ``(path, reason)`` for those not sent."""
    failed: list[tuple[str, str]] = []
    for index, (path, error_code) in enumerate(files):
        if progress is not None:
            progress(index, len(files))
        try:
            send_failed_file(endpoint, path, app_version=app_version, error_code=error_code,
                             install_id=install_id, session_id=session_id)
        except UploadError as error:
            failed.append((path, error.reason))
        except Exception:
            failed.append((path, NETWORK))
    return failed
