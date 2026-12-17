"""Upload of a file that failed to import, shared by the client and the server.

Unlike usage statistics this carries the file itself, so it is sent only when
the user presses the send button for that failure; nothing here runs on its own.
"""
from __future__ import annotations

import re
import zlib
from uuid import UUID

EVENTS_PATH = "/api/v1/events"
UPLOAD_PATH = "/api/v1/failed-files"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
# The XRD program sends only its own kinds; the server accepts these among others.
UPLOAD_EXTENSIONS = ("txt", "raw", "xrdproj", "other")
UPLOAD_ERROR_CODES = ("io_error", "parse_error", "no_points", "unexpected_error")
UPLOAD_APP_IDS = ("xrd",)
UPLOAD_ENCODINGS = ("identity", "deflate")
MAX_NAME_CHARS = 120
_FIELDS = ("app_id", "app_version", "install_id", "session_id", "extension", "error_code", "name", "encoding")
_REQUIRED = ("app_version", "extension", "error_code")


def upload_extension(name: str) -> str:
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return suffix if suffix in UPLOAD_EXTENSIONS and suffix != "other" else "other"


def safe_file_name(value: object) -> str:
    """The bare file name: no directories, control characters or leading dots."""
    if not isinstance(value, str):
        return ""
    name = re.split(r"[\\/]", value)[-1]
    name = "".join(char for char in name if char.isprintable() and char not in '<>:"|?*')
    return name.strip().lstrip(".")[:MAX_NAME_CHARS].strip()


def _uuid(value: str) -> str:
    try:
        parsed = UUID(value)
    except (ValueError, AttributeError):
        raise ValueError("Invalid identifier") from None
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError("Invalid identifier")
    return value


def validate_upload_fields(fields: dict) -> dict:
    """Return the checked description of one upload, or raise ``ValueError``."""
    if type(fields) is not dict or not set(_REQUIRED) <= set(fields) <= set(_FIELDS):
        raise ValueError("Unexpected or missing fields")
    if any(type(value) is not str for value in fields.values()):
        raise ValueError("Invalid field")
    version = fields["app_version"]
    if not re.fullmatch(r"[0-9][0-9A-Za-z.+_-]{0,31}", version):
        raise ValueError("Invalid app version")
    safe = {"app_id": fields.get("app_id", ""), "app_version": version, "extension": fields["extension"],
            "error_code": fields["error_code"], "encoding": fields.get("encoding", "identity"),
            "install_id": None, "session_id": None, "name": ""}
    for key, choices in (("app_id", UPLOAD_APP_IDS), ("extension", UPLOAD_EXTENSIONS),
                         ("error_code", UPLOAD_ERROR_CODES), ("encoding", UPLOAD_ENCODINGS)):
        if safe[key] not in choices:
            raise ValueError("Invalid category")
    for key in ("install_id", "session_id"):
        if fields.get(key):
            safe[key] = _uuid(fields[key])
    name = fields.get("name", "")
    if len(name) > MAX_NAME_CHARS * 4:
        raise ValueError("Invalid name")
    safe["name"] = safe_file_name(name)
    return safe


def encode_body(content: bytes) -> tuple[bytes, str]:
    """Compress when that makes the request smaller (most reports shrink a lot)."""
    packed = zlib.compress(content, 6)
    return (packed, "deflate") if len(packed) < len(content) else (content, "identity")


def decode_body(body: bytes, encoding: str) -> bytes:
    """Undo ``encode_body`` without ever expanding beyond the size limit."""
    if encoding == "identity":
        content = body
    else:
        unpacker = zlib.decompressobj()
        try:
            content = unpacker.decompress(body, MAX_UPLOAD_BYTES + 1)
        except zlib.error:
            raise ValueError("Invalid compressed body") from None
        if len(content) <= MAX_UPLOAD_BYTES and (unpacker.unconsumed_tail or not unpacker.eof or unpacker.unused_data):
            raise ValueError("Invalid compressed body")
    if not content:
        raise ValueError("Empty file")
    if len(content) > MAX_UPLOAD_BYTES:
        raise OverflowError("File too large")
    return content
