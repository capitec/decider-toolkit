import json
import typing as t

from decikit.exceptions import DecikitError

_INITIALIZING = b'{"message": "Server is initializing, please try again shortly."}'


def ready(handler: t.Any) -> bool:
    return handler is not None and handler.active is not None


def error_response(error: DecikitError) -> t.Tuple[int, bytes, str]:
    return error._STATUS_CODE, json.dumps({"message": str(error)}).encode(), "application/json"


def parse_content_headers(headers: t.Mapping[str, str]) -> t.Tuple[str, str]:
    """Return (content_type, accept) from a headers mapping; several Accept lines are one list."""
    content_type, accept = "", []
    for key, value in headers.items():
        key = key.lower()
        if key == "accept":
            accept.append(value)
        elif key == "content-type":
            content_type = value
    return content_type, ", ".join(accept) if accept else "*/*"
