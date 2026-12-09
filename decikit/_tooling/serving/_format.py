import typing as t
from io import BytesIO

import polars as pl
from pydantic_core import to_jsonable_python

from ._parse import media_type, typed_column


class Response(t.NamedTuple):
    """What `RequestHandler.output_fn` returns: the body and its media type.

    Examples
    --------
    ```python
    Response(b'{"capped": 48.0}', "application/json")
    ```
    """

    content: bytes
    media_type: str


def printable(result: pl.DataFrame) -> pl.DataFrame:
    # An echoed time-zone-aware input is a column of Python objects, which no writer takes: it goes out as ISO text,
    # as a record's reply writes it.
    objects = [c for c, d in result.schema.items() if d == pl.Object]
    text = [typed_column(c, to_jsonable_python(result.get_column(c).to_list())) for c in objects]
    return result.with_columns(text) if text else result


def _json(result: pl.DataFrame) -> bytes:
    text = result.write_json()
    # One row goes back as an object, not a one-element list.
    return (text.removeprefix("[").removesuffix("]") if len(result) == 1 else text).encode()


def _parquet(result: pl.DataFrame) -> bytes:
    f = BytesIO()
    result.write_parquet(f)
    return f.getvalue()


def _arrow(result: pl.DataFrame) -> bytes:
    f = BytesIO()
    result.write_ipc_stream(f)
    return f.getvalue()


# Accept header -> (response media type, writer).
DEFAULT_OUTPUT_FORMATTERS: dict[str, tuple[str, t.Callable[[pl.DataFrame], bytes]]] = {
    "*/*": ("application/json", _json),
    "application/json": ("application/json", _json),
    "application/jsonl": ("application/jsonl", lambda r: r.write_ndjson().encode()),
    "application/x-parquet": ("application/x-parquet", _parquet),
    "application/vnd.apache.arrow.stream": ("application/vnd.apache.arrow.stream", _arrow),
    "text/csv": ("text/csv", lambda r: r.write_csv().encode()),
}


def negotiate(accept: str) -> str | None:
    """The key of `DEFAULT_OUTPUT_FORMATTERS` an `Accept` list asks for first, or `None` if it asks for none we write."""
    entries = []
    for item in accept.split(","):
        entry = media_type(item)
        try:
            q = float(entry.get_param("q", "1"))
        except ValueError:
            q = 1.0
        if q > 0:
            entries.append((q, entry.get_content_type()))
    for _, wanted in sorted(entries, key=lambda e: -e[0]):
        kind, _, subtype = wanted.partition("/")
        for key in (k for k in DEFAULT_OUTPUT_FORMATTERS if k != "*/*"):
            if wanted in ("*/*", key) or subtype == "*" and key.startswith(kind + "/"):
                return key
    return None
