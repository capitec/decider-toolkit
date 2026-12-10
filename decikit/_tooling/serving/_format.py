import functools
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
    # A time-zone-aware timestamp (an echoed input or an output) is a column of Python datetimes, which no writer
    # takes: it goes out as ISO text in every format, as a record's reply writes it.
    text = []
    for name, dtype in result.schema.items():
        if dtype == pl.Object:
            values = to_jsonable_python(result.get_column(name).to_list())
            if all(v is None or isinstance(v, str) for v in values):
                text.append(pl.Series(name, values, dtype=pl.String))
            else:
                text.append(typed_column(name, values, zones=False))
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


@functools.lru_cache(maxsize=256)
def negotiate(accept: str) -> str | None:
    ranges: dict[str, tuple[float, int]] = {}
    for i, item in enumerate(accept.split(",")):
        kind, params = media_type(item)
        try:
            q = float(params.get("q", 1))
        except ValueError:
            q = 1.0
        if not 0.0 <= q <= 1.0:  # NaN and infinity parse as floats
            q = 1.0
        ranges.setdefault(kind, (q, -i))

    def preference(key: str) -> tuple[float, int]:
        # The most specific range naming the writer sets its q (so `q=0` refuses it); ties go to the range sent first.
        kind = key.partition("/")[0]
        return ranges.get(key) or ranges.get(kind + "/*") or ranges.get("*/*") or (0.0, 0)

    best = max((key for key in DEFAULT_OUTPUT_FORMATTERS if key != "*/*"), key=preference)
    return best if preference(best)[0] > 0 else None
