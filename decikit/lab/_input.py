from pydantic import BaseModel, ConfigDict


class InputFingerprint(BaseModel):
    """Identity and shape of the input data: dataset, schema, row count, content fingerprint.

    `columns` lists `(column, dtype)` pairs in column order, which is part of
    identity; `fingerprint` is the content hash that binds the exact data.

    Examples
    --------
    ```python
    InputFingerprint(dataset="loans.parquet", fingerprint="ab12", columns=(("client_id", "str"),), row_count=1000)
    ```
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str = ""
    fingerprint: str | None = None
    columns: tuple[tuple[str, str], ...] = ()
    row_count: int | None = None
