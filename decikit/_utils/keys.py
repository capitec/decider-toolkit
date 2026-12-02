from typing import Iterable


def suggest_key(columns: Iterable[str]) -> tuple[str, ...] | None:
    """The first id-like column: `id`, else the first `*_id`, else the first `id_*`; `None` if none.

    A load-time suggestion only; a caller that needs a durable identity should
    confirm or replace it with an explicit `id_column` or `key_columns`.
    """
    names = list(columns)
    for name in names:
        if name == "id":
            return (name,)
    for name in names:
        if name.endswith("_id"):
            return (name,)
    for name in names:
        if name.startswith("id_"):
            return (name,)
    return None
