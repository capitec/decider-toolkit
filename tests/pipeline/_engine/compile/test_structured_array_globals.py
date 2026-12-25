"""A step reading a structured numpy global (a table with named columns, or a row of one) is keyed by its fields."""
import numpy as np
import polars as pl
import pytest

from decikit.pipeline import flow
from decikit.pipeline._engine.compile import fingerprint

RATES = [("cap", "f8"), ("floor", "f8")]
SWAPPED = [("floor", "f8"), ("cap", "f8")]


def table(dtype, row=(1.0, 2.0)):
    return np.array([row], dtype=dtype)


def cap_at(offset):
    layout = {"names": ["cap"], "formats": ["f8"], "offsets": [offset], "itemsize": 16}
    return np.array([1.0, 2.0]).view(np.dtype(layout))


def long_row(value):
    rows = np.zeros(1, [("steps", "f8", (3000,))])
    rows["steps"][0, 1500] = value
    return rows[0]


def step(value, body="T"):
    namespace = {"T": value}
    exec(f"def limit(x: float) -> float:\n    return x + {body}", namespace)
    return namespace["limit"]


def key(value):
    return fingerprint(step(value), strict=True)


# (what the step reads, the global, the global after an edit): each pair holds the same bytes or prints the same
EDITS = {
    "columns swapped": ("T['cap'][0]", table(RATES), table(SWAPPED)),
    "column type": ("T['cap'][0]", table(RATES), table(RATES).view([("cap", "i8"), ("floor", "f8")])),
    "column offset": ("T['cap'][0]", cap_at(0), cap_at(8)),
    "nested columns swapped": ("T['rate']['cap'][0]", table([("rate", RATES)], ((1.0, 2.0),)),
                               table([("rate", SWAPPED)], ((1.0, 2.0),))),
    "recarray columns swapped": ("T.cap[0]", table(RATES).view(np.recarray), table(SWAPPED).view(np.recarray)),
    "a value in a row with a long column": ("T['steps'][1500]", long_row(1.0), long_row(2.0)),
}


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
@pytest.mark.parametrize("body, before, after", EDITS.values(), ids=EDITS)
def test_an_edited_table_is_read_by_every_engine(engine, body, before, after):
    for value in (before, after):
        run = flow(step(value, body), name="p").compile(engine).run
        expected = float(eval(body, {"T": value}))
        assert run({"x": 0.0})["limit"] == expected
        assert run(pl.DataFrame({"x": [0.0, 0.0]}))["limit"].to_list() == [expected, expected]


@pytest.mark.parametrize("body, before, after", EDITS.values(), ids=EDITS)
def test_an_edited_table_changes_the_key(body, before, after):
    assert key(before) == key(before.copy()) != key(after)


def test_a_changed_value_changes_the_key():
    assert key(table(RATES)) != key(table(RATES, (1.0, 2.5)))
    assert key(table(RATES)[0]) != key(table(RATES, (1.0, 2.5))[0])


def test_padding_bytes_do_not_change_the_key():
    def padded(filler):
        rows = np.full(16, filler, "u1").view(np.dtype([("tier", "i1"), ("cap", "f8")], align=True))
        rows["tier"], rows["cap"] = 1, 2.0
        return rows

    assert key(padded(0)) == key(padded(255))
    assert key(padded(0)[0]) == key(padded(255)[0])


@pytest.mark.parametrize("engine", ["interpreted", "stepped", "fused", "polars"])
@pytest.mark.parametrize("body, row", [("T['steps'][0, 1500]", slice(None)), ("T['steps'][1500]", 0)],
                         ids=["table", "row"])
@pytest.mark.filterwarnings("ignore")
def test_a_table_with_a_column_of_python_objects_is_read_by_every_engine(engine, body, row):
    # No kernel reads such a table: compiled engines run the step in Python.
    for cap in (1.0, 2.0):
        rows = np.zeros(1, [("steps", "f8", (3000,)), ("name", "O")])
        rows["steps"][0, 1500], rows["name"] = cap, "gold"
        assert flow(step(rows[row], body), name="p").compile(engine).run({"x": 1.0})["limit"] == 1.0 + cap
        with pytest.raises(ValueError, match="no content key"):
            key(rows[row])
