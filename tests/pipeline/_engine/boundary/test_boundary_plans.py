"""Each kind's nulls, through the one path a column takes."""
import polars as pl
import pytest

pytest.importorskip("decikit.pipeline._engine.boundary._arrow._shim", exc_type=ImportError, reason="the Arrow shim can't be built here")

from decikit.exceptions import IRError  # noqa: E402
from decikit.pipeline._engine.boundary.extract import extract_frame  # noqa: E402
from decikit.pipeline._engine.ir.decls import FeatureKind as K  # noqa: E402
from decikit.pipeline._engine.ir.decls import Input, NullPolicy  # noqa: E402

# (annotation, a column with a null at row 1, the fill to declare, the value the kernel dtype gives the fill)
_KIND_CASES = {
    K.F64: (float, pl.Series([1.5, None, 3.0]), -1.0, -1.0),
    K.I64: (int, pl.Series([2 ** 62 + 1, None, 3]), -7, -7),
    K.BOOL: (bool, pl.Series([False, None, True]), True, True),
}


def test_a_str_input_takes_no_int_code_fill():
    # A user's `x: str = missing_as("none")` is filled in the strings before they are coded.
    with pytest.raises(IRError, match=r"missing_as\(-1\) does not fit its type str"):
        Input("x", str, NullPolicy.MISSING_AS, fill=-1)


@pytest.mark.parametrize("annotation, fill", [(int, True), (float, False)])
def test_a_number_input_takes_no_bool_fill(annotation, fill):
    with pytest.raises(IRError, match=rf"missing_as\({fill}\) does not fit its type {annotation.__name__}"):
        Input("x", annotation, NullPolicy.MISSING_AS, fill=fill)
    assert Input("x", bool, NullPolicy.MISSING_AS, fill=fill).fill is fill


@pytest.mark.parametrize("kind", list(_KIND_CASES))
def test_optional_masks_and_never_fills(kind):
    annotation, series, _, _ = _KIND_CASES[kind]
    col = extract_frame(pl.DataFrame({"x": series}), [Input("x", annotation, NullPolicy.OPTIONAL)]).columns["x"]
    assert col.validity.tolist() == [True, False, True]
    assert col.values[0] == series[0]


def test_a_bytes_input_has_no_fill_and_reports_null_spans():
    frame = pl.DataFrame({"s": ["ab", None]})
    col = extract_frame(frame, [Input("s", bytes, NullPolicy.OPTIONAL)]).columns["s"]
    assert col.validity.tolist() == [True, False] and col.values[1].tolist() == [0, -1]
