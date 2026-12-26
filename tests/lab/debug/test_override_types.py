"""An override in a debug session or an experiment takes and refuses what a record does, for an input and for an output."""
import datetime as dt
from decimal import Decimal as D

import polars as pl
import pytest

from decikit.lab.experiments import Experiment
from decikit.pipeline.steps import allow_fallback, flow
from decikit.types.decimal import Currency

DAY = dt.date(2024, 1, 1)
CASES = [(int, 7.0, 7), (int, 7.5, None), (int, 2**63, None), (int, "7", None), (float, 3, 3.0), (float, "3", None),
         (str, "71", "71"), (str, 71, None), (dt.date, dt.datetime(2024, 1, 1), DAY), (dt.date, "2024-01-01", None),
         (Currency, "1.5", D("1.5")), (Currency, 1.00005, D("1.0001")), (Currency, True, None)]
START = {int: 1, float: 1.0, str: "a", dt.date: dt.date(2020, 1, 1), Currency: D(1)}


@pytest.fixture(params=["x", "same"], ids=["an input", "an output"])
def name(request):
    return request.param


def pipeline(declared):
    def same(x):
        return x

    def last(same):
        return same

    for fn, arg in ((same, "x"), (last, "same")):
        fn.__annotations__ = {arg: declared, "return": declared}
    return flow(allow_fallback(same), allow_fallback(last), name="p")


@pytest.mark.parametrize("declared, value, want", CASES, ids=str)
def test_a_session_and_an_experiment_override_follow_a_records_rules(name, declared, value, want):
    pipe, frame = pipeline(declared), pl.DataFrame({"x": pl.Series([START[declared]] * 3)})
    session = pipe.session(frame)
    if name == "same":
        session.break_at("p/last")
        session.resume()
    experiment = Experiment("e", pipe).scenario("s", at="p/same" if name == "same" else None, overrides={name: value})
    result = experiment.run(frame).scenarios[-1]
    if want is None:
        said = rf"can't set '{name}' to .*'{name}' \(row 0\) is declared {declared.__name__} but got"
        with pytest.raises(ValueError, match=said):
            session.set(name, value)
        assert result.status.value == "failed" and "is declared" in result.error
        return
    session.set(name, value)
    session.resume()
    assert session.output()["last"].to_list() == [want] * 3
    assert result.status.value == "completed"


@pytest.mark.parametrize("batch_size", [1, 10])
@pytest.mark.parametrize("row, want", [(None, [7.5] * 3), (1, [1.0, 7.5, 3.0])])
def test_an_input_override_has_the_declared_type_not_the_columns(tmp_path, batch_size, row, want):
    experiment = Experiment("e", pipeline(float), batch_size=batch_size).scenario("s", overrides={"x": 7.5}, row=row)
    result = experiment.run(pl.DataFrame({"x": [1, 2, 3]}), out_dir=str(tmp_path))
    assert result.status.value == "completed"
    assert pl.scan_parquet(f"{tmp_path}/s/*.parquet").collect()["last"].to_list() == want


def test_an_override_of_one_value_a_row_names_the_row():
    session = pipeline(int).session(pl.DataFrame({"x": [1, 2, 3]}))
    with pytest.raises(ValueError, match=r"'x' \(row 1\) is declared int but got float 7.5"):
        session.set("x", [1, 7.5, None])
