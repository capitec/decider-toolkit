"""A column holding only nulls has no type of its own: a declared input gives it one, any other column keeps none."""
import polars as pl
import pytest

from decikit.pipeline import each, flow, frame_step, loop, step

ENGINES = ("interpreted", "stepped", "fused", "polars")


@pytest.fixture(params=ENGINES)
def engine(request):
    return request.param


def twice(n: int) -> int:
    return n * 2


@frame_step(reads={"n": int}, writes={"share": pl.Float64})
def share(df):
    return df.with_columns(share=pl.col("n") / pl.col("n").sum())


@frame_step(reads=["n"], writes=["rate"])
def unknown_rate(df):
    return df.with_columns(rate=pl.lit(None))


def _last(out, name):
    return out[name] if isinstance(out, dict) else out[name].to_list()[-1]


@pytest.mark.parametrize("data", [{"hits": None}, pl.DataFrame({"hits": [None]}),
                                  pl.DataFrame({"hits": [None]}, schema={"hits": pl.Int64})],
                         ids=["record", "untyped frame", "Int64 frame"])
def test_a_null_only_a_frame_step_reads_never_becomes_text(engine, data):
    @frame_step(reads=["hits"], writes={"filled": pl.Int64, "double": pl.Int64})
    def counts(df):
        return df.with_columns(filled=pl.col("hits").fill_null(0), double=pl.col("hits") * 2)

    out = flow(counts, name="p").run(data, engine=engine)
    assert (_last(out, "filled"), _last(out, "double")) == (0, None)
    assert type(_last(out, "filled")) is int


@pytest.mark.parametrize("data", [{"hits": []}, pl.DataFrame({"hits": [[]]})], ids=["record", "frame"])
def test_an_empty_list_only_a_frame_step_reads_never_becomes_a_list_of_text(engine, data):
    @frame_step(reads=["hits"], writes={"double": pl.List(pl.Int64)})
    def doubled(df):
        return df.with_columns(double=pl.col("hits").list.eval(pl.element() * 2))

    assert _last(flow(doubled, name="p").run(data, engine=engine), "double") == []


@pytest.mark.parametrize("name, value", [
    ("note", None), ("tags", []), ("who", {"promo": None}), ("items", [{"price": 1.0, "promo": None}]),
])
def test_a_column_no_step_reads_passes_through_whatever_nulls_it_holds(engine, name, value):
    frame = pl.DataFrame({"n": [2], name: [value]})
    for pipeline in (flow(twice, name="p"), flow(share, twice, name="p")):
        out = pipeline.run(frame, engine=engine)
        assert out["twice"].to_list() == [4]
        assert out[name].equals(frame[name]) and out.schema[name] == frame.schema[name]
        assert pipeline.run({"n": 2, name: value}, engine=engine).items() >= {"twice": 4, name: value}.items()


@pytest.mark.filterwarnings("ignore::decikit.exceptions.FallbackWarning")
@pytest.mark.parametrize("k", [2, 600], ids=["item by item", "vectorised"])
@pytest.mark.parametrize("kind", [float, int, str])
def test_an_item_field_that_is_null_in_every_row_reads_as_null(engine, k, kind):
    def net(price: float, promo: kind | None) -> float:
        return price if promo is None else -1.0

    items = [{"price": float(j), "promo": None} for j in range(k)]
    pipeline = flow(each("items", net), twice, name="p")
    out = pipeline.run(pl.DataFrame({"n": [1, 2], "items": [items, items]}), engine=engine)
    want = [{**item, "net": item["price"]} for item in items]
    assert out["twice"].to_list() == [2, 4]
    assert out["items"].to_list() == [want, want]


@pytest.mark.parametrize("before", [(), (unknown_rate,)], ids=["input column", "frame step output"])
def test_what_a_loop_writes_over_an_untyped_null_column_is_not_rounded(mode, before):
    def going(i: int) -> bool:
        return i < 1

    @step(output="rate")
    def price(n: int) -> float:
        return n / 10

    @step(output="i")
    def tick(i: int) -> int:
        return i + 1

    body = loop(going, flow(price, tick, name="body"), carries=["rate", "i"], max_iterations=3, name="lp")
    frame = pl.DataFrame({"n": [1, 2], "i": [0, 1], **({} if before else {"rate": [None, None]})})
    out = flow(*before, body, name="p").run(frame, engine=mode)
    assert out["rate"].to_list() == [0.1, None]
