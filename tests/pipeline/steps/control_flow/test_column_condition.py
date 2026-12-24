"""A bare column name as a condition only reads its column: other steps, branches and loops still see that column."""
import polars as pl
import pytest

from decikit.exceptions import EngineError, WiringError
from decikit.pipeline._engine.wiring import resolve
from decikit.pipeline.steps import branch, each, flow, frame_step, load_flow, loop, step

ENGINES = ("interpreted", "stepped", "fused", "polars")


@step(output="fee")
def card_fee(fee: float) -> float:
    return fee + 10.0


@step(output="fee")
def cash_fee(fee: float) -> float:
    return fee + 5.0


@step(output="rate")
def card_rate(rate: float) -> float:
    return rate + 0.5


@step(output="fee")
def surcharge(fee: float, on_card: bool) -> float:
    return fee + 1.0 if on_card else fee


def seen(on_card: bool) -> bool:
    return not on_card


@step(output="on_card")
def block_card(fee: float) -> bool:
    return fee > 100.0


@step(output="on_card")
def is_card(product: int) -> bool:
    return product == 1


def small(fee: float) -> bool:
    return fee < 15.0


def is_private(sector: int) -> bool:
    return sector == 1


@frame_step()
def flip_card(df):
    return df.with_columns(on_card=~pl.col("on_card"))


by_fee = branch("on_card", card_fee, modifies=["fee"], name="by_fee")
by_rate = branch("on_card", card_rate, modifies=["rate"], name="by_rate")
DATA = pl.DataFrame({"on_card": [True, False, True], "fee": [1.0, 2.0, 200.0], "rate": [0.25, 0.5, 0.75],
                     "sector": [1, 1, 2]})


def _run(pipeline, engine, data=DATA):
    out = pipeline.run(data, engine=engine)
    assert [pipeline.run(row, engine=engine) for row in data.to_dicts()] == out.to_dicts()
    return out


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pipeline, expected", [
    (flow(by_fee, by_rate), {"fee": [11.0, 2.0, 210.0], "rate": [0.75, 0.5, 1.25]}),
    (flow(seen, by_fee), {"seen": [False, True, False], "fee": [11.0, 2.0, 210.0]}),
    (flow(by_fee, surcharge), {"fee": [12.0, 2.0, 211.0]}),
    (flow(seen, by_fee, surcharge, by_rate), {"fee": [12.0, 2.0, 211.0], "rate": [0.75, 0.5, 1.25]}),
], ids=["two branches", "read before", "read after", "read all round"])
def test_a_column_a_branch_tests_can_be_read_elsewhere(engine, pipeline, expected):
    assert _run(pipeline, engine).select(*expected).to_dict(as_series=False) == expected
    assert _run(pipeline, engine)["on_card"].to_list() == DATA["on_card"].to_list()


@pytest.mark.parametrize("engine", ENGINES)
def test_arms_of_one_branch_can_each_test_the_same_column(engine):
    cash = branch("on_card", cash_fee, modifies=["fee"], name="public")
    pipeline = flow(branch(is_private, by_fee, cash, modifies=["fee"], name="by_sector"), surcharge)
    assert _run(pipeline, engine)["fee"].to_list() == [12.0, 2.0, 206.0]


@pytest.mark.parametrize("engine", ENGINES)
def test_each_branch_on_a_column_routes_its_null_its_own_way(engine):
    nulls = pl.DataFrame({"on_card": [True, None], "fee": [1.0, 1.0], "rate": [0.0, 0.0]})
    fee = branch("on_card", card_fee, cash_fee, modifies=["fee"], name="by_fee", null_handling="otherwise")
    rate = branch("on_card", card_rate, modifies=["rate"], name="by_rate", null_handling="card_rate")
    out = _run(flow(fee, rate), engine, nulls)
    assert (out["fee"].to_list(), out["rate"].to_list()) == ([11.0, 6.0], [0.5, 0.5])
    with pytest.raises(ValueError, match="branch strict: the condition was null on 1 row"):
        flow(fee, branch("on_card", card_rate, modifies=["rate"], name="strict")).run(nulls, engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_frame_steps_around_a_column_condition_see_the_column(engine):
    @frame_step(reads=["on_card"], writes={"cards": pl.Int64})
    def count_cards(df):
        return df.with_columns(cards=pl.col("on_card").cast(pl.Int64).sum())

    pipeline = flow(count_cards, by_fee, count_cards.named("again").relabel(writes={"cards": "cards_2"}), by_rate)
    out = pipeline.run(DATA, engine=engine)
    assert out.select("fee", "rate", "cards", "cards_2").to_dict(as_series=False) == {
        "fee": [11.0, 2.0, 210.0], "rate": [0.75, 0.5, 1.25], "cards": [2, 2, 2], "cards_2": [2, 2, 2]}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_column_condition_may_follow_a_frame_step_of_unknown_columns(engine):
    @frame_step()
    def enrich(df):
        return df.with_columns(fee=pl.col("fee") * 2)

    @step(output="total")
    def card_total(fee: float) -> float:
        return fee + 10.0

    @step(output="total")
    def cash_total(fee: float) -> float:
        return fee

    total = branch("on_card", card_total, cash_total, modifies=["total"], name="by_total")
    out = flow(enrich, total, seen).run(DATA, engine=engine)
    assert (out["total"].to_list(), out["seen"].to_list()) == ([12.0, 4.0, 410.0], [False, True, False])


@pytest.mark.parametrize("engine", ENGINES)
def test_two_branches_test_a_value_written_before_a_frame_step(engine):
    @frame_step(reads=["sector"], writes={"sectors": pl.Int64})
    def count_sectors(df):
        return df.with_columns(sectors=pl.col("sector").max())

    data = DATA.drop("on_card").with_columns(product=pl.Series([1, 0, 1]))
    out = flow(is_card, count_sectors, by_fee, by_rate).run(data, engine=engine)
    assert (out["fee"].to_list(), out["rate"].to_list()) == ([11.0, 2.0, 210.0], [0.75, 0.5, 1.25])


@pytest.mark.parametrize("engine", ENGINES)
def test_an_arm_may_write_the_column_its_own_condition_tests(engine):
    block = branch("on_card", flow(card_fee, block_card), modifies=["fee", "on_card"], name="block")
    out = _run(flow(block, by_rate), engine)
    assert out["on_card"].to_list() == [False, False, True]
    assert out["rate"].to_list() == [0.25, 0.5, 1.25]


LISTED = branch("on_card", card_fee, modifies=["fee", "on_card"], name="listed")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pipeline, expected", [
    (flow(LISTED), {"fee": [11.0, 2.0, 210.0]}),
    (flow(LISTED, surcharge), {"fee": [12.0, 2.0, 211.0]}),
    (flow(seen, LISTED, by_rate), {"seen": [False, True, False], "fee": [11.0, 2.0, 210.0], "rate": [0.75, 0.5, 1.25]}),
    (flow(branch("on_card", card_fee, cash_fee, modifies=["on_card", "fee"], name="listed"), surcharge),
     {"fee": [12.0, 7.0, 211.0]}),
    (load_flow({"flow": "f", "components": __name__, "steps": [
        {"branch": "listed", "when": "on_card", "modifies": ["fee", "on_card"], "then": [{"step": "card_fee"}]},
        {"step": "seen"}]}), {"seen": [False, True, False], "fee": [11.0, 2.0, 210.0]}),
], ids=["alone", "then read", "read all round", "two arms", "flow file"])
def test_a_branch_that_lists_the_column_it_tests_passes_it_on(engine, pipeline, expected):
    expected = {**expected, "on_card": DATA["on_card"].to_list()}
    assert _run(pipeline, engine).select(*expected).to_dict(as_series=False) == expected
    renamed = _run(pipeline.relabel(reads={"on_card": "on_loan"}), engine, DATA.rename({"on_card": "on_loan"}))
    del expected["on_card"]
    assert renamed.select(*expected, "on_loan").to_dict(as_series=False) == {**expected, "on_loan": [True, False, True]}


def test_a_name_no_arm_writes_is_still_refused_beside_the_tested_column():
    with pytest.raises(WiringError, match="branch bad: modifies 'rate', but no arm writes it"):
        resolve(branch("on_card", card_fee, modifies=["fee", "on_card", "rate"], name="bad"))


def test_a_relabelled_branch_that_lists_its_column_writes_the_old_name():
    moved = LISTED.relabel(reads={"on_card": "on_loan"})
    data = DATA.with_columns(on_loan=pl.Series([False, True, True]))
    assert _run(flow(moved), "fused", data.drop("on_card"))["on_card"].to_list() == [False, True, True]
    with pytest.raises(EngineError, match="'on_card' is produced by this pipeline and is also a column"):
        flow(moved).run(data)
    with pytest.raises(WiringError, match="seen reads 'on_card' as an input column, but listed"):
        resolve(flow(seen, moved))


CARRIED = loop(small, LISTED, carries=["fee", "on_card"], max_iterations=2, name="twice")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("pipeline", [
    flow(CARRIED),
    flow(CARRIED, by_rate),
    flow(branch(small, CARRIED, modifies=["fee", "on_card"], name="outer")),
    flow(loop(small, CARRIED, carries=["fee", "on_card"], max_iterations=1, name="outer")),
], ids=["alone", "then read", "in a branch", "in a loop"])
@pytest.mark.parametrize("renames, name, tested", [
    ({"reads": {"on_card": "on_loan"}}, "on_card", "on_loan"),
    ({"writes": {"on_card": "new"}}, "new", "on_card"),
], ids=["reads", "writes"])
def test_a_relabelled_loop_that_carries_the_tested_column_does_not_replace_a_column(engine, pipeline, renames, name, tested):
    moved = pipeline.relabel(**renames)
    data = DATA.rename({"on_card": tested})
    out = _run(moved, engine, data)
    assert out["fee"].to_list() == [21.0, 2.0, 200.0]
    assert out[tested].to_list() == [True, False, True]
    clash = data.with_columns(pl.Series(name, [False, True, True]))
    for given in (clash, clash.row(0, named=True)):
        with pytest.raises(EngineError, match=f"'{name}' is produced by this pipeline and is also a column"):
            moved.run(given, engine=engine)


def test_dropping_what_a_relabelled_loop_carries_does_not_drop_a_column():
    dropped = flow(CARRIED.relabel(reads={"on_card": "on_loan"})).drop("on_card")
    with pytest.raises(EngineError, match="'on_card' is produced by this pipeline and is also a column"):
        dropped.run(DATA.with_columns(on_loan=pl.Series([False, True, True])))


@pytest.mark.parametrize("engine", ENGINES)
def test_a_relabelled_loop_that_only_tests_the_column_leaves_the_old_one_alone(engine):
    moved = flow(loop(small, by_fee, carries=["fee"], max_iterations=2, name="twice")).relabel(reads={"on_card": "on_loan"})
    out = _run(moved, engine, DATA.with_columns(on_loan=pl.Series([False, True, True])))
    assert (out["fee"].to_list(), out["on_card"].to_list()) == ([1.0, 22.0, 200.0], [True, False, True])


@pytest.mark.parametrize("engine", ENGINES)
def test_a_relabelled_loop_over_a_frame_step_of_unknown_columns_does_not_replace_a_column(engine):
    @frame_step()
    def add_ten(df):
        return df.with_columns(fee=pl.col("fee") + 10.0)

    moved = flow(loop(small, add_ten, carries=["fee"], max_iterations=1, name="once")).relabel(reads={"fee": "cost"})
    data = DATA.select(cost="fee")
    assert _run(moved, engine, data)["fee"].to_list() == [11.0, 12.0, 200.0]
    with pytest.raises(EngineError, match="'fee' is produced by this pipeline and is also a column"):
        moved.run(data.with_columns(fee=pl.lit(5.0)), engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_frame_step_of_unknown_columns_may_rewrite_the_tested_column(engine):
    flipped = flow(branch("on_card", flip_card, modifies=["on_card"], name="by_flip"), seen)
    for pipeline, data in ((flipped, DATA),
                           (flipped.relabel(reads={"on_card": "on_loan"}), DATA.rename({"on_card": "on_loan"}))):
        assert _run(pipeline, engine, data)["seen"].to_list() == [True, True, True]
    out = flow(branch("on_card", flip_card, modifies=["on_card"], name="by_flip")).run(DATA, engine=engine)
    assert out["on_card"].to_list() == [False, False, False]
    empty = flow(branch("on_card", flip_card, modifies=["on_card"], name="by_flip")).run(DATA.head(0), engine=engine)
    assert empty.schema["on_card"] == pl.Boolean


@pytest.mark.parametrize("engine", ENGINES)
def test_an_arm_reads_what_its_frame_step_made_of_the_tested_column(engine):
    pipeline = flow(branch("on_card", flow(flip_card, surcharge), modifies=["fee"], name="by_flip"))
    assert _run(pipeline, engine)["fee"].to_list() == [1.0, 2.0, 200.0]
    renamed = pipeline.relabel(reads={"on_card": "on_loan"})
    assert _run(renamed, engine, DATA.rename({"on_card": "on_loan"}))["fee"].to_list() == [1.0, 2.0, 200.0]
    # The frame step can't be told which of the two columns it means.
    with pytest.raises(EngineError, match="'on_card' is produced by this pipeline and is also a column"):
        renamed.run(DATA.with_columns(on_loan=pl.lit(True)), engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_flow_files_loop_condition_leaves_its_column_readable(engine):
    doc = {"flow": "spend", "components": __name__, "steps": [
        {"step": "seen"},
        {"loop": "add", "while": "on_card", "carries": ["fee"], "max": 3,
         "steps": [{"step": "card_fee"}, {"step": "surcharge", "as": "extra"}]},
        {"step": "surcharge"},
        {"branch": "by_rate", "when": "on_card", "modifies": ["rate"], "then": [{"step": "card_rate"}]}]}
    out = _run(load_flow(doc), engine)
    assert (out["fee"].to_list(), out["rate"].to_list()) == ([35.0, 2.0, 234.0], [0.75, 0.5, 1.25])
    data = DATA.with_columns(on_loan=pl.Series([False, True, True]))
    out = _run(load_flow(doc).relabel(reads={"on_card": "on_loan"}), engine, data)
    assert (out["fee"].to_list(), out["rate"].to_list()) == ([1.0, 36.0, 234.0], [0.25, 1.0, 1.25])


def test_a_column_condition_in_an_each_leaves_the_pipelines_column_of_that_name_readable():
    items = pl.DataFrame({"on_card": [True, False],
                          "items": [[{"on_card": False, "fee": 2.0}], [{"on_card": True, "fee": 3.0}]]})
    out = flow(each("items", flow(by_fee, name="item"), name="lines", output="lines"), seen).run(items)
    assert [r[0]["fee"] for r in out["lines"].to_list()] == [2.0, 13.0]
    assert out["seen"].to_list() == [False, True]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_relabel_points_every_condition_at_the_new_column(engine):
    data = DATA.with_columns(on_loan=pl.Series([False, True, True]))
    both = flow(seen, by_fee, by_rate, surcharge).relabel(reads={"on_card": "on_loan"})
    out = _run(both, engine, data)
    assert out.select("seen", "fee", "rate").to_dict(as_series=False) == {
        "seen": [True, False, False], "fee": [1.0, 13.0, 211.0], "rate": [0.25, 1.0, 1.25]}
    one = _run(flow(seen, by_fee.relabel(reads={"on_card": "on_loan"}), by_rate, surcharge), engine, data)
    assert one.select("seen", "fee", "rate").to_dict(as_series=False) == {
        "seen": [False, True, False], "fee": [2.0, 12.0, 211.0], "rate": [0.75, 0.5, 1.25]}


@pytest.mark.parametrize("engine", ENGINES)
def test_a_relabel_that_swaps_two_columns_swaps_them_in_the_arms_too(engine):
    @step(output="total")
    def card_total(other: bool) -> float:
        return 11.0 if other else 10.0

    @frame_step(reads=["other"], writes={"total": float})
    def cash_total(df):
        return df.with_columns(total=pl.col("other").cast(pl.Float64))

    data = pl.DataFrame({"on_card": [True, True, False, False], "other": [True, False, True, False]})
    total = branch("on_card", card_total, cash_total, modifies=["total"], name="by_total")
    assert flow(total).run(data, engine=engine)["total"].to_list() == [11.0, 10.0, 1.0, 0.0]
    swap = {"on_card": "other", "other": "on_card"}
    assert flow(total.relabel(reads=swap)).run(data, engine=engine)["total"].to_list() == [11.0, 1.0, 10.0, 0.0]

    @step(output="other")
    def flip(other: bool) -> bool:
        return not other

    kept = branch("on_card", flip, modifies=["other"], name="by_flip")
    assert flow(kept).run(data, engine=engine)["other"].to_list() == [False, True, True, False]
    assert flow(kept.relabel(reads=swap)).run(data, engine=engine)["other"].to_list() == [False, True, True, False]

    @step(output="told")
    def tell(on_card: bool) -> bool:
        return on_card

    # The arm writes `other`, then reads the column it tests, which is called `other` after the swap.
    told = branch("on_card", flow(flip, tell), modifies=["told"], name="by_flip")
    assert flow(told).run(data, engine=engine)["told"].to_list() == [True, True, None, None]
    assert flow(told.relabel(reads=swap)).run(data, engine=engine)["told"].to_list() == [True, None, True, None]


def test_a_swap_that_would_read_a_column_the_branch_overwrites_is_refused():
    @step(output="fee")
    def other_fee(other: bool) -> float:
        return 1.0 if other else 0.0

    listed = branch("on_card", other_fee, modifies=["fee", "on_card"], name="listed")
    with pytest.raises(WiringError, match="listed/other_fee reads 'on_card' as an input column, but listed, which runs"):
        resolve(flow(listed.relabel(reads={"on_card": "other", "other": "on_card"})))


def test_the_condition_is_still_a_version_an_emit_can_name():
    pipeline = flow(by_fee, by_rate).emit("on_card@by_rate/on_card")
    assert pipeline.run(DATA)["on_card@by_rate/on_card"].to_list() == [True, False, True]
    renamed = pipeline.relabel(reads={"on_card": "on_loan"}).run(DATA.rename({"on_card": "on_loan"}))
    assert renamed["on_card@by_rate/on_card"].to_list() == [True, False, True]


def test_an_emit_names_the_condition_after_a_swap():
    @step(output="total")
    def total(other: bool) -> float:
        return 1.0 if other else 0.0

    pipeline = flow(branch("on_card", total, modifies=["total"], name="by_total")).emit("on_card@by_total/on_card")
    data = pl.DataFrame({"on_card": [True, False], "other": [False, True]})
    out = pipeline.relabel(reads={"on_card": "other", "other": "on_card"}).run(data)
    assert (out["total"].to_list(), out["on_card@by_total/on_card"].to_list()) == ([None, 0.0], [False, True])


def test_a_first_reader_with_no_type_takes_the_conditions():
    @step(output="flag_text")
    def text(on_card) -> str:
        return str(on_card)

    (on_card,) = [i for i in resolve(flow(text, by_fee)).inputs if i.name == "on_card"]
    assert on_card.annotation == bool | None


def test_a_column_named_like_a_relabelled_condition_keeps_its_own_type():
    data = DATA.with_columns(on_loan="on_card", on_card=pl.Series(["visa", None, "amex"]))
    out = flow(by_fee.relabel(reads={"on_card": "on_loan"})).emit("on_card").run(data)
    assert (out["on_card"].to_list(), out["fee"].to_list()) == (["visa", None, "amex"], [11.0, 2.0, 210.0])


@pytest.mark.parametrize("pipeline, message", [
    (flow(branch("on_card", flow(card_fee, block_card), modifies=["fee"], name="block"), by_rate),
     "by_rate/on_card reads 'on_card', but the only step writing it, block/arm0/block_card, is inside branch block"),
    (flow(seen, branch("on_card", flow(card_fee, block_card), modifies=["fee", "on_card"], name="block")),
     "seen reads 'on_card' as an input column, but block/arm0/block_card, which runs later, writes 'on_card'"),
    (flow(by_rate, branch("on_card", flow(card_fee, block_card), modifies=["fee", "on_card"], name="block")),
     "by_rate/on_card reads 'on_card' as an input column, but block/arm0/block_card, which runs later, writes 'on_card'"),
    (flow(by_fee, block_card),
     "by_fee/on_card reads 'on_card' as an input column, but block_card, which runs later, writes 'on_card'"),
], ids=["written in an arm", "read before the arm writes", "tested before the arm writes", "written after"])
def test_a_step_writing_another_value_under_the_columns_name_is_still_refused(pipeline, message):
    with pytest.raises(WiringError, match=message):
        resolve(pipeline)


def test_a_condition_step_computing_another_value_under_a_columns_name_is_still_refused():
    @step(output="on_card")
    def off_card(on_card: bool) -> bool:
        return not on_card

    off = branch(off_card, card_fee, modifies=["fee"], name="off")
    with pytest.raises(WiringError, match="only step writing it, off/off_card, is inside branch off"):
        resolve(flow(off, surcharge))
    with pytest.raises(WiringError, match="seen reads 'on_card' as an input column, but off/off_card, which runs later"):
        resolve(flow(seen, off))
