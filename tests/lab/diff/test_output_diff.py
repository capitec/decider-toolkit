import polars as pl

from decikit.lab.diff._outputs import compare_frames


def test_changed_list_column_is_reported():
    old = pl.DataFrame({"xs": [[1.0], [2.0]]})
    new = pl.DataFrame({"xs": [[2.0], [2.0]]})
    out = compare_frames(old, new)
    assert out.rows_changed == 1
    assert out.columns["xs"].changed == 1
    assert out.table()["new"].to_list() == ["[2.0]"]


def test_decimal_relative_change_is_not_rounded_to_scale():
    dec = pl.Decimal(18, 2)
    old = pl.DataFrame({"fee": pl.Series([1000, 250], dtype=dec)})
    new = pl.DataFrame({"fee": pl.Series([1000.01, 250.01], dtype=dec)})
    col = compare_frames(old, new).columns["fee"]
    assert abs(col.max_rel - 0.01 / 250) < 1e-9
    assert abs(col.max_abs - 0.01) < 1e-9


def test_integer_deltas_do_not_wrap():
    for dtype in (pl.UInt8, pl.Int8):
        old = pl.DataFrame({"n": pl.Series([5, 5], dtype=dtype)})
        new = pl.DataFrame({"n": pl.Series([3, 9], dtype=dtype)})
        col = compare_frames(old, new).columns["n"]
        assert col.max_abs == 4
        assert col.mean_delta == 1.0


def test_a_delta_wider_than_int64_keeps_its_sign():
    old = pl.DataFrame({"n": pl.Series([-5_000_000_000_000_000_000], dtype=pl.Int64),
                        "u": pl.Series([0], dtype=pl.UInt64)})
    new = pl.DataFrame({"n": pl.Series([5_000_000_000_000_000_000], dtype=pl.Int64),
                        "u": pl.Series([2 ** 64 - 1], dtype=pl.UInt64)})
    cols = compare_frames(old, new).columns
    assert cols["n"].mean_delta == 1e19 and cols["n"].max_abs == 10 ** 19
    assert cols["u"].mean_delta == float(2 ** 64 - 1) and cols["u"].max_abs == 2 ** 64 - 1
