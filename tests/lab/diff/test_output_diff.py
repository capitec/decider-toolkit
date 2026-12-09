import polars as pl

from decikit.lab.diff._outputs import compare_frames


def test_changed_list_column_is_reported():
    old = pl.DataFrame({"xs": [[1.0], [2.0]]})
    new = pl.DataFrame({"xs": [[2.0], [2.0]]})
    out = compare_frames(old, new)
    assert out.rows_changed == 1
    assert out.columns["xs"].changed == 1
    assert out.table()["new"].to_list() == ["[2.0]"]
