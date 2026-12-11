"""`psi` and `psi_table` give the Rust plugin's numbers, compare populations of any length, and weight each side."""
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from decikit.analytics.binning import QuantileBinning, fit_bins
from decikit.analytics.metrics import psi, psi_table
from decikit.types.bins import FeatureBins

BASELINE = pl.Series("x", [1, 3, 3, 5, 7, 9, 9, 9, 9, 11])
CURRENT = pl.Series("x", [1, 1, 3, 5, 5, 5, 7, 9, 11, 11])


def test_the_numbers_are_the_rust_plugins(scored):
    # Credit Crate (Rust pl_psi_w_bps): psi(..., [550, 600, 650, 700, 750]) == 0.10558467103930577
    assert psi(scored["score"], scored["current"], [550, 600, 650, 700, 750]) == pytest.approx(0.10558467103930577,
                                                                                                abs=1e-12)


def test_docstring_example():
    table = psi_table(BASELINE, CURRENT, [2, 4, 6])

    assert table.columns == ["bin", "baseline_count", "current_count", "baseline_share", "current_share", "psi"]
    # Credit Crate: psi 0.069315, 0.069315, 0.219722, 0.081093 per bin, 0.439444915467244 in total
    assert table["psi"].to_list() == pytest.approx([0.069315, 0.069315, 0.219722, 0.081093, 0.0], abs=1e-6)
    assert psi(BASELINE, CURRENT, [2, 4, 6]) == pytest.approx(0.439444915467244)


def test_populations_may_differ_in_length():
    table = psi_table(BASELINE, CURRENT[:4], [2, 4, 6])

    assert table["current_count"].to_list() == [2, 1, 1, 0, 0]
    assert table["current_share"].to_list()[:3] == pytest.approx([0.5, 0.25, 0.25])


def test_empty_bins_are_floored_not_infinite():
    table = psi_table(BASELINE, CURRENT[:4], [2, 4, 6])

    assert table["current_share"][3] == 0.0001
    assert all(v < float("inf") for v in table["psi"])


def test_missing_values_are_their_own_bin():
    table = psi_table(pl.Series("x", [1, 2, None, None]), pl.Series("x", [1, 2, 3, 4]), [2])

    assert table.filter(pl.col("bin") == "missing")["baseline_share"].to_list() == [0.5]
    assert psi(pl.Series("x", [1, 2, None, None]), pl.Series("x", [1, 2, 3, 4]), [2]) > 1


def test_bins_default_to_the_deciles_of_the_baseline(scored):
    deciles = fit_bins(scored["score"], method=QuantileBinning(10))["score"]

    assert_frame_equal(psi_table(scored["score"], scored["current"]),
                       psi_table(scored["score"], scored["current"], deciles))


def test_special_values_travel_inside_bins():
    bins = FeatureBins.from_cuts([5], special_values=[-999])

    table = psi_table(pl.Series("x", [-999, 1, 9, 9]), pl.Series("x", [1, 1, 9, 9]), bins)

    assert table.filter(pl.col("bin") == "-999")["baseline_count"].to_list() == [1]


def test_each_side_takes_its_own_weight():
    weighted = psi_table(BASELINE, CURRENT, [2, 4, 6], baseline_weight=pl.Series([2.0] + [1.0] * 9))
    duplicated = psi_table(pl.concat([BASELINE[:1], BASELINE]), CURRENT, [2, 4, 6])

    assert_frame_equal(weighted, duplicated, check_dtypes=False)
    assert weighted["current_share"].to_list() == psi_table(BASELINE, CURRENT, [2, 4, 6])["current_share"].to_list()
    current_only = psi_table(BASELINE, CURRENT, [2, 4, 6], current_weight=pl.Series([3.0] + [1.0] * 9))
    assert current_only["baseline_share"].to_list() == psi_table(BASELINE, CURRENT, [2, 4, 6])["baseline_share"].to_list()


def test_pandas_gives_pandas():
    table = psi_table(BASELINE.to_pandas(), CURRENT.to_pandas(), [2, 4, 6])

    assert isinstance(table, pd.DataFrame)
    assert psi(BASELINE.to_pandas(), CURRENT.to_pandas(), [2, 4, 6]) == pytest.approx(0.439444915467244)


def test_the_cut_list_passed_in_is_not_changed():
    cuts = [6, 2, 4]

    psi_table(BASELINE, CURRENT, cuts)

    assert cuts == [6, 2, 4]
