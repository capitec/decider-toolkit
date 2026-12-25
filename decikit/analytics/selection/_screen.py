"""What the selection filters share: resolving the target and weight, scoring every feature, and the keep rule."""
import math
from collections.abc import Sequence

import polars as pl

from decikit.analytics._pandas import series_from_pandas
from decikit.analytics.binning import QuantileBinning, fit_bins
from decikit.analytics.metrics import gini, iv, psi
from decikit.types.bins import SpecialCode
from decikit.types.data_frame import PandasDataFrame, PandasSeries, PolarsDataFrame, PolarsLazyFrame, PolarsSeries

FrameLike = PolarsLazyFrame | PolarsDataFrame | PandasDataFrame

ColumnLike = str | PolarsSeries | PandasSeries
"""A column given by name in its frame, or as a Series."""

SCORE_COLUMNS = ("iv", "gini", "psi", "missing_share")

_CATEGORICAL = (pl.String, pl.Categorical, pl.Enum, pl.Boolean)


def as_polars(frame: FrameLike) -> pl.DataFrame:
    """`frame` as an eager polars frame."""
    if isinstance(frame, PolarsLazyFrame):
        return frame.collect()
    if isinstance(frame, PandasDataFrame):
        return pl.from_pandas(frame)
    return frame


def resolve_column(data: pl.DataFrame, column: ColumnLike, role: str) -> tuple[pl.Series, list[str]]:
    """The Series `column` stands for, and the names of `data`'s columns it occupies.

    A name must be a column of `data`; a Series must have one value per row. A Series
    named like a column of `data` occupies that column, so it is not scored.
    """
    if isinstance(column, str):
        if column not in data.columns:
            raise ValueError(f"{role} column '{column}' is not in the frame. Available columns: {data.columns}.")
        return data[column], [column]
    series = series_from_pandas(column, role) if isinstance(column, PandasSeries) else column
    if series.len() != data.height:
        raise ValueError(f"{role} has {series.len()} values but the frame has {data.height} rows.")
    return series, [series.name] if series.name in data.columns else []


def resolve_target(data: pl.DataFrame, target: ColumnLike) -> tuple[pl.Series, list[str]]:
    series, names = resolve_column(data, target, "target")
    return (series.cast(pl.Int8) if series.dtype == pl.Boolean else series), names


def resolve_weight(data: pl.DataFrame, weight: ColumnLike | None) -> tuple[pl.Series | None, list[str]]:
    if weight is None:
        return None, []
    series, names = resolve_column(data, weight, "weight")
    return series.cast(pl.Float64).fill_nan(None).fill_null(0.0).alias("weight"), names


def score_frame(
    data: pl.DataFrame,
    features: Sequence[str],
    target: pl.Series | None,
    weight: pl.Series | None,
    baseline: pl.DataFrame | None,
    current: pl.DataFrame | None,
    baseline_weight: pl.Series | None,
    current_weight: pl.Series | None,
    n_bins: int,
    special_values: Sequence[SpecialCode] | None,
    metrics: Sequence[str] = SCORE_COLUMNS,
) -> pl.DataFrame:
    """One row of scores per feature in `features`; metrics not in `metrics` are null."""
    method = QuantileBinning(n_bins)
    rows = []
    for name in features:
        feature = data[name].alias(name)
        row: dict[str, float | None] = dict.fromkeys(SCORE_COLUMNS)
        if "missing_share" in metrics:
            row["missing_share"] = _missing_share(feature, weight)
        if target is not None and "iv" in metrics and _scorable(feature, weight):
            row["iv"] = _finite(iv(feature, target, fit_bins(feature, target, method, special_values, weight),
                                   weight))
        if target is not None and "gini" in metrics and feature.dtype.is_numeric():
            row["gini"] = _finite(abs(gini(target, feature.fill_nan(None), weight)))
        if "psi" in metrics and current is not None:
            reference = data if baseline is None else baseline
            if name in reference.columns and name in current.columns:
                row["psi"] = _psi(reference[name], current[name], method, special_values, baseline_weight,
                                  current_weight)
        rows.append({"feature": name, **row})
    schema = {"feature": pl.String, **dict.fromkeys(SCORE_COLUMNS, pl.Float64)}
    return pl.DataFrame(rows, schema=schema)


def unscored(frame: pl.DataFrame, columns: Sequence[str], metric: str) -> set[str]:
    """The `columns` whose dtype `metric` cannot score; a selection passes them through."""
    def scoreable(dtype: pl.DataType) -> bool:
        # A Null column is all missing, not of a type that cannot be binned, so its null score drops it.
        return dtype.is_numeric() if metric == "gini" else dtype.is_numeric() or dtype in (*_CATEGORICAL, pl.Null)
    return {c for c in columns if not scoreable(frame.schema[c])}


def passes(score: float | None, minimum: float | None, maximum: float | None) -> bool:
    """Whether a score is finite and within the inclusive bounds."""
    if score is None or not math.isfinite(score):
        return False
    return (minimum is None or score >= minimum) and (maximum is None or score <= maximum)


def scores(
    data: pl.DataFrame,
    target: ColumnLike,
    weight: ColumnLike | None,
    baseline: FrameLike | None,
    current: FrameLike | None,
    n_bins: int,
    special_values: Sequence[SpecialCode] | None,
) -> pl.DataFrame:
    target_series, target_names = resolve_target(data, target)
    weight_series, weight_names = resolve_weight(data, weight)
    features = [c for c in data.columns if c not in {*target_names, *weight_names}]
    return score_frame(
        data, features, target_series, weight_series,
        None if baseline is None else as_polars(baseline), None if current is None else as_polars(current),
        None, None, n_bins, special_values,
    )


def _scorable(feature: pl.Series, weight: pl.Series | None) -> bool:
    """Whether `fit_bins` can bin the feature and it has a value to bin in a row that counts."""
    if not (feature.dtype.is_numeric() or feature.dtype in _CATEGORICAL):
        return False
    missing = _missing(feature)
    return not (missing if weight is None else missing | (weight == 0)).all()


def _psi(
    baseline: pl.Series,
    current: pl.Series,
    method: QuantileBinning,
    special_values: Sequence[SpecialCode] | None,
    baseline_weight: pl.Series | None,
    current_weight: pl.Series | None,
) -> float | None:
    if not _scorable(baseline, baseline_weight) or current.len() == 0:
        return None
    bins = fit_bins(baseline, None, method, special_values, baseline_weight)
    return _finite(psi(baseline.alias("baseline"), current.alias("current"), bins, baseline_weight, current_weight))


def _missing(feature: pl.Series) -> pl.Series:
    """Whether each value is null or NaN."""
    missing = feature.is_null()
    return missing | feature.is_nan() if feature.dtype.is_float() else missing


def _missing_share(feature: pl.Series, weight: pl.Series | None) -> float | None:
    missing = _missing(feature)
    total = float(feature.len() if weight is None else weight.sum())
    if not total:
        return None
    return float((missing.cast(pl.Float64) * (1.0 if weight is None else weight)).sum()) / total


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None
