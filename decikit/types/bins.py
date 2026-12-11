from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Self, TypeVar
from collections.abc import Iterator, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from decikit._utils.optional_imports import read_document, wrap_import_errors
from decikit.types.variables import MISSING_VALUE, SpecialValue

__all__ = ["Bin", "Bins", "Category", "FeatureBins", "NanHandling", "Scorecard", "SpecialCode"]

Category = str | int | float
SpecialCode = int | float | str | SpecialValue
"""A special value as `FeatureBins.from_cuts` takes it: a raw code such as `-999`, or a `SpecialValue`."""
NanHandling = Literal["missing", "error"]
"""What a NaN input does when bins score it: `"missing"` treats it as a null, `"error"` raises naming the feature."""
T = TypeVar("T", bound="_Document")


class _Document(BaseModel):
    """Frozen, and read and written as JSON or YAML (by file suffix)."""

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")

    def to_json(self) -> str:
        return self.model_dump_json(exclude_none=True, indent=2)

    def to_yaml(self) -> str:
        with wrap_import_errors():
            import yaml
        return yaml.safe_dump(json.loads(self.to_json()), sort_keys=False)

    def save(self, path: str | Path) -> None:
        """Write the file `load` reads: YAML for `.yaml`/`.yml`, else JSON.

        Examples
        --------
        ```python
        bins.save("bins/income.json")
        ```
        """
        path = Path(path)
        path.write_text(self.to_yaml() if path.suffix in (".yaml", ".yml") else self.to_json())

    @classmethod
    def load(cls: type[T], source: str | Path | Mapping[str, Any]) -> T:
        """From a file path (`.json`, `.yaml`, `.yml`), JSON text or a parsed dict.

        Examples
        --------
        ```python
        FeatureBins.load("bins/income.json") == bins   # True after bins.save(...)
        ```
        """
        if isinstance(source, str) and source.lstrip().startswith("{"):
            return cls.model_validate_json(source)
        return cls.model_validate(source if isinstance(source, Mapping) else read_document(Path(source)))


class Bin(_Document):
    """One bucket of a feature: an interval, a group of categories, or one special value.

    An interval has `lower_bound` and `upper_bound`, either `None` for open. Which
    end belongs to the bin is the `closed` of its `FeatureBins`.

    Examples
    --------
    ```python
    Bin(upper_bound=25)                         # up to 25
    Bin(categories=("gold", "platinum"))
    Bin(special=MISSING_VALUE, label="missing")
    Bin(upper_bound=25, woe=-0.4, points=12)    # fitted and scored
    ```
    """

    label: str | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    categories: tuple[Category, ...] | None = None
    special: SpecialValue | None = None
    woe: float | None = None
    points: float | None = None

    @property
    def kind(self) -> Literal["interval", "categories", "special"]:
        return "special" if self.special else "categories" if self.categories else "interval"

    @model_validator(mode="after")
    def _one_kind(self) -> Bin:
        if self.categories is not None and not self.categories:
            raise ValueError("categories is empty; leave it out for an interval bin")
        if self.categories and self.special:
            raise ValueError("a bin holds categories or a special value, not both")
        if self.kind != "interval" and (self.lower_bound is not None or self.upper_bound is not None):
            raise ValueError(f"a {self.kind} bin has no lower_bound or upper_bound")
        if self.lower_bound is not None and self.upper_bound is not None and self.lower_bound >= self.upper_bound:
            raise ValueError(f"lower_bound {self.lower_bound} must be below upper_bound {self.upper_bound}")
        return self


class FeatureBins(_Document):
    """The ordered bins of one feature, checked when built and immutable after.

    Interval bins must run in order from open to open with no gap or overlap, so
    every number falls in exactly one; a category or special code is in one bin
    only. `closed="right"` gives (1, 5], `"left"` gives [1, 5).

    Examples
    --------
    ```python
    age = FeatureBins(feature="age", bins=[Bin(upper_bound=25), Bin(lower_bound=25),
                                           Bin(special=MISSING_VALUE)])
    fit_bins(df["age"], df["bad"])["age"]   # a FeatureBins, from a fitted Bins
    ```
    """

    feature: str | None = None
    bins: tuple[Bin, ...] = Field(min_length=1)
    closed: Literal["right", "left"] = "right"

    @model_validator(mode="after")
    def _tile(self) -> FeatureBins:
        intervals = [(i, b) for i, b in enumerate(self.bins) if b.kind == "interval"]
        if intervals:
            if intervals[0][1].lower_bound is not None:
                raise ValueError(f"bin {intervals[0][0]} must have no lower_bound, or values below it are in no bin")
            if intervals[-1][1].upper_bound is not None:
                raise ValueError(f"bin {intervals[-1][0]} must have no upper_bound, or values above it are in no bin")
            for (i, a), (j, b) in zip(intervals, intervals[1:]):
                if a.upper_bound != b.lower_bound:
                    what = "overlap" if a.upper_bound is None or b.lower_bound is None or a.upper_bound > b.lower_bound else "gap"
                    raise ValueError(f"interval bins {i} and {j} have a {what}: upper_bound {a.upper_bound} "
                                     f"then lower_bound {b.lower_bound}")
        seen: set = set()
        labels: set = set()
        for i, b in enumerate(self.bins):
            if b.label is not None:
                if b.label in labels:
                    raise ValueError(f"label {b.label!r} is on more than one bin")
                labels.add(b.label)
            # A null is `None`, which no category can be.
            for c in (b.special.code,) if b.special else (b.categories or ()):
                if c in seen:
                    raise ValueError(f"{c!r} is in more than one bin (found again in bin {i})")
                seen.add(c)
        return self

    @classmethod
    def from_cuts(cls, cuts: Sequence[float], special_values: Sequence[SpecialCode] | None = None, *,
                  closed: Literal["right", "left"] = "right", labels: Sequence[str] | None = None,
                  feature: str | None = None) -> FeatureBins:
        """The bins of interior cut points: `len(cuts) + 1` intervals, one bin per special value, and `missing`.

        Interval labels read as Polars `cut` writes them, `(-inf, 600]` for `closed="right"`.
        A special value is matched exactly, before any interval, so `-999` never shares a
        bin with real values. The `missing` bin holds nulls. The cuts are sorted and
        de-duplicated; the list passed in is not changed.

        Examples
        --------
        ```python
        FeatureBins.from_cuts([25, 40], special_values=[-999])
        # (-inf, 25], (25, 40], (40, inf], -999, missing
        ```
        """
        edges = sorted(set(float(c) for c in cuts))
        if labels is not None and len(labels) != len(edges) + 1:
            raise ValueError(f"{len(edges)} cuts make {len(edges) + 1} interval bins, but {len(labels)} labels were given")
        bounds = [None, *edges, None]
        intervals = [
            Bin(label=labels[i] if labels is not None else _interval_label(lo, hi, closed), lower_bound=lo, upper_bound=hi)
            for i, (lo, hi) in enumerate(zip(bounds, bounds[1:]))
        ]
        return cls(feature=feature, closed=closed,
                   bins=(*intervals, *_special_bins(special_values, [b.label for b in intervals])))

    @classmethod
    def from_categories(cls, groups: Sequence[Category | Sequence[Category]],
                        special_values: Sequence[SpecialCode] | None = None, *,
                        labels: Sequence[str] | None = None, feature: str | None = None) -> FeatureBins:
        """The bins of a categorical feature: one bin per group of levels, one per special value, and `missing`.

        A group is one level or a list of levels; its label is the levels joined by `, `. The null bin is
        `missing (null)` when a level or special value is already labelled `missing`.

        Examples
        --------
        ```python
        FeatureBins.from_categories(["gold", ["silver", "bronze"]])
        # gold, (silver, bronze), missing
        ```
        """
        groups = [(g,) if isinstance(g, (str, int, float)) else tuple(g) for g in groups]
        if labels is not None and len(labels) != len(groups):
            raise ValueError(f"{len(groups)} groups but {len(labels)} labels were given")
        bins = [Bin(label=labels[i] if labels is not None else ", ".join(map(str, g)), categories=g)
                for i, g in enumerate(groups)]
        return cls(feature=feature, bins=(*bins, *_special_bins(special_values, [b.label for b in bins])))

    @property
    def labels(self) -> tuple[str, ...]:
        """The label of every bin, in order; a bin without one is labelled as `from_cuts` would."""
        return tuple(_label(b, self.closed) for b in self.bins)

    def with_woe(self, woe: Sequence[float]) -> FeatureBins:
        """A copy with each bin's WOE set, in bin order.

        Examples
        --------
        ```python
        fitted = bins.with_woe([-0.4, 0.1, 0.6, 0.0])
        ```
        """
        if len(woe) != len(self.bins):
            raise ValueError(f"{len(self.bins)} bins but {len(woe)} WOE values")
        return self.model_copy(update={"bins": tuple(b.model_copy(update={"woe": float(w)})
                                                     for b, w in zip(self.bins, woe))})

    def with_points(self, points: Sequence[float]) -> FeatureBins:
        """A copy with each bin's points set, in bin order.

        Examples
        --------
        ```python
        scored = fitted.with_points([5, 12, 20, 9])
        ```
        """
        if len(points) != len(self.bins):
            raise ValueError(f"{len(self.bins)} bins but {len(points)} points")
        return self.model_copy(update={"bins": tuple(b.model_copy(update={"points": float(p)})
                                                     for b, p in zip(self.bins, points))})


def _values(bins: FeatureBins, to: str) -> list[Any]:
    """What each bin maps to, in bin order."""
    if to == "index":
        return list(range(len(bins.bins)))
    if to == "bin":
        return list(bins.labels)
    if to == "woe":
        unfitted = [label for label, b in zip(bins.labels, bins.bins) if b.woe is None]
        if unfitted:
            raise ValueError(f"bins {unfitted} have no WOE; fit them with fit_bins(feature, target), or use to='index'")
        return [b.woe for b in bins.bins]
    raise ValueError(f"to must be 'woe', 'bin' or 'index', not {to!r}")


def _missing_index(bins: FeatureBins) -> int | None:
    return next((i for i, b in enumerate(bins.bins) if b.special is not None and b.special.code is None), None)


def _edge(x: float | None, side: Literal["lower", "upper"]) -> str:
    if x is None:
        return "-inf" if side == "lower" else "inf"
    return str(int(x)) if float(x).is_integer() else str(x)


def _interval_label(lo: float | None, hi: float | None, closed: Literal["right", "left"]) -> str:
    if closed == "right":
        return f"({_edge(lo, 'lower')}, {_edge(hi, 'upper')}]"
    return f"[{_edge(lo, 'lower')}, {_edge(hi, 'upper')})"


def _label(b: Bin, closed: Literal["right", "left"]) -> str:
    if b.label is not None:
        return b.label
    if b.special is not None:
        return b.special.name
    if b.categories:
        return ", ".join(map(str, b.categories))
    return _interval_label(b.lower_bound, b.upper_bound, closed)


def _special_bins(special_values: Sequence[SpecialCode] | None, taken: Sequence[str | None]) -> list[Bin]:
    specials = [v if isinstance(v, SpecialValue) else SpecialValue(name=_edge(v, "upper") if isinstance(v, (int, float))
                                                                   else str(v), code=v)
                for v in special_values or ()]
    bins = [Bin(label=v.name, special=v) for v in specials]
    if not any(v.code is None for v in specials):
        # A level or special value may already be called "missing"; the null bin's label gives way.
        label, used = MISSING_VALUE.name, {*taken, *(v.name for v in specials)}
        while label in used:
            label += " (null)"
        bins.append(Bin(label=label, special=MISSING_VALUE))
    return bins


class Bins(_Document, Mapping[str, FeatureBins]):
    """The bins of every feature, by feature name: what `fit_bins` returns, in one object and one file.

    It reads as a dict of `FeatureBins`, so every function that takes `dict[str, FeatureBins]`
    takes a `Bins` too. Each key is its `FeatureBins`' `feature`, filled in when it has none.

    Examples
    --------
    ```python
    bins = fit_bins(df, target="bad")                       # every column but the target
    bins["age"].labels
    bins.save("bins.json"); Bins.load("bins.json") == bins   # True
    Bins.of(FeatureBins.from_cuts([25, 40], feature="age"))  # built by hand
    ```
    """

    features: dict[str, FeatureBins] = Field(min_length=1)

    @field_validator("features")
    @classmethod
    def _named(cls, features: dict[str, FeatureBins]) -> dict[str, FeatureBins]:
        for name, bins in features.items():
            if bins.feature not in (None, name):
                raise ValueError(f"the bins under {name!r} are for feature {bins.feature!r}")
        return {name: bins if bins.feature else bins.model_copy(update={"feature": name})
                for name, bins in features.items()}

    @classmethod
    def of(cls, *bins: FeatureBins, **named: FeatureBins) -> Self:
        """From `FeatureBins` that name their `feature`, and from `FeatureBins` passed by feature name."""
        unnamed = [i for i, b in enumerate(bins) if b.feature is None]
        if unnamed:
            raise ValueError(f"FeatureBins {unnamed} have no feature; pass them by name, e.g. Bins.of(age=bins)")
        features: list[tuple[str, FeatureBins]] = [*((b.feature, b) for b in bins if b.feature is not None),
                                                   *named.items()]
        repeated = sorted({f for f, _ in features if [g for g, _ in features].count(f) > 1})
        if repeated:
            raise ValueError(f"more than one FeatureBins for {repeated}")
        return cls(features=dict(features))

    def __getitem__(self, feature: str) -> FeatureBins:
        return self.features[feature]

    # Deliberate: a Bins iterates as a dict does, over its feature names, where BaseModel yields (field, value)
    # pairs. Pydantic compares, copies and dumps through __dict__, not __iter__, so only `dict(bins)` and `list(bins)`
    # see the difference.
    def __iter__(self) -> Iterator[str]:  # ty: ignore[incompatible-method-override]
        return iter(self.features)

    def __len__(self) -> int:
        return len(self.features)


class Scorecard(Bins):
    """A `Bins` with points in every bin: the scorecard a pipeline scores with.

    `scorecard` fills in the model it was scored from (`pdo`, `base_score`,
    `base_odds`, `intercept` and `coefficients`), and `default_points`, the points
    of a value in no bin, per feature (0 when left out). A scorecard written by
    hand leaves the model fields out.

    Examples
    --------
    ```python
    card = scorecard(bins, coefficients, intercept)
    card.save("scorecard.json"); Scorecard.load("scorecard.json") == card   # True
    Scorecard.of(age=FeatureBins(bins=[Bin(upper_bound=25, points=5), Bin(lower_bound=25, points=10)]))
    ```
    """

    default_points: dict[str, float] = {}
    pdo: float | None = Field(default=None, gt=0)
    base_score: float | None = None
    base_odds: float | None = Field(default=None, gt=0)
    intercept: float | None = None
    coefficients: dict[str, float] | None = None

    @model_validator(mode="after")
    def _scored(self) -> Scorecard:
        for name, bins in self.features.items():
            unscored = [b.label or i for i, b in enumerate(bins.bins) if b.points is None]
            if unscored:
                raise ValueError(f"bins {unscored} of {name!r} have no points")
        if unknown := sorted(set(self.default_points) - set(self.features)):
            raise ValueError(f"default_points for {unknown}, which the scorecard has no bins for")
        model = {"pdo": self.pdo, "base_score": self.base_score, "base_odds": self.base_odds,
                 "intercept": self.intercept, "coefficients": self.coefficients}
        if None in model.values() and any(v is not None for v in model.values()):
            raise ValueError(f"set all of {list(model)} or none; missing {[k for k, v in model.items() if v is None]}")
        if self.coefficients is not None and set(self.coefficients) != set(self.features):
            raise ValueError("coefficients must be given for exactly the scorecard's features")
        return self
