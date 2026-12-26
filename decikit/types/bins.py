from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, Sequence, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from decikit._utils.optional_imports import read_document, wrap_import_errors
from decikit.types.exact import EXACT
from decikit.types.variables import MISSING_VALUE, SpecialValue

__all__ = ["Bin", "Bins", "Category", "NanHandling", "ScoredBin", "ScoredBins", "SpecialCode"]

Category = Annotated[str | int | float, EXACT]
_Number = Annotated[float, EXACT]
SpecialCode = int | float | str | SpecialValue
"""A special value as `Bins.from_cuts` takes it: a raw code such as `-999`, or a `SpecialValue`."""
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
        Bins.load("bins/income.json") == bins   # True after bins.save(...)
        ```
        """
        if isinstance(source, str) and source.lstrip().startswith("{"):
            return cls.model_validate_json(source)
        return cls.model_validate(source if isinstance(source, Mapping) else read_document(Path(source)))


class Bin(_Document):
    """One bucket of a feature: an interval, a group of categories, or one special value.

    An interval has `lower_bound` and `upper_bound`, either `None` for open. Which
    end belongs to the bin is the `closed` of its `Bins`.

    Examples
    --------
    ```python
    Bin(upper_bound=25)                         # up to 25
    Bin(categories=("gold", "platinum"))
    Bin(special=MISSING_VALUE, label="missing")
    ```
    """

    label: str | None = None
    lower_bound: _Number | None = None
    upper_bound: _Number | None = None
    categories: tuple[Category, ...] | None = None
    special: SpecialValue | None = None
    woe: _Number | None = None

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
        if None not in (self.lower_bound, self.upper_bound) and self.lower_bound >= self.upper_bound:
            raise ValueError(f"lower_bound {self.lower_bound} must be below upper_bound {self.upper_bound}")
        return self


class ScoredBin(Bin):
    """A `Bin` with its WOE and points; every field is set.

    Examples
    --------
    ```python
    ScoredBin(upper_bound=25, woe=-0.4, points=12)
    ```
    """

    woe: _Number
    points: _Number


class Bins(_Document):
    """The ordered bins of one feature, checked when built and immutable after.

    Interval bins must run in order from open to open with no gap or overlap, so
    every number falls in exactly one; a category or special code is in one bin
    only. `closed="right"` gives (1, 5], `"left"` gives [1, 5).

    Examples
    --------
    ```python
    bins = Bins(feature="age", bins=[Bin(upper_bound=25), Bin(lower_bound=25),
                                     Bin(special=MISSING_VALUE)])
    bins.save("age.json"); Bins.load("age.json") == bins   # True
    ```
    """

    feature: str | None = None
    bins: tuple[Bin, ...] = Field(min_length=1)
    closed: Literal["right", "left"] = "right"

    @model_validator(mode="after")
    def _tile(self) -> Bins:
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
                  feature: str | None = None) -> Bins:
        """The bins of interior cut points: `len(cuts) + 1` intervals, one bin per special value, and `missing`.

        Interval labels read as Polars `cut` writes them, `(-inf, 600]` for `closed="right"`.
        A special value is matched exactly, before any interval, so `-999` never shares a
        bin with real values. The codes `-999` and `"-999"` can be given together, for a column
        of either kind; the second is labelled `-999 (text)`. The `missing` bin holds nulls. The
        cuts are sorted and de-duplicated; the list passed in is not changed.

        Examples
        --------
        ```python
        Bins.from_cuts([25, 40], special_values=[-999])
        # (-inf, 25], (25, 40], (40, inf], -999, missing
        ```
        """
        edges = sorted(set(float(c) for c in cuts))
        if labels is not None and len(labels) != len(edges) + 1:
            raise ValueError(f"{len(edges)} cuts make {len(edges) + 1} interval bins, but {len(labels)} labels were given")
        bounds = [None, *edges, None]
        intervals = [Bin(label=None if labels is None else labels[i], lower_bound=lo, upper_bound=hi)
                     for i, (lo, hi) in enumerate(zip(bounds, bounds[1:]))]
        return cls(feature=feature, closed=closed, bins=_labelled([*intervals, *_special_bins(special_values)], closed))

    @classmethod
    def from_categories(cls, groups: Sequence[Category | Sequence[Category]],
                        special_values: Sequence[SpecialCode] | None = None, *,
                        labels: Sequence[str] | None = None, feature: str | None = None) -> Bins:
        """The bins of a categorical feature: one bin per group of levels, one per special value, and `missing`.

        A group is one level or a list of levels; its label is the levels joined by `, `. When another bin
        already has a label, what the bin holds is added to it: the null bin is `missing (null)` beside a
        level `missing`, the special value `-999` is `-999 (number)` beside a level `"-999"`, and the group
        of `a` and `b` is `a, b (group)` beside a level `a, b`. A label you chose (`labels`, or the name of
        a `SpecialValue`) is never changed.

        Examples
        --------
        ```python
        Bins.from_categories(["gold", ["silver", "bronze"]])
        # gold, (silver, bronze), missing
        ```
        """
        groups = [(g,) if isinstance(g, (str, int, float)) else tuple(g) for g in groups]
        if labels is not None and len(labels) != len(groups):
            raise ValueError(f"{len(groups)} groups but {len(labels)} labels were given")
        bins = [Bin(label=None if labels is None else labels[i], categories=g) for i, g in enumerate(groups)]
        return cls(feature=feature, bins=_labelled([*bins, *_special_bins(special_values)], "right"))

    @property
    def labels(self) -> tuple[str, ...]:
        """The label of every bin, in order; a bin without one is labelled as `from_cuts` and `from_categories` do."""
        return tuple(_labels(self.bins, self.closed))

    def with_woe(self, woe: Sequence[float]) -> Bins:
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


def _values(bins: Bins, to: str) -> list[Any]:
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


def _missing_index(bins: Bins) -> int | None:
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
    if b.special is not None:
        return b.special.name
    if b.categories:
        return ", ".join(map(str, b.categories))
    return _interval_label(b.lower_bound, b.upper_bound, closed)


def _holds(b: Bin) -> str:
    if b.kind == "interval":
        return "interval"
    if b.categories and len(b.categories) > 1:
        return "group"
    value = b.categories[0] if b.categories else b.special.code
    return "null" if value is None else "text" if isinstance(value, str) else "number"


def _labels(bins: Sequence[Bin], closed: Literal["right", "left"]) -> list[str]:
    """The label of every bin; a bin without one gets its default, marked with what it holds if that is taken."""
    labels = [b.label for b in bins]
    used = set(labels)
    if None not in used:
        return labels
    # Groups come last, so a level is labelled with its own name.
    for i in sorted(range(len(bins)), key=lambda i: len(bins[i].categories or ()) > 1):
        if labels[i] is None:
            label = _label(bins[i], closed)
            while label in used:
                label += f" ({_holds(bins[i])})"
            used.add(label)
            labels[i] = label
    return labels


def _labelled(bins: Sequence[Bin], closed: Literal["right", "left"]) -> list[Bin]:
    return [b.model_copy(update={"label": label}) for b, label in zip(bins, _labels(bins, closed))]


def _special_bins(special_values: Sequence[SpecialCode] | None) -> list[Bin]:
    """One bin per special value, and the null bin; only a `SpecialValue` the user named has its label set."""
    bins = [Bin(label=v.name, special=v) if isinstance(v, SpecialValue) else
            Bin(special=SpecialValue(name=_edge(v, "upper") if isinstance(v, (int, float)) else str(v), code=v))
            for v in special_values or ()]
    if not any(b.special.code is None for b in bins):
        bins.append(Bin(special=MISSING_VALUE))
    return bins


class ScoredBins(Bins):
    """The scored bins of one feature, the scaling they were scored with, and the points for a value in no bin.

    Examples
    --------
    ```python
    ScoredBins(feature="age", pdo=20, base_score=600, base_odds=50, default_points=0,
               bins=[ScoredBin(upper_bound=25, woe=-0.4, points=5), ScoredBin(lower_bound=25, woe=0.3, points=10)])
    ```
    """

    bins: tuple[ScoredBin, ...] = Field(min_length=1)
    pdo: _Number = Field(gt=0)
    base_score: _Number
    base_odds: _Number = Field(gt=0)
    default_points: _Number = 0.0
