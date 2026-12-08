from __future__ import annotations

import typing as t

from decikit._utils.optional_imports import wrap_import_errors


def _altair():
    with wrap_import_errors():
        import altair
    return altair


class PlotBuilder:
    """A Vega-Lite plot built from a table, one layer at a time.

    `table` is a polars DataFrame, anything else Altair accepts, or a list of
    row dicts. `x` and `y` are column names, optionally with an Altair type
    suffix (`"bin:N"`) or an `altair` channel object; extra keyword arguments
    are further encoding channels (`color`, `tooltip`, `xOffset`, ...).

    Examples
    --------
    ```python
    (PlotBuilder(table)
        .add_bar_plot(x="bin", y="count_share")
        .add_line_plot(x="bin", y="woe", secondary_axis=True)
        .add_title("income")
        .save("income.html"))
    ```
    """

    def __init__(self, table: t.Any):
        alt = _altair()
        self._base = alt.Chart(alt.Data(values=table) if isinstance(table, list) else table)
        self._layers: list[t.Any] = []
        self._secondary = False
        self._title: str | None = None

    def add_bar_plot(self, x: t.Any, y: t.Any, **encode: t.Any) -> PlotBuilder:
        """Add a bar layer of `y` against `x`."""
        self._layers.append(self._base.mark_bar().encode(x=x, y=y, **encode))
        return self

    def add_line_plot(self, x: t.Any, y: t.Any, secondary_axis: bool = False, **encode: t.Any) -> PlotBuilder:
        """Add a line layer; with `secondary_axis=True` it gets its own y scale and axis, on the right."""
        if secondary_axis:
            alt = _altair()
            y = alt.Y(y, axis=alt.Axis(orient="right")) if isinstance(y, str) else y
            self._secondary = True
        self._layers.append(self._base.mark_line().encode(x=x, y=y, **encode))
        return self

    def add_title(self, title: str) -> PlotBuilder:
        """Set the plot title."""
        self._title = title
        return self

    def chart(self) -> t.Any:
        """The Altair chart: the layer itself when there is one, else all layers on one plot."""
        if not self._layers:
            raise ValueError("add a plot before building the chart")
        if len(self._layers) == 1:
            chart = self._layers[0]
        else:
            chart = _altair().layer(*self._layers)
            if self._secondary:
                chart = chart.resolve_scale(y="independent")
        return chart.properties(title=self._title) if self._title else chart

    def to_dict(self) -> dict[str, t.Any]:
        """The Vega-Lite spec."""
        return self.chart().to_dict()

    def save(self, path: str) -> None:
        """Write the plot to `path`: `.html` for a page, `.json` for the Vega-Lite spec."""
        self.chart().save(path)
