from typing import TYPE_CHECKING, Literal, ParamSpec, TypeVar

import polars as pl

__all__ = [
    "AnyColumn", "AnyColumnName", "Column", "ColumnExpr", "ColumnT", "Environment", "Expr", "Frame", "FrameName",
    "FrameT", "IntoColumn", "IntoColumnExpr", "IntoExpr", "Missing", "P", "PandasDataFrame", "PandasSeries",
    "PolarsDataFrame", "PolarsExpr", "PolarsLazyFrame", "PolarsSeries", "PolarsStruct", "R", "Series", "SeriesT",
    "SparkDataFrame",
]

class Missing:
    """Placeholder standing in for a type from an absent optional package.

    Subclasses are used as types, not values: they appear in `|`
    unions, `TypeVar` constraints and `isinstance` checks. Nothing can
    ever be an instance of one, so those checks are simply always
    `False` while the package is not installed.
    """

    package = ""

    def __init__(self, *_: object, **__: object) -> None:
        raise ImportError(
            f"{self.package} is not installed. To use its types, "
            f" install it: pip install {self.package.lower()}"
        )

    def __repr__(self) -> str:
        return "<MISSING>"


if TYPE_CHECKING:
    import pandas as pd
    import pyspark as ps
else:
    try:
        import pandas as pd
    except ImportError:

        class _MissingPandas(Missing):
            package = "pandas"

        class DataFrame(_MissingPandas): ...

        class Series(_MissingPandas): ...

        class Pandas:
            pass

        pd = Pandas()
        pd.DataFrame, pd.Series = DataFrame, Series

    try:
        import pyspark as ps
    except ImportError:

        class _MissingPySpark(Missing):
            package = "PySpark"

        class PySparkSQl:
            class DataFrame(_MissingPySpark): ...

            class Column(_MissingPySpark): ...

        class PySpark:
            sql = PySparkSQl()

        ps = PySpark()


# =======================================
# General Types
# =======================================

P = ParamSpec("P")
R = TypeVar("R")


# =======================================
# Settings
# =======================================

Environment = Literal["dev", "prd"]
"""
Type alias for supported runtime environments.

Values are `dev` for development and `prd` for production.
"""


# =======================================
# Data Frame Frameworks
# =======================================

PandasDataFrame = pd.DataFrame
"""
Type alias for [`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html).
"""

PandasSeries = pd.Series
"""
Type alias for [`pandas.Series`](https://pandas.pydata.org/docs/reference/api/pandas.Series.html).
"""

PolarsDataFrame = pl.DataFrame
"""
Type alias for [`polars.DataFrame`](https://docs.pola.rs/api/python/stable/reference/dataframe/index.html).
"""

PolarsLazyFrame = pl.LazyFrame
"""
Type alias for [`polars.LazyFrame`](https://docs.pola.rs/api/python/stable/reference/lazyframe/index.html).
"""

PolarsSeries = pl.Series
"""
Type alias for [`polars.Series`](https://docs.pola.rs/api/python/stable/reference/series/index.html).
"""

Expr = pl.Expr
"""
Type alias for [`polars.Expr`](https://docs.pola.rs/api/python/stable/reference/expressions/index.html).
"""

PolarsExpr = pl.Expr
"""
Type alias for [`polars.Expr`](https://docs.pola.rs/api/python/stable/reference/expressions/index.html).
"""


PolarsStruct = pl.Struct
"""
Type alias for [`polars.Struct`](https://docs.pola.rs/api/python/stable/reference/datatypes/index.html).
"""

SparkDataFrame = ps.sql.DataFrame
"""
Type alias for [`pyspark.sql.DataFrame`](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/dataframe.html).
"""

Column = ps.sql.Column

"""
Type alias for [`pyspark.sql.Column`](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/column.html).
"""


# == Union Types =======================================
IntoExpr = Expr | PolarsSeries | str

IntoColumn = Column | str

ColumnExpr = Column | Expr

IntoColumnExpr = ColumnExpr | str

Series = PolarsSeries | PandasSeries

AnyColumn = ColumnExpr | Series


Frame = PandasDataFrame | PolarsDataFrame | PolarsLazyFrame | SparkDataFrame

FrameName = Literal["pandas", "spark", "polars", "polars_lazy"]
"""
Type alias for supported DataFrame backend names.

| FrameName | Maps To |
| --- | --- |
| 'pandas' | `PandasDataFrame` |
| 'spark' | `SparkDataFrame` |
| 'polars' | `PolarsDataFrame` |
| 'polars_lazy' | `PolarsLazyFrame` |
"""

# == Literal Types =======================================


AnyColumnName = Literal["pandas", "spark", "polars", "polars_expr", "spark_column"]


# == Generic Types ======================================


FrameT = TypeVar(
    "FrameT", PolarsDataFrame, PolarsLazyFrame, PandasDataFrame, SparkDataFrame
)

ColumnT = TypeVar("ColumnT", PandasSeries, PolarsSeries, Expr, Column)

SeriesT = TypeVar("SeriesT", PandasSeries, PolarsSeries, Expr)
