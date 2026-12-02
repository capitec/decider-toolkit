import numpy as np
import polars as pl
import pytest


@pytest.fixture
def scored() -> dict[str, pl.Series]:
    """The sample Credit Crate's reference numbers were computed on (numpy seed 7)."""
    rng = np.random.default_rng(7)
    x = np.round(rng.normal(650, 90, 400), 1)
    bad = (rng.random(400) < 1 / (1 + np.exp((x - 620) / 45))).astype(int)
    current = np.round(rng.normal(670, 100, 400), 1)
    return {"score": pl.Series("score", x), "bad": pl.Series("bad", bad),
            "pd": pl.Series("pd", np.round(1 / (1 + np.exp((x - 620) / 45)), 2)), "current": pl.Series("score", current)}
