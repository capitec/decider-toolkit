import numpy as np
import polars as pl
import pytest

N = 400


def _populations() -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(0)
    score = rng.normal(700, 60, N)
    default = (rng.random(N) < 1 / (1 + np.exp((score - 700) / 40))).astype(int)
    credit = pl.DataFrame({
        "account_id": np.arange(N),
        "credit_score": score,
        "utilisation": np.clip(default * 0.25 + rng.random(N), 0, 1),
        "noise": rng.random(N),
        "default": default,
    })
    later = pl.DataFrame({
        "account_id": np.arange(N, 2 * N),
        "credit_score": rng.normal(700, 60, N),
        "utilisation": rng.uniform(0.3, 0.9, N),
        "noise": rng.random(N),
        "default": rng.integers(0, 2, N),
    })
    return credit, later


@pytest.fixture
def credit() -> pl.DataFrame:
    """400 accounts; `default` follows `credit_score`, `utilisation` is noisier and `noise` is unrelated."""
    return _populations()[0]


@pytest.fixture
def later_credit() -> pl.DataFrame:
    """A later population: `credit_score` and `noise` are stable, `utilisation` has shifted."""
    return _populations()[1]
