"""Shared fixtures.

The fake_prices fixture lets every test run with deterministic, synthetic
OHLCV data and zero network calls. This is the single most important
piece of test plumbing in the project: it lets us assert behavior
(point-in-time correctness, Brier math, agent dispatch) without ever
touching yfinance, which would otherwise be flaky and slow.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finreason import data as data_module


@pytest.fixture
def fake_prices() -> pd.DataFrame:
    """Deterministic synthetic daily OHLCV — ~2 years of business days."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=520, freq="B").normalize()
    n = len(idx)
    rets = rng.normal(0.0005, 0.015, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    df = pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.002, n)),
            "High": close * (1 + np.abs(rng.normal(0, 0.005, n))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.005, n))),
            "Close": close,
            "Volume": rng.integers(int(1e6), int(1e8), n).astype(float),
        },
        index=idx,
    )
    return df


@pytest.fixture
def patch_yfinance(monkeypatch: pytest.MonkeyPatch, fake_prices: pd.DataFrame) -> pd.DataFrame:
    """Replace ``data.full_history`` with a deterministic in-memory pull.

    We bypass the lru_cache by patching the underlying name in the module
    and clearing the cache on entry/exit so other tests start clean.
    """
    data_module.full_history.cache_clear()
    monkeypatch.setattr(data_module, "full_history", lambda ticker: fake_prices.copy())
    yield fake_prices
    # `monkeypatch` undoes the attribute swap automatically; we just need
    # to clear whatever the real lru_cache might have accumulated.
    try:
        data_module.full_history.cache_clear()
    except AttributeError:
        pass
