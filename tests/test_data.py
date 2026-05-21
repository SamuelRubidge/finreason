"""Point-in-time discipline is the load-bearing invariant of this project.

If these tests fail, the whole eval harness is suspect.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from finreason import data
from finreason.data import InsufficientDataError


def test_price_history_excludes_data_after_as_of(patch_yfinance: pd.DataFrame) -> None:
    """No row in the returned window may be dated after ``as_of``."""
    as_of = dt.date(2024, 6, 14)
    window = data.price_history("ANY", as_of, lookback_days=60)
    assert not window.empty
    assert window.index.max() <= pd.Timestamp(as_of)


def test_price_history_lookback_bound(patch_yfinance: pd.DataFrame) -> None:
    """``lookback_days`` caps the number of returned rows."""
    window = data.price_history("ANY", "2024-06-14", lookback_days=30)
    assert len(window) <= 30


def test_realized_forward_return_uses_only_future_data(patch_yfinance: pd.DataFrame) -> None:
    """Realized return must be (P[t+h] / P[t]) - 1, computed from forward data only."""
    full = patch_yfinance
    as_of = dt.date(2024, 1, 15)
    realized = data.realized_forward_return("ANY", as_of, horizon_days=5)

    # Independently compute the expected value from the fixture frame.
    p0 = float(full.loc[full.index <= pd.Timestamp(as_of), "Close"].iloc[-1])
    p1 = float(full.loc[full.index > pd.Timestamp(as_of), "Close"].iloc[4])
    assert realized is not None
    assert realized == pytest_approx((p1 / p0) - 1.0)


def test_realized_forward_return_none_when_horizon_runs_past_data(patch_yfinance: pd.DataFrame) -> None:
    """When ``as_of`` is too close to the end of history, return None (no lookahead allowed)."""
    last_date = patch_yfinance.index.max().date()
    assert data.realized_forward_return("ANY", last_date, horizon_days=5) is None


def test_price_history_raises_insufficient_when_as_of_before_history(
    patch_yfinance: pd.DataFrame,
) -> None:
    """The user-visible bug: ``as_of=2010-01-01`` used to return an empty
    DataFrame and silently propagate to a neutral forecast. It must now
    raise a typed error the API layer can convert to a 400."""
    import pytest

    with pytest.raises(InsufficientDataError):
        data.price_history("ANY", dt.date(2010, 1, 1), lookback_days=30)


def test_available_range_matches_fixture(patch_yfinance: pd.DataFrame) -> None:
    earliest, latest = data.available_range("ANY")
    assert earliest == patch_yfinance.index.min().date()
    assert latest == patch_yfinance.index.max().date()


def test_recent_news_keeps_newest_before_as_of(monkeypatch) -> None:
    """We must return the n items *closest to* (and ≤) ``as_of``, not the oldest.

    Bug being guarded against: a naive ``take first n that pass`` loop returns
    whatever order the upstream provides, which biases toward the oldest items
    when ``as_of`` is historical.
    """
    raw = [
        {"title": "old-1", "providerPublishTime": int(dt.datetime(2024, 1, 5).timestamp())},
        {"title": "old-2", "providerPublishTime": int(dt.datetime(2024, 1, 8).timestamp())},
        {"title": "near", "providerPublishTime": int(dt.datetime(2024, 6, 13).timestamp())},
        {"title": "future", "providerPublishTime": int(dt.datetime(2024, 7, 1).timestamp())},
    ]

    class _Ticker:
        def __init__(self, _): pass
        news = raw

    monkeypatch.setattr(data.yf, "Ticker", _Ticker)
    items = data.recent_news("ANY", dt.date(2024, 6, 14), n=2)
    titles = [i.title for i in items]
    assert titles == ["near", "old-2"], titles  # newest-first, future excluded


# --- tiny helper ----------------------------------------------------------


def pytest_approx(v: float) -> object:
    """Avoid a pytest import collision; keeps the test file flat."""
    import pytest

    return pytest.approx(v, rel=1e-9, abs=1e-12)
