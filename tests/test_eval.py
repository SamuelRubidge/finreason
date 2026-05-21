"""Eval-harness metrics and reproducibility.

These tests pin down two things that would otherwise be easy to break
silently: the Brier-score math and the date-sampling determinism.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from finreason import eval as eval_module
from finreason.eval import _aggregate, sample_eval_dates
from finreason.schema import EvalRow


def _row(p_up: float, realized_pct: float) -> EvalRow:
    return EvalRow(
        as_of="2024-01-15",
        ticker="ANY",
        p_up=p_up,
        direction="up" if p_up >= 0.5 else "down",
        expected_return_pct=0.0,
        realized_return_pct=realized_pct,
        correct=(realized_pct > 0) == (p_up >= 0.5),
    )


def test_brier_of_constant_half_predictor_is_0_25() -> None:
    rows = [_row(0.5, +1.0), _row(0.5, -1.0), _row(0.5, +0.5), _row(0.5, -0.5)]
    m = _aggregate(rows, horizon_days=5)
    assert m["brier"] == pytest.approx(0.25)


def test_brier_of_perfect_calibrated_oracle_is_zero() -> None:
    rows = [_row(1.0, +1.0), _row(0.0, -1.0), _row(1.0, +0.5), _row(0.0, -0.5)]
    m = _aggregate(rows, horizon_days=5)
    assert m["brier"] == pytest.approx(0.0)


def test_hit_rate_matches_direction_correctness() -> None:
    rows = [_row(0.7, +1.0), _row(0.6, -1.0), _row(0.4, -0.5)]  # 2 of 3 directional calls correct
    m = _aggregate(rows, horizon_days=5)
    assert m["hit_rate"] == pytest.approx(2 / 3)


def test_sample_eval_dates_is_reproducible(patch_yfinance: pd.DataFrame, monkeypatch) -> None:
    """Same seed -> same dates. Different seed -> usually different dates."""
    # Pin "today" so the sampling window is deterministic regardless of when CI runs.
    fixed_today = dt.date(2024, 12, 31)

    class _FixedDate(dt.date):
        @classmethod
        def today(cls) -> dt.date:  # type: ignore[override]
            return fixed_today

    monkeypatch.setattr(eval_module.dt, "date", _FixedDate)

    a = sample_eval_dates("ANY", n=5, horizon_days=5, seed=42)
    b = sample_eval_dates("ANY", n=5, horizon_days=5, seed=42)
    c = sample_eval_dates("ANY", n=5, horizon_days=5, seed=99)
    assert a == b
    assert a != c
    assert len(a) == 5


def test_sampled_dates_are_non_overlapping(patch_yfinance: pd.DataFrame, monkeypatch) -> None:
    """Consecutive sampled dates must be at least ``horizon_days`` trading
    days apart so forward-return windows don't overlap (Sharpe i.i.d.)."""
    monkeypatch.setattr(
        eval_module.dt, "date",
        type("_D", (dt.date,), {"today": classmethod(lambda cls: dt.date(2024, 12, 31))}),
    )
    dates = sample_eval_dates("ANY", n=10, horizon_days=5, seed=7)
    full = patch_yfinance.index.normalize().date.tolist()
    idx = [full.index(d) for d in dates]
    gaps = [j - i for i, j in zip(idx, idx[1:])]
    assert all(g >= 5 for g in gaps), gaps


def test_score_row_realized_zero_is_unscored() -> None:
    """``realized == 0`` is ambiguous; neither side should be credited."""
    from finreason.eval import _score_row

    row = _score_row(
        p_up=0.7, realized=0.0, direction="up",
        ticker="ANY", as_of=dt.date(2024, 1, 15), expected_pct=0.0,
    )
    assert row.correct is None


def test_brier_excludes_ambiguous_realized_zero_rows() -> None:
    """``brier`` and ``hit_rate`` must use the same scored subset.

    Earlier, realized==0 was excluded from hit-rate (via ``correct is None``)
    but silently labeled ``y=0`` for Brier, which favored "down" calls.
    Now both metrics exclude the ambiguous row.
    """
    rows = [
        _row(0.8, +1.0),  # confident up, correct  -> brier (0.8-1)^2 = 0.04
        _row(0.2, -1.0),  # confident down, correct -> brier (0.2-0)^2 = 0.04
        EvalRow(  # realized=0 -> correct=None, must be excluded from both
            as_of="2024-01-15", ticker="ANY",
            p_up=0.9, direction="up",
            expected_return_pct=0.0, realized_return_pct=0.0,
            correct=None,
        ),
    ]
    m = _aggregate(rows, horizon_days=5)
    assert m["brier"] == pytest.approx((0.04 + 0.04) / 2)
    assert m["hit_rate"] == pytest.approx(1.0)


def test_aggregate_handles_all_ambiguous_rows() -> None:
    """All-ambiguous input must produce ``brier=None``, not a crash."""
    rows = [
        EvalRow(as_of="2024-01-15", ticker="ANY", p_up=0.5, direction="flat",
                expected_return_pct=0.0, realized_return_pct=0.0, correct=None),
    ]
    m = _aggregate(rows, horizon_days=5)
    assert m["brier"] is None
    assert m["hit_rate"] is None


def test_bootstrap_ci_brackets_point_estimate() -> None:
    from finreason.eval import _bootstrap_ci

    rng = np.random.default_rng(0)
    vals = rng.normal(0.2, 0.1, size=200)
    ci = _bootstrap_ci(vals, n_iter=1000, seed=0)
    assert ci is not None
    lo, hi = ci
    assert lo < float(vals.mean()) < hi
    # Trivial samples produce no CI.
    assert _bootstrap_ci(np.array([0.5])) is None
