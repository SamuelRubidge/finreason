"""Backtest-style evaluation harness.

We sample ``n`` random historical trading dates (with enough forward data
to realize the horizon), run an agent at each point-in-time, and score
the forecasts. Both data access and tool calls are routed through the
same point-in-time-safe path the agent uses live, so the harness is a
true replay rather than a different code path.

Metrics:
  - hit_rate              : fraction of correct directional calls.
  - brier                 : mean (p_up - y)^2 where y in {0,1}, on the same
                            directional, non-flat subset as hit_rate.
                            Lower is better; constant p_up=0.5 -> null.
  - mean_signed_return    : average realized return * sign(p_up - 0.5).
  - sharpe_signal         : annualized Sharpe of a position-sized strategy
                            with weight (2*p_up - 1) in [-1, 1]. Rewards
                            calibration, not just accuracy.

Failed samples are explicitly recorded in ``EvalReport.errors`` rather
than dropped silently — a research harness that swallows samples without
trace is a correctness problem, not a style one.
"""

from __future__ import annotations

import datetime as dt
import random
import zlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from . import data
from .schema import EvalFailure, EvalReport, EvalRow


# ---------- sampling --------------------------------------------------------


def _trading_dates(ticker: str, start: dt.date, end: dt.date) -> list[dt.date]:
    df = data.full_history(ticker)
    mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
    return [d.date() for d in df.index[mask]]


def _ticker_seed(seed: int, ticker: str) -> int:
    # Stable per-ticker seed so different tickers sample different dates.
    # Python's hash() is salted across processes, so use crc32 instead.
    return (int(seed) ^ zlib.crc32(ticker.encode())) & 0xFFFFFFFF


def sample_eval_dates(
    ticker: str,
    n: int,
    horizon_days: int,
    end_buffer_days: int = 10,
    lookback_years: int = 2,
    seed: int = 0,
) -> list[dt.date]:
    """Pick ``n`` random trading dates spaced at least one horizon apart.

    Non-overlap matters because the Sharpe-like metric in :func:`_aggregate`
    treats samples as i.i.d.; overlapping forward-return windows would
    correlate samples and inflate the apparent Sharpe.
    """
    today = dt.date.today()
    end = today - dt.timedelta(days=end_buffer_days + horizon_days)
    start = today - dt.timedelta(days=int(365 * lookback_years))
    dates = _trading_dates(ticker, start, end)
    if not dates:
        return []
    idx_of = {d: i for i, d in enumerate(dates)}
    rng = random.Random(seed)
    pool = sorted(rng.sample(dates, k=min(n * 4, len(dates))))
    out: list[dt.date] = []
    last_idx = -(horizon_days + 1)
    for d in pool:
        if idx_of[d] - last_idx >= horizon_days:
            out.append(d)
            last_idx = idx_of[d]
        if len(out) >= n:
            break
    return out


def _build_plan(
    tickers: list[str],
    n_per_ticker: int,
    horizon_days: int,
    seed: int,
) -> tuple[list[tuple[str, dt.date]], list["EvalFailure"]]:
    """Build the (ticker, date) plan; isolate per-ticker sampling failures.

    Without isolation a single bad ticker (no history, unknown symbol,
    yfinance hiccup) aborted the entire eval. Now each ticker that can't
    be sampled becomes a single ``EvalFailure`` row and the rest of the
    plan still runs.
    """
    plan: list[tuple[str, dt.date]] = []
    errors: list[EvalFailure] = []
    for ticker in tickers:
        try:
            dates = sample_eval_dates(
                ticker, n_per_ticker, horizon_days, seed=_ticker_seed(seed, ticker)
            )
        except Exception as e:
            errors.append(
                EvalFailure(
                    as_of="-",
                    ticker=ticker,
                    error_type=type(e).__name__,
                    message=str(e),
                )
            )
            continue
        if not dates:
            errors.append(
                EvalFailure(
                    as_of="-",
                    ticker=ticker,
                    error_type="NoSampledDates",
                    message="no eligible trading dates in the lookback window",
                )
            )
            continue
        plan.extend((ticker, d) for d in dates)
    return plan, errors


# ---------- scoring --------------------------------------------------------


def _score_row(p_up: float, realized: float, direction: str, ticker: str, as_of: dt.date,
               expected_pct: float) -> EvalRow:
    """Build a scored row from a forecast and a realized forward return."""
    is_directional = abs(p_up - 0.5) > 1e-6
    correct: bool | None
    # Realized exactly zero is ambiguous (no movement); don't credit either side.
    if not is_directional or realized == 0.0:
        correct = None
    else:
        correct = (realized > 0) == (p_up > 0.5)
    return EvalRow(
        as_of=as_of.isoformat(),
        ticker=ticker,
        p_up=p_up,
        direction=direction,
        expected_return_pct=expected_pct,
        realized_return_pct=round(realized * 100, 3),
        correct=correct,
    )


def _bootstrap_ci(
    values: np.ndarray, n_iter: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float] | None:
    """Percentile-bootstrap CI for the mean of ``values``."""
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_iter, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def _aggregate(rows: list[EvalRow], horizon_days: int) -> dict[str, Any]:
    """Compute the headline metrics (with bootstrap CIs) from scored rows.

    Brier and hit-rate are computed over the same subset: directional
    forecasts (|p_up - 0.5| > 0) with a non-ambiguous realized direction.
    Earlier this was inconsistent:
    realized==0 was excluded from hit-rate via ``correct is None`` but
    silently labeled ``y=0`` for Brier, which slightly favored
    "down" calls. Excluding from both keeps the metric definitions
    aligned and makes "improved Brier" mean what a reviewer expects.
    """
    if not rows:
        return {
            "hit_rate": None, "brier": None,
            "mean_signed_return_pct": None, "sharpe_signal": None,
            "hit_rate_ci": None, "brier_ci": None,
        }

    scored = [r for r in rows if r.correct is not None]
    p = np.array([r.p_up for r in scored])
    y = np.array([1.0 if r.realized_return_pct > 0 else 0.0 for r in scored])

    # signed-return / Sharpe still use *all* rows, including ties — a
    # flat realized return contributes 0 to the mean either way and the
    # additional sample is informative for variance.
    p_all = np.array([r.p_up for r in rows])
    realized = np.array([r.realized_return_pct / 100.0 for r in rows])

    hit_arr = np.array([1.0 if r.correct else 0.0 for r in scored])
    hit_rate = float(hit_arr.mean()) if len(hit_arr) else None

    brier_samples = (p - y) ** 2 if len(scored) else np.array([])
    brier = float(brier_samples.mean()) if len(brier_samples) else None

    signed_returns = (2 * p_all - 1) * realized
    mean_signed = float(signed_returns.mean() * 100)
    # ddof=1: unbiased std. Note: samples are constructed non-overlapping
    # within a ticker (see sample_eval_dates) so the i.i.d. assumption is
    # closer to met, but across-ticker correlation is still possible.
    std = float(signed_returns.std(ddof=1)) if len(signed_returns) > 1 else 0.0
    sharpe = float(mean_signed / 100 / std * np.sqrt(252 / horizon_days)) if std > 0 else None

    return {
        "hit_rate": hit_rate,
        "brier": brier,
        "mean_signed_return_pct": mean_signed,
        "sharpe_signal": sharpe,
        "hit_rate_ci": _bootstrap_ci(hit_arr) if len(hit_arr) else None,
        "brier_ci": _bootstrap_ci(brier_samples) if len(brier_samples) else None,
    }


# ---------- main entry point -----------------------------------------------


def evaluate(
    agent: Any,
    tickers: list[str],
    n_per_ticker: int = 8,
    horizon_days: int = 5,
    seed: int = 0,
    progress: Callable[[int, int, str], None] | None = None,
) -> EvalReport:
    """Run ``agent.run(ticker, as_of, horizon_days)`` over sampled dates."""
    plan, errors = _build_plan(tickers, n_per_ticker, horizon_days, seed)
    rows: list[EvalRow] = []

    for i, (ticker, d) in enumerate(plan, start=1):
        if progress:
            progress(i, len(plan), f"{ticker} @ {d.isoformat()}")
        try:
            result = agent.run(ticker, d.isoformat(), horizon_days=horizon_days)
        except Exception as e:
            errors.append(
                EvalFailure(as_of=d.isoformat(), ticker=ticker, error_type=type(e).__name__, message=str(e))
            )
            continue

        realized = data.realized_forward_return(ticker, d, horizon_days=horizon_days)
        if realized is None:
            errors.append(
                EvalFailure(
                    as_of=d.isoformat(),
                    ticker=ticker,
                    error_type="MissingForwardData",
                    message="not enough trading days after as_of",
                )
            )
            continue

        rows.append(
            _score_row(
                p_up=float(result.forecast.p_up),
                realized=realized,
                direction=result.forecast.direction,
                ticker=ticker,
                as_of=d,
                expected_pct=float(result.forecast.expected_return_pct),
            )
        )

    metrics = _aggregate(rows, horizon_days)
    return EvalReport(
        agent=getattr(agent, "name", agent.__class__.__name__),
        horizon_days=horizon_days,
        n_runs=len(plan),
        n_scored=len(rows),
        n_failed=len(errors),
        rows=rows,
        errors=errors,
        **metrics,
    )
