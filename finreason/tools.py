"""The action surface the agent gets to use.

Each tool returns a compact, JSON-serializable dict. The same tools are
consumed by both the LLM agent and the heuristic baseline, which keeps
the comparison apples-to-apples (any signal advantage has to come from
reasoning over the tool outputs, not from a richer information set).

All tools take an explicit ``as_of`` so that the eval harness can replay
historical decisions without lookahead.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from . import data
from .data import InsufficientDataError


# --- helpers ---------------------------------------------------------------


def _safe_float(x: Any) -> float | None:
    """Cast to ``float`` and reject NaN/inf so JSON serialization is clean."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if np.isnan(f) or np.isinf(f):
        return None
    return f


def _rsi(closes: pd.Series, period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    delta = closes.diff().dropna()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return _safe_float(rsi.iloc[-1])


# --- the tools -------------------------------------------------------------


def get_price_summary(ticker: str, as_of: str, lookback_days: int = 60) -> dict:
    """Recent price-action summary: last close, range, simple moving averages."""
    df = data.price_history(ticker, as_of, lookback_days=max(lookback_days, 60))
    closes = df["Close"]
    last = _safe_float(closes.iloc[-1])
    high_60d = _safe_float(df["High"].tail(60).max())
    return {
        "ticker": ticker.upper(),
        "as_of": as_of,
        "last_close": last,
        "sma_20": _safe_float(closes.tail(20).mean()),
        "sma_50": _safe_float(closes.tail(50).mean()),
        "high_60d": high_60d,
        "low_60d": _safe_float(df["Low"].tail(60).min()),
        "pct_off_60d_high": (
            None if last is None or high_60d is None else round((last / high_60d - 1.0) * 100, 2)
        ),
    }


def get_returns_stats(ticker: str, as_of: str, lookback_days: int = 60) -> dict:
    """Distribution of daily log-returns over the lookback window."""
    df = data.price_history(ticker, as_of, lookback_days=lookback_days + 1)
    rets = np.log(df["Close"]).diff().dropna()
    if rets.empty:
        return {"ticker": ticker.upper(), "as_of": as_of, "n": 0}
    return {
        "ticker": ticker.upper(),
        "as_of": as_of,
        "n": int(len(rets)),
        "mean_daily_pct": round(float(rets.mean()) * 100, 4),
        "vol_daily_pct": round(float(rets.std()) * 100, 4),
        "vol_annualized_pct": round(float(rets.std()) * np.sqrt(252) * 100, 2),
        "skew": _safe_float(rets.skew()),
        "max_drawdown_pct": round(
            float(((df["Close"] / df["Close"].cummax()) - 1.0).min() * 100), 2
        ),
    }


def get_technical_indicators(ticker: str, as_of: str) -> dict:
    """A handful of standard technicals. Not a strategy — just inputs."""
    df = data.price_history(ticker, as_of, lookback_days=120)
    closes = df["Close"]
    last = _safe_float(closes.iloc[-1])
    sma20 = _safe_float(closes.tail(20).mean())
    sma50 = _safe_float(closes.tail(50).mean())
    return {
        "ticker": ticker.upper(),
        "as_of": as_of,
        "last_close": last,
        "rsi_14": _rsi(closes, 14),
        "sma_20": sma20,
        "sma_50": sma50,
        "above_sma_20": None if last is None or sma20 is None else last > sma20,
        "above_sma_50": None if last is None or sma50 is None else last > sma50,
        "golden_cross": None if sma20 is None or sma50 is None else sma20 > sma50,
    }


def get_market_relative(ticker: str, as_of: str, lookback_days: int = 30) -> dict:
    """Performance of ``ticker`` relative to SPY over the lookback window.

    ``price_history`` now raises :class:`InsufficientDataError` on empty
    windows, so we no longer need an in-function empty-check fallback —
    ``call_tool`` will tag the error as ``insufficient_data`` uniformly.
    """
    t = data.price_history(ticker, as_of, lookback_days=lookback_days + 1)
    s = data.price_history("SPY", as_of, lookback_days=lookback_days + 1)
    t_ret = float(t["Close"].iloc[-1] / t["Close"].iloc[0] - 1.0)
    s_ret = float(s["Close"].iloc[-1] / s["Close"].iloc[0] - 1.0)
    return {
        "ticker": ticker.upper(),
        "as_of": as_of,
        "lookback_days": lookback_days,
        "ticker_return_pct": round(t_ret * 100, 2),
        "spy_return_pct": round(s_ret * 100, 2),
        "excess_return_pct": round((t_ret - s_ret) * 100, 2),
    }


def get_recent_news(ticker: str, as_of: str, n: int = 5) -> dict:
    """Best-effort headlines on or before ``as_of``. May be empty."""
    items = data.recent_news(ticker, as_of, n=n)
    return {
        "ticker": ticker.upper(),
        "as_of": as_of,
        "items": [
            {
                "title": x.title,
                "publisher": x.publisher,
                "published": x.published.isoformat(timespec="minutes"),
            }
            for x in items
        ],
        "note": "yfinance news is current-time; treat older as_of news with caution.",
    }


# --- registry --------------------------------------------------------------


# Schema fragments shared across tools. Defined once so a tool can be
# registered with a tiny declaration instead of repeating the same JSON
# shape five times.
_PROP_TICKER = {"type": "string"}
_PROP_AS_OF = {"type": "string", "description": "ISO date, YYYY-MM-DD."}


def _spec(
    fn: Callable[..., dict],
    description: str,
    extra_props: dict | None = None,
) -> dict:
    """Build a tool-registry entry for ``fn`` with the standard ticker/as_of params."""
    properties: dict = {"ticker": _PROP_TICKER, "as_of": _PROP_AS_OF}
    if extra_props:
        properties.update(extra_props)
    return {
        "fn": fn,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": ["ticker", "as_of"],
        },
    }


TOOLS: dict[str, dict] = {
    "get_price_summary": _spec(
        get_price_summary,
        "Recent price action: last close, 20/50-day SMAs, 60-day high/low.",
        {"lookback_days": {"type": "integer", "default": 60}},
    ),
    "get_returns_stats": _spec(
        get_returns_stats,
        "Mean, vol, skew, and max drawdown of daily log-returns.",
        {"lookback_days": {"type": "integer", "default": 60}},
    ),
    "get_technical_indicators": _spec(
        get_technical_indicators,
        "RSI(14), SMA20/50 cross, position vs moving averages.",
    ),
    "get_market_relative": _spec(
        get_market_relative,
        "Ticker performance vs SPY over a lookback window.",
        {"lookback_days": {"type": "integer", "default": 30}},
    ),
    "get_recent_news": _spec(
        get_recent_news,
        "Best-effort recent headlines for the ticker.",
        {"n": {"type": "integer", "default": 5}},
    ),
}


def openai_tool_specs() -> list[dict]:
    """Render the tool registry into OpenAI function-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for name, spec in TOOLS.items()
    ]


def call_tool(name: str, **kwargs: Any) -> dict:
    """Invoke a registered tool by name. Errors are returned, never raised.

    The agent loop relies on this never crashing — a misbehaving tool
    becomes a JSON error message that the model can read and reason about.

    Insufficient-data errors are tagged with ``error_type="insufficient_data"``
    so the heuristic agent can distinguish "no data exists at this as_of"
    (treat as a hard no-data condition and refuse to forecast) from "the
    tool itself bugged out" (treat as a missing signal and fall back to
    priors). Without that distinction the heuristic happily produced
    p_up=0.5 forecasts for out-of-range dates — exactly the silent
    failure mode being guarded against here.
    """
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}", "error_type": "unknown_tool"}
    try:
        result = TOOLS[name]["fn"](**kwargs)
    except InsufficientDataError as e:
        return {"error": str(e), "error_type": "insufficient_data"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "error_type": "tool_exception"}
    return result if isinstance(result, dict) else {"result": result}
