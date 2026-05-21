"""Point-in-time-safe market data access.

Every accessor here takes an explicit ``as_of`` date and returns only
data that was knowable at the close of that date. This is the single
most important invariant in the project: it is what makes the eval
harness meaningful instead of a lookahead-biased toy.

We pull a long history per ticker once and slice it in-memory via
``@lru_cache`` so an eval over N dates does not hammer the API N times.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

# yfinance writes a small sqlite cache. In containerized or sandboxed
# environments the default location ($HOME/.cache/py-yfinance) can be
# read-only, which silently turns every download into an empty DataFrame.
# Point it at a writable temp dir before any download happens.
_CACHE_DIR = os.environ.get("YFINANCE_CACHE_DIR") or os.path.join(
    tempfile.gettempdir(), "finreason-yf-cache"
)
os.makedirs(_CACHE_DIR, exist_ok=True)
try:
    yf.set_tz_cache_location(_CACHE_DIR)
except Exception as e:
    # Not fatal — yfinance falls back to its default location. Log so we
    # don't get silent data weirdness later.
    log.warning("could not set yfinance tz cache location: %s", e)


DateLike = dt.date | str


class InsufficientDataError(ValueError):
    """Raised when no usable rows exist for the requested (ticker, as_of) slice.

    Distinguished from generic ``ValueError`` so the API layer can return a
    clean 400 and the agents can detect "no data" without string-matching
    arbitrary exception messages.
    """


def _to_date(d: DateLike) -> dt.date:
    return d if isinstance(d, dt.date) else dt.date.fromisoformat(d)


@lru_cache(maxsize=64)
def full_history(ticker: str) -> pd.DataFrame:
    """Pull a long daily-bar history for ``ticker`` once and cache it.

    Returned frame is indexed by tz-naive midnight timestamps and has
    flat (non-MultiIndex) columns so downstream code can use
    ``df["Close"]`` uniformly.
    """
    df = yf.Ticker(ticker).history(period="5y", interval="1d", auto_adjust=True)
    if df is None or df.empty:
        raise InsufficientDataError(f"No data returned for ticker {ticker!r}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df


def available_range(ticker: str) -> tuple[dt.date, dt.date]:
    """Return the (earliest, latest) date for which we have a bar.

    Used by the API layer to validate ``as_of`` *before* dispatching to an
    agent, so out-of-range dates fail with a clean 400 instead of silently
    degrading to an all-fallback forecast.
    """
    df = full_history(ticker)
    return df.index.min().date(), df.index.max().date()


def price_history(
    ticker: str,
    as_of: DateLike,
    lookback_days: int = 90,
) -> pd.DataFrame:
    """Return OHLCV strictly up to and including ``as_of``.

    Raises :class:`InsufficientDataError` if the slice is empty (e.g.
    ``as_of`` is before our earliest bar). Callers — and tools wrapped
    by ``call_tool`` — rely on this so a no-data condition surfaces as
    a typed error instead of a downstream ``IndexError`` from
    ``.iloc[-1]`` on an empty Series.
    """
    end = pd.Timestamp(_to_date(as_of))
    start = end - pd.Timedelta(days=lookback_days * 2)  # buffer for weekends/holidays
    df = full_history(ticker)
    window = df.loc[(df.index >= start) & (df.index <= end)]
    if window.empty:
        earliest, latest = df.index.min().date(), df.index.max().date()
        raise InsufficientDataError(
            f"No data for {ticker!r} at as_of={_to_date(as_of).isoformat()}; "
            f"available range is {earliest.isoformat()}..{latest.isoformat()}."
        )
    return window.tail(lookback_days)


def realized_forward_return(
    ticker: str,
    as_of: DateLike,
    horizon_days: int = 5,
) -> float | None:
    """Realized close-to-close return over ``horizon_days`` after ``as_of``.

    Used only by the eval harness, never by the agent. Returns ``None``
    if we don't have enough future data (e.g. ``as_of`` is too recent).
    """
    as_of_ts = pd.Timestamp(_to_date(as_of))
    df = full_history(ticker)
    after = df.loc[df.index > as_of_ts]
    if len(after) < horizon_days:
        return None
    p0 = float(df.loc[df.index <= as_of_ts, "Close"].iloc[-1])
    p1 = float(after["Close"].iloc[horizon_days - 1])
    return (p1 / p0) - 1.0


# --- news ------------------------------------------------------------------


@dataclass
class NewsItem:
    title: str
    publisher: str
    published: dt.datetime
    link: str


def _parse_news_timestamp(value: Any) -> dt.datetime | None:
    """Decode yfinance's two timestamp formats (epoch int or ISO string)."""
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(value, tz=dt.timezone.utc).replace(tzinfo=None)
    if isinstance(value, str):
        try:
            return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            return None
    return None


def _parse_news_item(raw: dict) -> NewsItem | None:
    """Normalize one yfinance news row into a :class:`NewsItem` (or ``None``).

    yfinance v0.2/1.x returns either flat dicts or ``{'content': {...}}``
    wrappers; this function handles both shapes.
    """
    content = raw.get("content", raw)
    title = content.get("title") or raw.get("title")
    if not title:
        return None

    provider = content.get("provider")
    publisher = (
        provider.get("displayName") if isinstance(provider, dict) else raw.get("publisher")
    ) or "unknown"

    canonical = content.get("canonicalUrl")
    link = (canonical.get("url") if isinstance(canonical, dict) else raw.get("link")) or ""

    published = _parse_news_timestamp(content.get("pubDate") or raw.get("providerPublishTime"))
    if published is None:
        return None

    return NewsItem(title=title, publisher=publisher, published=published, link=link)


def recent_news(ticker: str, as_of: DateLike, n: int = 5) -> list[NewsItem]:
    """Best-effort news pull, filtered to items published on or before ``as_of``.

    yfinance's news endpoint serves whatever is current at request time,
    so for true point-in-time eval the filter below is a guard rather
    than a guarantee. The README acknowledges this limitation.
    """
    cutoff = dt.datetime.combine(_to_date(as_of), dt.time(23, 59, 59))
    try:
        raw_items = yf.Ticker(ticker).news or []
    except Exception as e:
        log.warning("news fetch failed for %s: %s", ticker, e)
        return []

    matched: list[NewsItem] = []
    for raw in raw_items:
        item = _parse_news_item(raw)
        if item is None or item.published > cutoff:
            continue
        matched.append(item)
    # Sort newest-first *after* filtering, so we keep the n items closest
    # to as_of rather than whatever order yfinance returned (which biases
    # toward the n oldest items when as_of is historical).
    matched.sort(key=lambda x: x.published, reverse=True)
    return matched[:n]
