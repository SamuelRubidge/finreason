"""FinReason Flask app.

Two pages:
  /            -> single-ticker analysis with reasoning trace
  /evaluate    -> backtest-style eval across tickers, agent vs heuristic
"""

from __future__ import annotations

import datetime as dt
import os
import re
import traceback

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

from finreason import data  # noqa: E402
from finreason.agent import make_agent, sanity_baselines  # noqa: E402
from finreason.data import InsufficientDataError  # noqa: E402
from finreason.eval import evaluate  # noqa: E402

app = Flask(__name__)


# --- request validation ----------------------------------------------------
#
# These helpers exist so user-input errors surface as clean 400s with a
# single-line message instead of 500s with a full Python traceback. The
# UI just renders ``data.error``, so the message here is what the user sees.


class _BadRequest(ValueError):
    """Validation error -> 400 in the API layer."""


_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def _validate_ticker(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise _BadRequest("ticker is required")
    t = raw.strip().upper()
    if not _TICKER_RE.match(t):
        raise _BadRequest(
            f"ticker {t!r} is not a plausible symbol (expected 1-10 chars: A-Z, 0-9, '.', '-')"
        )
    return t


def _validate_as_of(raw: object, *, allow_blank: bool = True) -> str:
    """Parse an ISO date and reject future dates. Blank -> today if allowed."""
    if raw in (None, ""):
        if not allow_blank:
            raise _BadRequest("as_of is required")
        return dt.date.today().isoformat()
    if not isinstance(raw, str):
        raise _BadRequest("as_of must be a string in YYYY-MM-DD form")
    try:
        d = dt.date.fromisoformat(raw.strip())
    except ValueError:
        raise _BadRequest(f"as_of {raw!r} is not a valid YYYY-MM-DD date") from None
    if d > dt.date.today():
        raise _BadRequest(f"as_of {d.isoformat()} is in the future")
    return d.isoformat()


def _validate_horizon(raw: object, *, default: int = 5) -> int:
    if raw in (None, ""):
        return default
    try:
        h = int(raw)
    except (TypeError, ValueError):
        raise _BadRequest(f"horizon_days must be an integer, got {raw!r}") from None
    if not 1 <= h <= 30:
        raise _BadRequest(f"horizon_days must be in [1, 30], got {h}")
    return h


def _validate_int(raw: object, *, name: str, default: int, lo: int, hi: int) -> int:
    if raw in (None, ""):
        return default
    try:
        v = int(raw)
    except (TypeError, ValueError):
        raise _BadRequest(f"{name} must be an integer, got {raw!r}") from None
    if not lo <= v <= hi:
        raise _BadRequest(f"{name} must be in [{lo}, {hi}], got {v}")
    return v


def _validate_tickers(raw: object) -> list[str]:
    if raw in (None, ""):
        raise _BadRequest("tickers is required")
    if not isinstance(raw, list):
        raise _BadRequest("tickers must be a JSON array")
    if not raw:
        raise _BadRequest("tickers must be non-empty")
    if len(raw) > 25:
        raise _BadRequest(f"tickers must contain at most 25 symbols, got {len(raw)}")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        t = _validate_ticker(item)
        if t in seen:
            continue  # silently de-dupe; not worth a 400
        seen.add(t)
        out.append(t)
    return out


def _check_as_of_in_history(ticker: str, as_of: str) -> None:
    """Reject ``as_of`` that predates the earliest cached bar for ``ticker``.

    Without this, an out-of-range date sails into the agent and gets a
    silent neutral forecast from all-fallback priors. With this it
    surfaces as a 400 with the real available range.
    """
    try:
        earliest, latest = data.available_range(ticker)
    except InsufficientDataError as e:
        raise _BadRequest(str(e)) from None
    d = dt.date.fromisoformat(as_of)
    if d < earliest:
        raise _BadRequest(
            f"as_of {as_of} is before the earliest available bar for {ticker} "
            f"({earliest.isoformat()}); available range is "
            f"{earliest.isoformat()}..{latest.isoformat()}."
        )
    # If as_of is far past the last cached bar, the agent would happily
    # forecast from stale data without saying so. A 7-day grace covers
    # weekends/holidays plus a one-day yfinance lag; beyond that, warn loud.
    if (d - latest).days > 7:
        raise _BadRequest(
            f"as_of {as_of} is past the latest available bar for {ticker} "
            f"({latest.isoformat()}); available range is "
            f"{earliest.isoformat()}..{latest.isoformat()}."
        )


def _agent_label() -> str:
    mode = (os.environ.get("AGENT_MODE") or "demo").lower()
    has_key = bool(os.environ.get("OPENAI_API_KEY"))
    if mode == "llm" or (mode == "demo" and has_key):
        return f"LLM ({os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')})"
    return "Heuristic baseline (no API key)"


@app.route("/")
def index():
    return render_template("index.html", agent_label=_agent_label())


@app.route("/evaluate")
def evaluate_page():
    return render_template("evaluate.html", agent_label=_agent_label())


@app.post("/api/analyze")
def api_analyze():
    payload = request.get_json(silent=True) or {}
    try:
        ticker = _validate_ticker(payload.get("ticker"))
        as_of = _validate_as_of(payload.get("as_of"), allow_blank=True)
        horizon = _validate_horizon(payload.get("horizon_days"))
        _check_as_of_in_history(ticker, as_of)
    except _BadRequest as e:
        return jsonify({"error": str(e)}), 400

    mode = payload.get("mode")
    try:
        agent = make_agent(mode)
    except (ValueError, RuntimeError) as e:
        # Bad mode / missing API key when mode=llm are user errors, not server bugs.
        return jsonify({"error": str(e)}), 400

    try:
        result = agent.run(ticker, as_of, horizon_days=horizon)
        return jsonify(result.model_dump())
    except InsufficientDataError as e:
        # Belt-and-braces: even if pre-validation missed it (e.g. a tool
        # uses a lookback that runs past the earliest bar), report 400.
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.post("/api/evaluate")
def api_evaluate():
    payload = request.get_json(silent=True) or {}
    try:
        # Default only when the field is absent; an explicit empty list is a
        # user error and must be rejected as such.
        raw_tickers = payload.get("tickers") if "tickers" in payload else ["AAPL", "MSFT", "NVDA"]
        tickers = _validate_tickers(raw_tickers)
        n_per_ticker = _validate_int(
            payload.get("n_per_ticker"), name="n_per_ticker", default=3, lo=1, hi=50
        )
        horizon = _validate_horizon(payload.get("horizon_days"))
        seed = _validate_int(payload.get("seed"), name="seed", default=0, lo=0, hi=2**31 - 1)
    except _BadRequest as e:
        return jsonify({"error": str(e)}), 400

    include_baseline = bool(payload.get("include_baseline", True))

    try:
        primary = make_agent(payload.get("mode"))
    except (ValueError, RuntimeError) as e:
        return jsonify({"error": str(e)}), 400

    try:
        primary_report = evaluate(
            primary, tickers, n_per_ticker=n_per_ticker, horizon_days=horizon, seed=seed
        )
        out: dict = {"primary": primary_report.model_dump(), "baselines": []}
        if include_baseline:
            # Run a list of sanity baselines (constant, drift, heuristic) so the
            # reviewer can see whether the primary agent beats *any* of them.
            # Skip baselines that *are* the primary to avoid duplicate rows.
            for b in sanity_baselines():
                if type(b) is type(primary):
                    continue
                rpt = evaluate(
                    b, tickers, n_per_ticker=n_per_ticker, horizon_days=horizon, seed=seed
                )
                out["baselines"].append(rpt.model_dump())
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.get("/healthz")
def healthz():
    return {"ok": True, "agent": _agent_label()}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=True)
