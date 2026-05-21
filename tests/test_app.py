"""API-boundary validation: user input errors must be 400s with a clean
message, not 500s with a full Python traceback.

Run against the test client so the assertions cover the same path a UI
request hits in production. The ``patch_yfinance`` fixture keeps every
test offline and deterministic.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

import app as app_module


@pytest.fixture
def client(patch_yfinance: pd.DataFrame, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_MODE", "heuristic")
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as c:
        yield c


def _post(client, path: str, **body) -> tuple[int, dict]:
    resp = client.post(path, json=body)
    return resp.status_code, resp.get_json()


# --- /api/analyze ----------------------------------------------------------


def test_analyze_missing_ticker_is_400(client) -> None:
    code, body = _post(client, "/api/analyze")
    assert code == 400
    assert "ticker" in body["error"].lower()


def test_analyze_bad_ticker_format_is_400(client) -> None:
    code, body = _post(client, "/api/analyze", ticker="not a ticker!")
    assert code == 400
    assert "plausible" in body["error"].lower() or "ticker" in body["error"].lower()


def test_analyze_bad_date_format_is_400(client) -> None:
    code, body = _post(client, "/api/analyze", ticker="ANY", as_of="06/14/2024")
    assert code == 400
    assert "yyyy-mm-dd" in body["error"].lower() or "valid" in body["error"].lower()


def test_analyze_future_date_is_400(client) -> None:
    future = (dt.date.today() + dt.timedelta(days=30)).isoformat()
    code, body = _post(client, "/api/analyze", ticker="ANY", as_of=future)
    assert code == 400
    assert "future" in body["error"].lower()


def test_analyze_as_of_before_history_is_400(client) -> None:
    """The exact bug the user hit: ``as_of=2010-01-01`` returned a clean
    p_up=0.5 forecast from all-fallback priors. Now it's a 400 with the
    real available range."""
    code, body = _post(client, "/api/analyze", ticker="ANY", as_of="2010-01-01")
    assert code == 400
    msg = body["error"].lower()
    assert "before" in msg or "earliest" in msg or "available" in msg


def test_analyze_horizon_out_of_range_is_400(client) -> None:
    code, body = _post(client, "/api/analyze", ticker="ANY", as_of="2024-06-14", horizon_days=999)
    assert code == 400
    assert "horizon" in body["error"].lower()


def test_analyze_happy_path_returns_forecast(client) -> None:
    code, body = _post(client, "/api/analyze", ticker="ANY", as_of="2024-06-14", horizon_days=5)
    assert code == 200, body
    assert body["forecast"]["ticker"] == "ANY"
    assert 0.0 <= body["forecast"]["p_up"] <= 1.0


def test_analyze_llm_mode_without_key_is_400(client, monkeypatch) -> None:
    """No API key + explicit mode=llm should be a clean 400 (user error),
    not a 500 (server bug)."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code, body = _post(client, "/api/analyze",
                       ticker="ANY", as_of="2024-06-14", horizon_days=5, mode="llm")
    assert code == 400
    assert "openai_api_key" in body["error"].lower() or "key" in body["error"].lower()


# --- /api/evaluate ---------------------------------------------------------


def test_evaluate_empty_tickers_is_400(client) -> None:
    code, body = _post(client, "/api/evaluate", tickers=[])
    assert code == 400
    assert "tickers" in body["error"].lower()


def test_evaluate_bad_n_per_ticker_is_400(client) -> None:
    code, body = _post(client, "/api/evaluate", tickers=["ANY"], n_per_ticker=0)
    assert code == 400
    assert "n_per_ticker" in body["error"].lower()


def test_evaluate_negative_seed_is_400(client) -> None:
    code, body = _post(client, "/api/evaluate", tickers=["ANY"], seed=-1)
    assert code == 400
    assert "seed" in body["error"].lower()


def test_evaluate_happy_path_returns_report(client) -> None:
    code, body = _post(
        client, "/api/evaluate",
        tickers=["ANY"], n_per_ticker=2, horizon_days=5, seed=0, include_baseline=False,
    )
    assert code == 200, body
    primary = body["primary"]
    assert primary["agent"] == "heuristic-v0"
    assert primary["n_runs"] >= 1
