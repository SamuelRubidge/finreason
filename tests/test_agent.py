"""End-to-end smoke tests for the heuristic agent and factory dispatch.

We don't test the OpenAI loop here — that would need network mocking and
adds little signal beyond what unit tests on the tool layer give us.
"""

from __future__ import annotations

import pandas as pd
import pytest

from finreason.agent import (
    ConstantAgent,
    DriftAgent,
    HeuristicAgent,
    LLMAgent,
    make_agent,
)


def test_heuristic_agent_emits_valid_forecast(patch_yfinance: pd.DataFrame) -> None:
    """Agent returns a Pydantic-valid Forecast with calibrated p_up."""
    result = HeuristicAgent().run("ANY", "2024-06-14", horizon_days=5)
    f = result.forecast

    assert 0.0 <= f.p_up <= 1.0
    assert f.direction in {"up", "down", "flat"}
    assert f.confidence in {"low", "medium", "high"}
    # Baseline is shrunk toward 0.5 (see _PROB_SHRINKAGE); should never be at the extremes.
    assert 0.05 < f.p_up < 0.95

    # Trace contains one tool step per tool the heuristic uses, plus system + final.
    tool_steps = [s for s in result.trace if s.role == "tool"]
    assert len(tool_steps) >= 4
    assert result.trace[0].role == "system"
    assert result.trace[-1].role == "final"


def test_heuristic_agent_serializes_cleanly(patch_yfinance: pd.DataFrame) -> None:
    """``AgentResult.model_dump()`` is JSON-ready end to end."""
    import json

    result = HeuristicAgent().run("ANY", "2024-06-14")
    payload = result.model_dump()
    json.dumps(payload)  # must not raise


def test_make_agent_factory_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_MODE", raising=False)

    assert isinstance(make_agent("heuristic"), HeuristicAgent)
    # No key + demo mode -> falls back to heuristic.
    assert isinstance(make_agent("demo"), HeuristicAgent)
    # No key + llm mode -> explicit error rather than a silent fallback.
    with pytest.raises(RuntimeError):
        make_agent("llm")
    # Unknown mode -> raise rather than fall back to something the user didn't ask for.
    with pytest.raises(ValueError):
        make_agent("nonsense")
    # Key present + demo -> picks LLM.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    assert isinstance(make_agent("demo"), LLMAgent)


def test_constant_agent_emits_constant_p_up() -> None:
    """``ConstantAgent`` ignores inputs and returns ``p_up = p``."""
    a = ConstantAgent(p=0.5)
    r = a.run("ANY", "2024-06-14")
    assert r.forecast.p_up == 0.5
    assert r.forecast.direction == "flat"


def test_drift_agent_uses_lookback_only(patch_yfinance: pd.DataFrame) -> None:
    """``DriftAgent`` produces a calibrated p_up from historical data only."""
    r = DriftAgent(lookback_days=60).run("ANY", "2024-06-14")
    assert 0.0 < r.forecast.p_up < 1.0
    assert r.forecast.confidence == "low"


def test_heuristic_agent_surfaces_insufficient_data(patch_yfinance: pd.DataFrame) -> None:
    """Out-of-range ``as_of`` must produce an explicit no-data Forecast, not
    a silent ``p_up=0.5, flat, low`` from all-fallback priors."""
    result = HeuristicAgent().run("ANY", "2010-01-01", horizon_days=5)
    assert result.forecast.p_up == 0.5
    assert result.forecast.direction == "flat"
    assert result.forecast.confidence == "low"
    assert any("insufficient data" in k.lower() for k in result.forecast.key_factors)
    assert "no usable" in result.forecast.reasoning.lower()


def test_drift_agent_surfaces_insufficient_data(patch_yfinance: pd.DataFrame) -> None:
    """``DriftAgent`` must also short-circuit on out-of-range ``as_of``."""
    result = DriftAgent(lookback_days=60).run("ANY", "2010-01-01", horizon_days=5)
    assert result.forecast.p_up == 0.5
    assert any("insufficient data" in k.lower() for k in result.forecast.key_factors)
