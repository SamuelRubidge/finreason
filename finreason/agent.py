"""Agent implementations.

Two agents are provided, both consuming the same tool surface so that any
performance difference is attributable to reasoning, not information:

  - ``LLMAgent``        : OpenAI function-calling loop. Emits a Forecast
                          via the ``submit_forecast`` function-call.
  - ``HeuristicAgent``  : deterministic rule-based baseline. Useful as a
                          control in the eval suite and as a zero-cost
                          fallback when no API key is configured.

Both agents return an :class:`AgentResult` (forecast + trace). The trace
is what the UI renders and what an eval run can persist for inspection.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

from . import data
from .data import InsufficientDataError
from .schema import AgentResult, Forecast, TraceStep
from .tools import TOOLS, call_tool, openai_tool_specs


def _no_data_forecast(ticker: str, horizon_days: int, reason: str) -> Forecast:
    """Explicit "we have no data" Forecast.

    Uses ``p_up=0.5`` (no information) but makes the no-data condition
    loud in ``key_factors`` and ``reasoning`` so the UI/eval can tell
    this apart from a confident "near-coin-flip" call. Without this, an
    out-of-range ``as_of`` produced a clean-looking ``p_up=0.5, flat,
    low`` forecast that was indistinguishable from a real prediction.
    """
    return Forecast(
        ticker=ticker,
        horizon_days=horizon_days,
        direction="flat",
        p_up=0.5,
        expected_return_pct=0.0,
        confidence="low",
        key_factors=["insufficient data"],
        reasoning=f"No usable market data: {reason}",
    )


SYSTEM_PROMPT = """You are FinReason, a careful equities analyst.

You will be given a ticker and an as_of date. Your job is to produce a
calibrated short-horizon (5 trading day) forecast for the close-to-close
return.

Process:
  1. Call tools to gather evidence. Always pass the provided as_of through.
     Do not invent prices or facts that the tools did not return.
  2. Reason about base rates, momentum, mean reversion, volatility regime,
     and any news context. Note where signals disagree.
  3. Output a single Forecast JSON object via the provided function.

Calibration matters more than confidence theater. If signals are mixed,
p_up should be near 0.5. Only push p_up far from 0.5 when evidence is
strong and coherent.

Stay within 4 tool calls total."""


# ---------- heuristic baseline ---------------------------------------------
#
# These knobs are hand-chosen, not learned. They exist to give the eval
# harness a transparent control to measure the LLM agent against. Every
# threshold below has a one-line comment explaining the intuition; any
# tuning should happen against the eval, not by eyeballing.

_W_TREND = 0.35          # trend signal weight in the combined score
_W_MOMENTUM = 0.35       # momentum signal weight
_W_MEAN_REVERSION = 0.30 # mean-reversion signal weight  (weights sum to 1.0)

_PROB_SHRINKAGE = 0.6    # multiplicative pull toward 0.5; a baseline should not be very confident
_FLAT_BAND = 0.02        # |p_up - 0.5| inside this band -> "flat"
_CONF_MEDIUM = 0.05      # |p_up - 0.5| above this -> at least medium confidence
_CONF_HIGH = 0.12        # |p_up - 0.5| above this -> high confidence

_MIN_VOL = 1e-6          # guard for divide-by-zero when scaling by vol

# Fallback values used only when a tool fails (returns None for a stat).
# They are *not* "default tool output" — they are inert priors that yield
# a near-neutral forecast rather than a crash.
_FALLBACK_VOL_PCT = 1.5
_FALLBACK_EXCESS = 0.0
_FALLBACK_RSI = 50.0


def _coalesce(value: Any, default: float) -> float:
    """Return ``value`` if it is a real number, otherwise ``default``.

    Distinguished from ``value or default`` because ``0.0`` is a valid
    numeric reading we must not silently overwrite.
    """
    if value is None:
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    return f


class HeuristicAgent:
    """A small, transparent rule-based baseline.

    Combines three signals into a logistic ``p_up``:
      - trend       : sign of (last_close - SMA_50), scaled by vol
      - momentum    : excess return vs SPY over 30 days, scaled by vol
      - mean-rev    : -(RSI - 50) / 25  (RSI 75 -> -1, RSI 25 -> +1)

    Intentionally simple: it is the "is the LLM actually adding value?"
    yardstick that the eval harness needs to be meaningful.
    """

    name = "heuristic-v0"

    def run(self, ticker: str, as_of: str, horizon_days: int = 5) -> AgentResult:
        trace: list[TraceStep] = [
            TraceStep(role="system", content="Heuristic baseline: deterministic rule-based scoring.")
        ]

        def step(tool: str, **kw: Any) -> dict:
            out = call_tool(tool, **kw)
            trace.append(
                TraceStep(role="tool", content=json.dumps(out, default=str), tool_name=tool, tool_args=kw)
            )
            return out

        price = step("get_price_summary", ticker=ticker, as_of=as_of)
        rets = step("get_returns_stats", ticker=ticker, as_of=as_of)
        tech = step("get_technical_indicators", ticker=ticker, as_of=as_of)
        mkt = step("get_market_relative", ticker=ticker, as_of=as_of, lookback_days=30)

        # If the data slice itself doesn't exist (out-of-range as_of, unknown
        # ticker, etc.) every price-derived tool will tag itself as
        # insufficient_data. Don't synthesize a forecast from fallback priors
        # in that case — surface the no-data condition explicitly.
        no_data_tools = [
            t for t in (price, rets, tech, mkt) if t.get("error_type") == "insufficient_data"
        ]
        if len(no_data_tools) >= 3:
            msg = next((t.get("error", "no data") for t in no_data_tools), "no data")
            forecast = _no_data_forecast(ticker, horizon_days, msg)
            trace.append(TraceStep(role="final", content=forecast.model_dump_json(indent=2)))
            return AgentResult(forecast=forecast, trace=trace, model=self.name)

        last = price.get("last_close")
        sma50 = price.get("sma_50")
        vol = _coalesce(rets.get("vol_daily_pct"), _FALLBACK_VOL_PCT) / 100.0
        excess = _coalesce(mkt.get("excess_return_pct"), _FALLBACK_EXCESS) / 100.0
        rsi = _coalesce(tech.get("rsi_14"), _FALLBACK_RSI)

        if last is None or sma50 is None:
            trend_z = 0.0
        else:
            trend_z = (last / sma50 - 1.0) / max(vol, _MIN_VOL)
        # The 0.1 factor here de-emphasizes 30-day relative momentum vs the
        # trend term; without it, large SPY-relative moves drown out
        # everything else. A learned baseline would fit this from data.
        momentum_z = excess / max(vol, _MIN_VOL) * 0.1
        meanrev_z = -(rsi - 50.0) / 25.0

        score = _W_TREND * trend_z + _W_MOMENTUM * momentum_z + _W_MEAN_REVERSION * meanrev_z
        p_up = 1.0 / (1.0 + math.exp(-score))
        p_up = 0.5 + _PROB_SHRINKAGE * (p_up - 0.5)

        expected_return = (2 * p_up - 1) * vol * math.sqrt(horizon_days) * 100  # percent

        delta = abs(p_up - 0.5)
        direction = "up" if p_up > 0.5 + _FLAT_BAND else ("down" if p_up < 0.5 - _FLAT_BAND else "flat")
        confidence = "high" if delta > _CONF_HIGH else ("medium" if delta > _CONF_MEDIUM else "low")

        factors: list[str] = []
        if last is not None and sma50 is not None:
            factors.append(f"price {'above' if last > sma50 else 'below'} 50-day SMA")
        if tech.get("rsi_14") is not None:
            factors.append(f"RSI(14)={rsi:.1f}")
        if mkt.get("excess_return_pct") is not None:
            factors.append(f"30d excess vs SPY: {mkt['excess_return_pct']:+.2f}%")

        forecast = Forecast(
            ticker=ticker,
            horizon_days=horizon_days,
            direction=direction,
            p_up=round(p_up, 4),
            expected_return_pct=round(expected_return, 3),
            confidence=confidence,
            key_factors=factors,
            reasoning=(
                f"Trend z={trend_z:+.2f}, momentum z={momentum_z:+.2f}, "
                f"mean-rev z={meanrev_z:+.2f}. Combined score={score:+.2f}."
            ),
        )
        trace.append(TraceStep(role="final", content=forecast.model_dump_json(indent=2)))
        return AgentResult(forecast=forecast, trace=trace, model=self.name)


# ---------- sanity baselines -----------------------------------------------
#
# These exist to answer the prior question: is the heuristic itself adding
# signal? Without them, "LLM beats heuristic" only tells you the LLM matches
# a specific hand-tuned rule, not that either is informative.


class ConstantAgent:
    """Always predicts ``p_up = p`` (default 0.5).

    Eval reports ``brier=null`` / ``hit_rate=null`` for this agent because
    metrics are only computed on directional calls; use it as a control for
    signed-return and Sharpe baselines.
    """

    def __init__(self, p: float = 0.5):
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.p = p
        self.name = f"constant-{p:.2f}"

    def run(self, ticker: str, as_of: str, horizon_days: int = 5) -> AgentResult:
        forecast = Forecast(
            ticker=ticker,
            horizon_days=horizon_days,
            direction="flat" if abs(self.p - 0.5) < 1e-9 else ("up" if self.p > 0.5 else "down"),
            p_up=self.p,
            expected_return_pct=0.0,
            confidence="low",
            key_factors=[f"constant p_up={self.p}"],
            reasoning="Sanity baseline: ignores all inputs.",
        )
        return AgentResult(
            forecast=forecast,
            trace=[TraceStep(role="final", content=forecast.model_dump_json())],
            model=self.name,
        )


class DriftAgent:
    """Empirical-drift baseline: p_up = fraction of up-days over lookback."""

    name = "drift-empirical"

    def __init__(self, lookback_days: int = 120):
        self.lookback_days = lookback_days

    def run(self, ticker: str, as_of: str, horizon_days: int = 5) -> AgentResult:
        try:
            df = data.price_history(ticker, as_of, lookback_days=self.lookback_days + 1)
        except InsufficientDataError as e:
            fc = _no_data_forecast(ticker, horizon_days, str(e))
            return AgentResult(
                forecast=fc,
                trace=[TraceStep(role="final", content=fc.model_dump_json())],
                model=self.name,
            )
        rets = df["Close"].pct_change().dropna()
        p_up = float((rets > 0).mean()) if len(rets) else 0.5
        # Tiny shrinkage toward 0.5 so a flat-but-noisy lookback doesn't
        # produce an overconfident 0.6 from N=120 samples.
        p_up = 0.5 + 0.6 * (p_up - 0.5)
        direction = "up" if p_up > 0.51 else ("down" if p_up < 0.49 else "flat")
        forecast = Forecast(
            ticker=ticker,
            horizon_days=horizon_days,
            direction=direction,
            p_up=round(p_up, 4),
            expected_return_pct=0.0,
            confidence="low",
            key_factors=[f"empirical up-day rate over {self.lookback_days}d"],
            reasoning="Sanity baseline: empirical drift over the lookback window.",
        )
        return AgentResult(
            forecast=forecast,
            trace=[TraceStep(role="final", content=forecast.model_dump_json())],
            model=self.name,
        )


# ---------- LLM agent -------------------------------------------------------


_FORECAST_FUNCTION = {
    "type": "function",
    "function": {
        "name": "submit_forecast",
        "description": "Submit the final Forecast. Call exactly once at the end.",
        "parameters": Forecast.model_json_schema(),
    },
}


class LLMAgent:
    """OpenAI function-calling loop."""

    def __init__(self, model: str | None = None, max_steps: int = 6):
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.max_steps = max_steps
        self.name = f"openai:{self.model}"

    def _client(self) -> Any:
        from openai import OpenAI

        return OpenAI()

    def run(self, ticker: str, as_of: str, horizon_days: int = 5) -> AgentResult:
        client = self._client()
        tools = openai_tool_specs() + [_FORECAST_FUNCTION]

        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Forecast the {horizon_days}-trading-day return for {ticker.upper()} "
                    f"as of {as_of}. Use the tools. Then call submit_forecast."
                ),
            },
        ]
        trace: list[TraceStep] = [TraceStep(role="system", content=SYSTEM_PROMPT)]

        for _ in range(self.max_steps):
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.2,
            )
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))

            if msg.content:
                trace.append(TraceStep(role="assistant", content=msg.content))

            tool_calls = msg.tool_calls or []
            if not tool_calls:
                # Model didn't call a tool — nudge it once, then re-prompt.
                messages.append({"role": "user", "content": "Please call submit_forecast now."})
                continue

            submitted: Forecast | None = None
            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                if name == "submit_forecast":
                    try:
                        submitted = Forecast(**args)
                        trace.append(TraceStep(role="final", content=json.dumps(args, indent=2)))
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": "ok"})
                    except Exception as e:
                        trace.append(
                            TraceStep(
                                role="tool",
                                content=f"forecast validation error: {e}",
                                tool_name=name,
                                tool_args=args,
                            )
                        )
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": f"validation error: {e}"}
                        )
                else:
                    result = call_tool(name, **args)
                    trace.append(
                        TraceStep(
                            role="tool",
                            content=json.dumps(result, default=str),
                            tool_name=name,
                            tool_args=args,
                        )
                    )
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result, default=str)}
                    )

            if submitted is not None:
                return AgentResult(forecast=submitted, trace=trace, model=self.name)

        # Out of steps — synthesize a neutral forecast so the eval harness
        # never crashes on a single misbehaving model run.
        fallback = Forecast(
            ticker=ticker,
            horizon_days=horizon_days,
            direction="flat",
            p_up=0.5,
            expected_return_pct=0.0,
            confidence="low",
            key_factors=["agent exceeded step budget"],
            reasoning="Agent did not submit a forecast within the step budget.",
        )
        trace.append(TraceStep(role="final", content="exceeded step budget; emitted neutral forecast"))
        return AgentResult(forecast=fallback, trace=trace, model=self.name)


# ---------- factory ---------------------------------------------------------


AgentLike = HeuristicAgent | LLMAgent | ConstantAgent | DriftAgent


def make_agent(mode: str | None = None) -> AgentLike:
    """Return an agent based on ``mode`` (or ``AGENT_MODE`` env var).

    ============  ==========================================================
    mode          behavior
    ============  ==========================================================
    ``llm``       require ``OPENAI_API_KEY``, return :class:`LLMAgent`
    ``heuristic`` return :class:`HeuristicAgent`
    ``constant``  return :class:`ConstantAgent` (p=0.5)
    ``drift``     return :class:`DriftAgent`
    ``demo`` /    return :class:`LLMAgent` if a key is present, else
    ``None``      :class:`HeuristicAgent`
    ============  ==========================================================
    """
    resolved = (mode or os.environ.get("AGENT_MODE") or "demo").lower()
    if resolved == "llm":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("AGENT_MODE=llm but OPENAI_API_KEY is not set.")
        return LLMAgent()
    if resolved == "heuristic":
        return HeuristicAgent()
    if resolved == "constant":
        return ConstantAgent()
    if resolved == "drift":
        return DriftAgent()
    if resolved == "demo":
        return LLMAgent() if os.environ.get("OPENAI_API_KEY") else HeuristicAgent()
    raise ValueError(
        f"Unknown agent mode {mode!r}; expected one of "
        "'llm', 'heuristic', 'constant', 'drift', 'demo'."
    )


def sanity_baselines() -> list[AgentLike]:
    """Cheap controls the eval harness can run alongside the primary agent."""
    return [ConstantAgent(p=0.5), DriftAgent(), HeuristicAgent()]
