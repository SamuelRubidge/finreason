"""Structured types used across the project.

We standardize on Pydantic for every object that crosses a process or
network boundary. Two payoffs:

  1. Free validation. A malformed Forecast can never silently slip
     through into the eval (or, worse, the trace).
  2. One serialization style. The Flask layer just calls
     ``model_dump()`` and gets a uniform JSON shape — no hand-rolled
     ``to_dict()`` methods, no ``dataclasses.asdict()`` quirks around
     nested models.

We force the agent to emit a calibrated ``p_up ∈ [0, 1]`` rather than a
bare up/down label so the eval can compute Brier score for calibration.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# --- forecast --------------------------------------------------------------


class Forecast(BaseModel):
    ticker: str
    horizon_days: int = Field(ge=1, le=30)
    direction: Literal["up", "down", "flat"]
    p_up: float = Field(
        ge=0.0,
        le=1.0,
        description="Probability that the close-to-close return over horizon_days is positive.",
    )
    expected_return_pct: float = Field(description="Point estimate of return over the horizon, in percent.")
    confidence: Literal["low", "medium", "high"]
    key_factors: list[str] = Field(default_factory=list, max_length=6)
    reasoning: str

    @field_validator("ticker")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()


# --- agent trace -----------------------------------------------------------


TraceRole = Literal["system", "assistant", "tool", "final"]


class TraceStep(BaseModel):
    """A single step in an agent's reasoning trace."""

    model_config = ConfigDict(extra="forbid")

    role: TraceRole
    content: str
    tool_name: str | None = None
    tool_args: dict | None = None


class AgentResult(BaseModel):
    forecast: Forecast
    trace: list[TraceStep] = Field(default_factory=list)
    model: str = ""


# --- evaluation ------------------------------------------------------------


class EvalRow(BaseModel):
    as_of: str
    ticker: str
    p_up: float
    direction: str
    expected_return_pct: float
    realized_return_pct: float
    correct: bool | None


class EvalFailure(BaseModel):
    """A point-in-time forecast that the eval harness could not score.

    We capture these explicitly so that ``n_failed`` is visible in the
    report and a reviewer can see *why* a sample was dropped instead of
    it disappearing silently.
    """

    as_of: str
    ticker: str
    error_type: str
    message: str


class EvalReport(BaseModel):
    agent: str
    horizon_days: int
    n_runs: int
    n_scored: int
    n_failed: int = 0
    hit_rate: float | None = None
    brier: float | None = None
    mean_signed_return_pct: float | None = None
    sharpe_signal: float | None = None
    # Percentile-bootstrap 95% CIs over scored rows. Lets a reviewer tell
    # "0.235 vs 0.241" (noise) from "0.20 vs 0.24" (signal).
    hit_rate_ci: tuple[float, float] | None = None
    brier_ci: tuple[float, float] | None = None
    rows: list[EvalRow] = Field(default_factory=list)
    errors: list[EvalFailure] = Field(default_factory=list)
