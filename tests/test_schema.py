"""Forecast schema enforces calibration & invariants at the boundary."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from finreason.schema import Forecast


def _base(**overrides) -> dict:
    payload = dict(
        ticker="aapl",
        horizon_days=5,
        direction="up",
        p_up=0.6,
        expected_return_pct=1.2,
        confidence="medium",
        key_factors=["trend"],
        reasoning="x",
    )
    payload.update(overrides)
    return payload


def test_ticker_is_normalized_to_upper() -> None:
    assert Forecast(**_base(ticker="  msft ")).ticker == "MSFT"


def test_p_up_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        Forecast(**_base(p_up=1.4))
    with pytest.raises(ValidationError):
        Forecast(**_base(p_up=-0.01))


def test_unknown_direction_rejected() -> None:
    with pytest.raises(ValidationError):
        Forecast(**_base(direction="sideways"))


def test_horizon_bounds() -> None:
    with pytest.raises(ValidationError):
        Forecast(**_base(horizon_days=0))
    with pytest.raises(ValidationError):
        Forecast(**_base(horizon_days=100))
