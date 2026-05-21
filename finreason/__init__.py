"""FinReason: a small multimodal reasoning agent for financial forecasting.

The package is organized to keep three concerns crisply separated:

  - data.py    : point-in-time-safe market data access
  - tools.py   : the action surface exposed to the agent
  - agent.py   : agent implementations (LLM + heuristic baseline)
  - schema.py  : structured forecast schema (Pydantic)
  - eval.py    : backtest-style evaluation harness

This separation is deliberate: the agent never touches raw data directly,
which makes it easy to swap models, add new tools, or replay an eval.
"""

__version__ = "0.1.0"
