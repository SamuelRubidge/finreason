# FinReason

A compact Flask app: a tool-using agent produces calibrated short-horizon equity
forecasts, and a point-in-time eval harness scores those forecasts against
realized returns and several baselines.

Three ideas at the center:

1. **Tool use** — the agent calls a fixed action surface over market data; it does
   not one-shot prices from memory.
2. **Structured + text inputs** — numeric summaries (price, returns, technicals,
   relative performance) plus optional news headlines the LLM can fetch.
3. **Eval-first** — probabilistic `p_up`, Brier score, hit rate, signal-weighted
   Sharpe, bootstrap CIs, and baselines on the same replay protocol.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # optional; see Configuration

python app.py          # http://localhost:8000
# or
gunicorn app:app --bind 0.0.0.0:8000
```

No API key required: default `demo` mode runs the heuristic agent. Clone,
install, and use **Analyze** and **Evaluate** without editing config.

```bash
pytest -q   # offline; synthetic data via conftest
```

---

## What it does

### Analyze (`/`)

Given a ticker and optional `as_of` (ISO date, default today), the active agent:

1. Calls tools that slice data to `as_of` only.
2. Emits a Pydantic `Forecast`: `p_up`, direction, expected return, confidence,
   key factors, and reasoning.
3. Returns a full trace (system prompt, assistant text, tool I/O) for inspection.

### Evaluate (`/evaluate`)

Samples random historical trading dates per ticker (non-overlapping by
`horizon_days` within each ticker), replays the agent at each date, and scores
forecasts against realized forward close-to-close returns. Reports primary agent
metrics plus optional baselines on the **same dates and seed**.

LLM evals scale with `tickers × n_per_ticker` and API latency; heuristic evals
finish in seconds.

---

## Agents

| Agent | Name | Needs API key | What it uses |
| --- | --- | --- | --- |
| `LLMAgent` | `openai:<model>` | Yes | Any subset of tools + `submit_forecast` |
| `HeuristicAgent` | `heuristic-v0` | No | Price, returns, technicals, market-relative (numeric only) |
| `DriftAgent` | `drift-empirical` | No | Historical up-day rate over lookback |
| `ConstantAgent` | `constant-0.50` | No | Ignores inputs; `p_up = 0.5` |

**Baseline comparison.** `HeuristicAgent` shares the numeric tool surface with the
LLM but does **not** call `get_recent_news`. The LLM may use headlines when it
chooses to — so “beats heuristic” is not a pure reasoning-over-identical-inputs
test unless you extend the baseline or disable news in the prompt.

**Sanity controls.** Eval can run `ConstantAgent` and `DriftAgent` alongside the
primary agent to check whether any model adds signal above trivial predictors.

Select via `AGENT_MODE` or per-request `mode`:

| mode | behavior |
| --- | --- |
| `llm` | OpenAI function-calling; errors if `OPENAI_API_KEY` unset |
| `heuristic` | Deterministic rules; yfinance only |
| `constant` | Always `p_up = 0.5` |
| `drift` | Empirical up-day rate, shrunk toward 0.5 |
| `demo` (default) | LLM if key present, else heuristic |

---

## Tools (action surface)

All tools require `ticker` and `as_of` (YYYY-MM-DD). Errors return JSON with
`error_type` instead of raising into the agent loop.

| Tool | Returns |
| --- | --- |
| `get_price_summary` | Last close, SMAs, 60d high/low, distance from high |
| `get_returns_stats` | Mean/vol/skew, max drawdown over lookback |
| `get_technical_indicators` | RSI(14), SMA cross, vs moving averages |
| `get_market_relative` | Ticker vs SPY return and excess return |
| `get_recent_news` | Headlines with `published <= as_of` (best-effort; see limitations) |

The LLM also has `submit_forecast` (Pydantic schema). Step budget defaults to 6;
exhaustion yields a neutral fallback forecast so eval never hard-crashes.

---

## Configuration

`.env.example`:

```bash
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
AGENT_MODE=demo   # llm | heuristic | constant | drift | demo
```

`YFINANCE_CACHE_DIR` — optional writable cache path (containers with read-only
`$HOME` need this).

---

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/`, `/evaluate` | UI |
| `GET` | `/healthz` | `{ ok, agent }` |
| `POST` | `/api/analyze` | `{ ticker, as_of?, horizon_days?, mode? }` → forecast + trace |
| `POST` | `/api/evaluate` | `{ tickers?, n_per_ticker?, horizon_days?, seed?, mode?, include_baseline? }` |

Validation: ticker format, `as_of` not in the future, `as_of` within cached bar
range (400 with available dates if out of range). User errors are 400 with a
single `error` string; unexpected failures return 500 with traceback (dev only).

Default eval tickers when omitted: `AAPL`, `MSFT`, `NVDA`.

---

## Project layout

```
app.py                 Flask routes + request validation
finreason/
  data.py              Point-in-time yfinance access (@lru_cache per ticker)
  tools.py             Tool registry + OpenAI specs
  schema.py            Forecast, AgentResult, EvalReport (Pydantic)
  agent.py             LLM, heuristic, sanity agents, make_agent()
  eval.py              Date sampling, scoring, bootstrap CIs
templates/             Analyze + evaluate pages
static/style.css
tests/                 pytest (data, tools behavior via agents, eval math, API)
.github/workflows/ci.yml
Procfile               gunicorn, 120s timeout
```

**Data invariant.** `full_history` downloads once per ticker; tools and agents
only see rows `<= as_of`. Labels for eval (`realized_forward_return`) use future
bars the agent never receives.

---

## Eval metrics

Scored on directional forecasts only: `|p_up − 0.5| > 0` and realized return
≠ 0. Flat moves and `p_up = 0.5` are excluded from hit rate and Brier.

| Metric | Definition | Notes |
| --- | --- | --- |
| `hit_rate` | Fraction of correct directional calls | Higher is better |
| `brier` | Mean `(p_up − y)²`, `y ∈ {0,1}` | Lower is better; `null` if no directional rows |
| `mean_signed_return_pct` | Mean of `(2·p_up − 1) × realized_return` | Uses all rows |
| `sharpe_signal` | Annualized Sharpe of position weight `2·p_up − 1` | Eval lens, not a tradable backtest |
| `hit_rate_ci`, `brier_ci` | 95% bootstrap over scored rows | 2000 resamples; separates noise from signal |

Dates are spaced ≥ `horizon_days` apart within a ticker to limit overlapping
forward windows. `n_failed` and per-row `errors` are surfaced explicitly.

---

## Design choices (short)

- **Point-in-time replay** — same code path for live analyze and historical eval.
- **Calibrated `p_up`** — enables Brier; discourages overconfident prompts.
- **Compact tool JSON** — cheap traces, readable UI, shared schema for LLM and rules.
- **Fail soft in the loop** — tool errors as dicts; eval skips or records failures.
- **Runs without OpenAI** — heuristic path exercises the full stack.

---

## Limitations

- **News** — `yfinance` serves current news; we filter `published <= as_of` but
  cannot guarantee true point-in-time archives.
- **Adjusted prices** — `auto_adjust=True` uses today’s adjustment factors; fine for
  relative features, wrong for literal historical levels around splits.
- **No costs** — no fees, slippage, or borrow in Sharpe-style metrics.
- **Small N in the UI** — use bootstrap CIs; treat point estimates cautiously.
- **US equities, single horizon** — easy to extend in code; not wired in the UI.
- **Short LLM prompt** — intended to be iterated against this eval harness.

---

## Next steps (if extended)

1. **Self-consistency** — ensemble multiple LLM traces; score variance vs Brier.
2. **Distillation** — `(tool outputs) → Forecast` on logged traces; compare to LLM.
3. **Time-series encoder** — fuse raw return windows with text instead of scalar summaries only.
4. **News-aware baseline** — simple sentiment or keyword features so LLM vs heuristic is fair.

---

## License

See repository defaults; data via [yfinance](https://github.com/ranaroussi/yfinance)
(subject to Yahoo terms).
