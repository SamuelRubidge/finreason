# FinReason

A small Flask app that runs a tool-using LLM agent to produce a calibrated,
short-horizon equities forecast — and a backtest-style eval harness that
scores the agent against a heuristic baseline on randomly sampled
point-in-time dates.

The project is deliberately compact. Its goal is to be a tight demonstration
of three things the role description asks for:

1. **Reasoning + tool use** — an agent that calls a real action surface over
   data, not a single-shot prompt.
2. **Multimodal inputs** — the same agent reasons over numerical
   time-series (price stats, technicals, returns distribution) and text
   (news headlines).
3. **Rigorous evaluation** — point-in-time data, a calibrated probabilistic
   output, Brier score for calibration, hit rate for accuracy, and a
   signal-weighted Sharpe — with a transparent heuristic baseline running
   on identical inputs so the comparison is honest.

---

## Why these design choices

**Point-in-time discipline.** Every tool takes an explicit `as_of` date and
slices data strictly to what was knowable at that close. This is the single
invariant that makes the eval meaningful instead of a lookahead-biased toy.
It also lets the eval harness *replay* the agent at random historical dates
with the same code path used live.

**Calibrated probabilistic output.** The agent emits a Pydantic-validated
`Forecast` containing `p_up ∈ [0, 1]` rather than a bare up/down call. That
unlocks **Brier score** as a primary metric, which rewards calibration over
overconfidence — a useful pressure on the prompt.

**A heuristic baseline alongside the LLM, plus sanity baselines.** A
deterministic rule-based agent (`HeuristicAgent`) uses the *same* tools
and produces the *same* schema. Every eval also reports two cheap
controls — `ConstantAgent` (always p_up=0.5; useful for signed-return
and Sharpe baselines) and `DriftAgent` (empirical up-day rate over the
lookback) — so a reviewer can see at a glance whether the heuristic
itself adds signal before asking whether the LLM beats the heuristic.
This also means the app runs end-to-end without an API key.

**Tools return small structured dicts.** Compact JSON makes the LLM
function-calling loop cheap, makes traces readable, and means the baseline
can consume tool outputs the same way the LLM does.

**Bounded agent loop.** The LLM agent has an explicit step budget and a
fallback neutral forecast if it ever blows it. The eval harness will never
crash on a single bad run — it just skips it and keeps going.

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional: copy and edit
cp .env.example .env

python app.py                      # dev server on :8000
# or
gunicorn app:app --bind 0.0.0.0:8000
```

Open <http://localhost:8000>. Two pages:

- **Analyze** — enter a ticker (and optional `as_of`), see the forecast
  and the full reasoning + tool-call trace.
- **Evaluate** — run a backtest-style eval across a set of tickers and
  see the LLM agent vs. the heuristic baseline side by side.

### Modes

The app picks an agent via `AGENT_MODE` (or the request body):

| mode | behavior |
| --- | --- |
| `llm` | OpenAI function-calling (requires `OPENAI_API_KEY`) |
| `heuristic` | deterministic baseline, no network calls beyond market data |
| `demo` (default) | LLM if a key is set, otherwise heuristic |

This means a reviewer can clone, `pip install`, and run **without ever
touching a config file** — they will see the full app and a real eval,
just using the baseline agent.

---

## Layout

```
app.py                      Flask app + JSON API
finreason/
  data.py                   point-in-time-safe yfinance access (cached)
  tools.py                  the agent's action surface
  schema.py                 Forecast (Pydantic)
  agent.py                  LLMAgent, HeuristicAgent, factory
  eval.py                   backtest-style eval harness
templates/                  index.html, evaluate.html
static/style.css            minimal modern UI
requirements.txt
Procfile                    gunicorn entrypoint for deploys
```

---

## Eval metrics, briefly

- **hit_rate** — directional accuracy on calls where `|p_up − 0.5| > 0`
  and the realized return is non-zero (ambiguous flat moves are excluded).
- **brier** — mean `(p_up − y)²` with `y ∈ {0,1}`, computed over the
  *same* directional, non-flat subset as hit rate. *Lower is better.*
  A perfect calibrated oracle scores 0. Agents that always predict
  `p_up = 0.5` (e.g. `ConstantAgent`) score `null` here by design — the
  theoretical Brier floor for a constant 0.5 predictor is 0.25, but we
  only report Brier when the forecast takes a side.
- **mean_signed_return_pct** — average realized return times the sign of
  the call. Crude but interpretable.
- **sharpe_signal** — annualized Sharpe of a strategy that takes position
  weight `2·p_up − 1 ∈ [-1, 1]` and realizes the horizon return. This
  rewards *calibration*, not just accuracy — a confident, correct call
  contributes more than a hedged one. Treat as an eval lens, not a
  tradable claim. Eval dates are sampled non-overlapping within a ticker
  (gap ≥ `horizon_days`) so the i.i.d. assumption isn't grossly violated;
  `std` uses `ddof=1`.
- **brier_ci / hit_rate_ci** — 95% percentile-bootstrap CIs over scored
  rows (2k iterations). These exist so that "0.235 vs 0.241" is visibly
  noise and "0.20 vs 0.24" is visibly signal.

---

## Honest limitations

These are the things I would prioritize next if this were a real project,
and that I would expect a reviewer to push on:

- **News point-in-time is best-effort.** `yfinance` returns
  current-as-of-fetch news; we filter by `published <= as_of` but cannot
  guarantee no survivorship effects. A production version would index
  news from a snapshotted source (e.g. an EDGAR or RavenPack feed).
- **Prices are auto-adjusted.** `yfinance.history(auto_adjust=True)`
  returns split/dividend-adjusted OHLC computed from *currently-known*
  factors, not what a trader actually saw at `as_of`. This is
  price-neutral (no directional bias) but can shift the level of
  SMA-cross features across major corporate actions.
- **No transaction costs, no slippage, no borrow.** The Sharpe number is
  an eval signal, not a backtest of a deployable strategy.
- **Small sample sizes.** With the LLM agent, N ≈ tens of forecasts per
  run is realistic from a UI. The eval now reports 95% bootstrap CIs
  alongside point estimates so this is visible rather than hidden.
- **Single horizon, US equities only.** Both are trivial to relax — the
  data layer accepts any yfinance ticker and the eval accepts any horizon.
- **Prompt is short.** A real research project would iterate on the
  prompt with the eval as ground truth (this is essentially what the
  setup here enables).

---

## What I'd build next

Given another day on this:

1. **Self-consistency over the LLM agent.** Sample N traces, ensemble the
   `p_up`s, and report the variance — a free calibration improvement and
   a knob the eval can directly score.
2. **Distillation target.** With a corpus of LLM traces on
   diverse point-in-time samples, fine-tune a small model on `(tool
   outputs) → Forecast` and see how far a 1B-scale model gets toward
   matching the LLM on Brier — the kind of "efficient training"
   experiment the role mentions.
3. **Time-series modality, properly.** Replace the scalar summaries from
   `get_returns_stats` with a small encoder over the raw returns window,
   fused with the textual context inside the agent. This is the
   multimodal direction the role explicitly calls out.
