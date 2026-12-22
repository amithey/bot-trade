# BotTrade

[מעקב ניסויים ותוצאות V7–V17](research/2026-12-22/README.md) · [דוח V17](docs/v17-results-2026-12-22.md) · [מבחני הסף](data/v17/criteria.csv)

An AI trading bot with a RAG-backed knowledge base, four selectable strategy
modes, a live Streamlit dashboard, and a multi-tenant layer that lets other
people run it on their own Anthropic key.

Paper-trading only — every position is virtual, tracked in a local portfolio,
never touching a real brokerage.

## What it does

- **Ingests trading knowledge** from YouTube transcripts and web articles into
  a local ChromaDB vector store, and retrieves the relevant strategy for the
  current market state before every decision.
- **Reads the market** — price, volume and a 38-indicator technical
  committee (trend / momentum / volatility / volume) computed in pure
  pandas/numpy, no external TA library.
- **Decides via one of four strategy modes**, selectable per session:

  | Mode | What decides | Calls Claude? |
  | --- | --- | --- |
  | `COMMITTEE` | 38 indicators vote, followed by the entry research gate | No model calls |
  | `AI` | Claude alone, with RAG context | 1 call/cycle |
  | `HYBRID` | Committee votes, Claude reviews the tally | 1 call/cycle |
  | `BOARDROOM` | 8 analyst personas + a chairman, in parallel | ~9 calls/cycle |

- **Manages risk automatically** — stop-loss, take-profit, a consecutive-loss
  circuit breaker, a tilt cooldown after a bad trade, a daily loss/profit
  halt, and a slippage model so paper fills aren't unrealistically clean.
- **Backtests** the committee strategy over years of daily data in under a
  second (fully vectorized, zero API calls), with a parameter-sweep optimizer.
- **Runs live** in a Streamlit dashboard: portfolio, analytics, sector
  heatmap, watchlist scanner, and a knowledge-base manager — see
  [Dashboard pages](#dashboard-pages) below.

### Entry research and validation

Live decisions use validated, completed candles, with at most one strategy
decision per symbol and interval per candle during an engine session. Risk
exits still run between candles. Stale data blocks strategy decisions; daily
fallback data cannot authorize a new intraday entry.

Every strategy's BUY candidate passes a shared entry gate. Balanced and
Aggressive require an established upward trend and a confirmed pullback or
breakout, sufficient volume, and a limit on price extension. Conservative
uses stricter volume and extension thresholds. Micro-Scalp also permits an
explicit countertrend reversal setup. A post-close jump greater than one ATR
blocks chasing the entry. These rules are testable hypotheses, not a trained
model or a demonstrated improvement in returns. SELL and protective exits
are not restricted by this entry gate.

The Live page's **Entry research** tab exposes the regime, setup, evidence,
failed checks, and candidate versus filtered signal. Public news is fetched
asynchronously with source links and publication dates; unavailable data is
reported explicitly. Headlines and available fundamentals provide context;
they do not become automatic order triggers in Committee mode. Committee
signal strength is a vote heuristic, not a calibrated probability of profit.

In **Committee Lab**, compare the original vote-only policy with the entry
filter on the final 30% of a chronological dataset. Earlier bars warm the
indicators; the comparison uses fixed defaults without parameter fitting.
The lab models next-open fills and fees, but does not reproduce live sizing,
slippage, stops or partial exits. Optimizer results are in-sample and must
not be presented as independent validation. Repeatedly choosing rules after
viewing the same evaluation window also compromises its independence.

### Multi-tenant / hosting a shared instance

BotTrade can run as a single-user tool on your own machine, or be hosted for
other people:

- **Bring-your-own-key** — a visitor can supply their own Anthropic API key
  in Settings; their tokens bill to their own account, not yours.
- **Shared decision cache** — a verdict on one symbol for one bar is
  identical for every user watching it, so it's computed once and reused.
  API cost scales with symbols under watch, not with headcount.
- **Plans and a usage ledger** — Free / Pro / Desk tiers with per-mode and
  per-interval limits, and a full spend breakdown per user (`saas/`).
- **Per-account portfolios and identity** — each signed-in user gets their
  own virtual portfolio and trading profile, persisted to disk and
  reattached automatically after a refresh or restart.

See [DEPLOY.md](DEPLOY.md) for hosting this for other people, including
setting up per-person sign-in.

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/amithey/bot-trade.git
cd bot-trade

python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY (get one at console.anthropic.com)

python -X utf8 -m streamlit run dashboard/app.py
```

Open `http://localhost:8501`. No `ANTHROPIC_API_KEY`? `COMMITTEE` mode still
works fully — it makes no API calls at all.

### Optional: backtesting extras

`vectorbt`-based backtesting (`backtesting/backtest_runner.py`) needs a
separate numpy/pandas generation the rest of the project doesn't use:

```bash
pip install -r requirements-backtesting.txt
```

The dashboard's own **Committee Lab** page backtests without this — it's
pure pandas/numpy and needs no extra install.

### Optional: dev tools

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Command-line usage

`main.py` exposes the pipeline directly, without the dashboard:

```bash
# Ingest a YouTube video into the knowledge base
python main.py ingest --url "https://www.youtube.com/watch?v=XXX" --title "RSI Strategy"

# Run one live decision on a ticker
python main.py decide --ticker QQQ

# Run a historical backtest
python main.py backtest --ticker QQQ --start 2023-01-01 --end 2023-12-31 --capital 10000

# Show knowledge base status
python main.py status
```

## Dashboard pages

| Page | What it's for |
| --- | --- |
| **app** (live) | Start/stop the bot, watch it trade in real time, KPI strip |
| Portfolio | Positions, trade history, safety status |
| Settings | Plan, API key, trading profile, watchlist |
| Knowledge | Ingest YouTube/articles into the RAG knowledge base |
| Market Research | Free-form macro research from Claude |
| Sector Heatmap | Cross-sector performance at a glance |
| Watchlist Scanner | Scan a list of tickers for setups |
| ML Lab | Train/evaluate the ML models under `ml/` |
| Analytics | Sharpe/Sortino/Calmar, drawdown, attribution |
| Committee Lab | Backtest the 38-indicator strategy, parameter sweep — no API calls |
| Trend Scanner | Daily & 4H multi-asset trend following, Chandelier trailing stops, Core/Satellite regime allocation |
| Usage and Billing | Per-account spend, cache savings, cost estimator |

## Project layout

```
config/            Settings (pydantic-settings) and risk-profile envelopes
market_data/        Price fetching + hand-rolled technical indicators
strategy/           The 38-indicator committee + its backtester
rag/                ChromaDB retrieval over the ingested knowledge base
knowledge_ingestion/ YouTube + article scrapers that feed the knowledge base
decision_engine/    AITradingEngine (Claude) + the analyst boardroom
risk/               Circuit breakers, cooldowns, slippage modeling
portfolio/          Virtual account: positions, trade log, P&L
trading/            The live engine loop + the per-account engine registry
saas/               Plans, BYOK, usage ledger, the shared decision cache
dashboard/          Streamlit app, pages, identity/auth, shared UI helpers
analytics/          Performance metrics for the Analytics page
backtesting/        vectorbt-based backtester (opt-in extra)
ml/                 ML models used by the ML Lab page
news/               News/sentiment feed
notifications/      Telegram / webhook / in-app toast dispatch
tools/              Operational scripts (e.g. load-testing live engines)
tests/              pytest suite, run in CI on every push and PR
```

## Testing

The paper engine includes an independent trailing-profit monitor. See
[profit protection](docs/PROFIT_PROTECTION.md) for the initial thresholds,
polling limitations and an isolated local simulation.

### Net accounting and offline diagnosis

Closed-trade P&L includes allocated entry commissions and exit commissions,
including partial long sales and short covers. Account-level open P&L deducts
paid entry fees; position price returns remain gross for protective stops.
Portfolio schema 5 preserves remaining entry fees, trailing-profit state and cash transfers.
Older complete journals are migrated in memory on load; incomplete histories are rejected. Keep a
backup before upgrading: older application versions cannot load schema 5.
The dashboard preserves an unloadable account file and stops rather than
silently replacing the account with a fresh balance.

Use **Manage funds** to deposit, withdraw, or archive and reset a paper account.
See [funding behavior](docs/FUNDING.md) for accounting and persistence details.

Inspect a saved account without fetching prices or running the engine:

```bash
python -m tools.audit_portfolio path/to/portfolio.json
```

The JSON report separates gross price outcomes, commissions, net P&L and
accounting discrepancies. Exit fills include partial sales; they must not be
presented as independent round trips. See the [audit and development roadmap](docs/TRADING_AUDIT_2026-09-15.md).

### Dashboard and execution hardening

- Shared colors, typography, responsive layout and reduced-motion styles live
  in `dashboard/theme.py`; account/session helpers stay in `_shared.py`.
- The command center explains the selected strategy's analysis coverage and
  the active profile's exposure, stop-loss and take-profit limits.
- `risk/sizing.py` applies the smaller of the user and profile caps to total
  exposure in a symbol, including existing holdings and entry fees. Pyramiding
  only adds to profitable positions; smaller analyst allocations are respected.
- Portfolio orders and marks reject non-finite or non-positive prices and
  quantities before changing balances.
- Fundamental snapshots include growth, margins, return on equity, free cash
  flow and leverage when provided. Missing metrics remain unavailable; the AI
  prompt explicitly distinguishes missing evidence from valuation conclusions.

These changes improve software behavior; they do not establish investment
performance. Execution remains virtual. Fundamental snapshots are current
provider data, not point-in-time statements suitable for historical backtests.

Focused regression checks:

```bash
python -m pytest -q tests/test_execution_safety.py tests/test_market_data.py tests/test_risk.py
```

```bash
pytest -q
```

No network calls or real API key required — every test that
touches an Anthropic key uses a fake one. Runs automatically on every push
and pull request via GitHub Actions (`.github/workflows/tests.yml`); a PR
with failing tests cannot merge to `main`.

## Deployment

See [DEPLOY.md](DEPLOY.md) — Docker, environment variables, per-person
sign-in (OIDC), the shared-password gate, and a production checklist.

## License

MIT — see [LICENSE](LICENSE).


### Research v2

The engine now passes a versioned measured-evidence packet to AI, Hybrid and
all Boardroom seats. It describes candle rejection and failed resistance
breaks, supplied fundamental metrics and missing coverage, plus account-local
realized exit-fill history. The shared decision cache includes this packet
so different account histories cannot accidentally reuse a personal briefing.
Committee remains deterministic; it records the same research context but
has no language-model reasoning or automatic retraining.

Execution blocks both upward and downward moves beyond one ATR from the
analyzed close, and a breakout that has returned below prior resistance.
The lab entry filter applies the same price conditions. Executed trade
reasoning retains the research version, candle timestamp and entry rationale.
The chart exposes history windows, layer visibility, drawing tools and focus
mode; old trades outside the chart window do not stretch its time axis.

The playbook references Fidelity's ATR and support/resistance guides and the
SEC's guide to company reports (links appear in Entry research). These sources
explain concepts; they do not validate this implementation's thresholds.
No new predictive model was trained and no improved market return is claimed.


### Workspace appearance

The sidebar exposes Agent, Portfolio, Research and Settings; specialist
routes remain under Advanced tools. Account identity, billing links and the
strategy guide live in Settings. The live desk shows agent status and three
account metrics, with detailed evidence progressively disclosed below the
chart. Resetting the paper portfolio is an account-level control in Settings.

Settings > Appearance stores validated accent/background preferences in a
per-account `.appearance.json` file beside the account profile. Styling is
session scoped; semantic buy/sell colors remain unchanged. Style-only HTML
uses Streamlit's non-layout container to avoid blank spacer rows. Fullscreen
uses the browser Fullscreen API from an explicit button click, with an F11
fallback when the embedding browser denies it. Escape exits fullscreen.
