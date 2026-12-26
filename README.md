# metaculus-minibench-bot

A dry-run-first forecasting bot pipeline for Metaculus MiniBench questions (FutureEval 2027): a free-model ensemble, deterministic anti-overconfidence guardrails, and a zero-cost budget gate. Pure Python 3 standard library — no dependencies to install.

The default mode is `--dry-run`: it runs the full pipeline offline on a mock question listing and sends nothing. Live submission is blocked unless every guard below is satisfied.

## Pipeline

One question, one pass:

```
question intake (MetaculusAdapter; fixture in dry-run)
  -> research brief (AskNewsAdapter, BudgetGate-gated, skipped at tier C_NO_RESEARCH)
  -> blind base rate P0 for binary questions (1 call, no news)
  -> forecaster ensemble (OpenRouterAdapter, ':free' model ids only;
     the BudgetGate tier plan decides how many forecasters run)
  -> aggregate.py (equal-weight pooling)
  -> guardrails.py (deterministic anti-overconfidence rules)
  -> calibration_750.py (optional, --calibration-750, default off; binary only)
  -> Metaculus forecast schema validation
  -> live only: POST forecast + one private comment
  -> one JSONL line in the run report
```

Question types handled: `binary`, `multiple_choice`, `numeric` (201-point CDF) and `discrete` (scaled finite-numeric, submitted as a CDF of `inbound_outcome_count + 1` points).

A failed question is skipped and logged with its error; it is never replaced by a 50% fallback.

## Quick start (offline)

```bash
python3 main.py                                 # dry-run, full 6-question fixture
python3 main.py --max-questions 2 --out logs/report.jsonl
python3 main.py --limit-remaining-usd 0.25      # exercise tier C_NO_RESEARCH
python3 main.py --binary-aggregate adaptive --numeric-aggregate robust_mean
```

Dry-run reads `fixtures/minibench_mock_6q.json` (a mock Metaculus `/api/posts/` listing: two binary, two multiple-choice and two numeric questions). The OpenRouter and AskNews adapters run in dry-run mode, so every request is validated and recorded with credentials redacted but never sent; missing completion text and news snippets come from deterministic offline stand-ins (`DryRunLLM` and the fixture's `mock_research` strings). The JSONL report records `"submitted": false`.

## Tests

All offline, stdlib only, no network:

```bash
python3 test_bot_scaffold.py      # 104 checks — guardrails, aggregation, budget gate
python3 test_adapters_and_cal.py  # 116 checks — adapters, payload validation, parsing, calibration simulation
python3 test_main_e2e.py          # 156 checks — end-to-end main.py on the 6-question mock fixture
python3 test_calibration_750.py   #  58 checks — calibration_750 and its optional main.py wiring
python3 test_ensemble_v2.py       #  18 checks — robust v2 aggregation candidates
python3 calibration_sim.py        # synthetic calibration benchmark (report only)
```

That is 452 checks across the five test scripts. `calibration_sim.py` is a deterministic synthetic benchmark (50 questions by default) comparing raw and guarded forecasters on binary Brier/log score, multiple-choice log score/Brier, and numeric CRPS, each scored on realized and expected outcomes.

## Repository layout

| File | Role |
|---|---|
| `main.py` | CLI, pipeline orchestration, prompt builders, response parsing, run-report JSONL, live guards |
| `adapters.py` | HTTP adapters for Metaculus, OpenRouter and AskNews: dry-run logging, secret redaction, retries with backoff, forecast payload build/validate |
| `aggregate.py` | Equal-weight pooling (binary, multiple choice, numeric CDF, scaled discrete) plus opt-in robust v2 candidates |
| `guardrails.py` | Deterministic anti-overconfidence rules for each question type |
| `budget_gate.py` | Tier ladder from the OpenRouter key balance, per-question and session caps, strict `$0` enforcement |
| `calibration_750.py` | Optional binary calibration layer (ridge blend -> bounded Platt -> extremal cap), default off |
| `calibration_sim.py` | Offline synthetic calibration benchmark |
| `state_store.py` | Persisted submission state: one forecast per question, atomic writes, corruption recovery, daily call counter |
| `fixtures/minibench_mock_6q.json` | Mock question listing for dry-run |
| `test_*.py` | Offline test suites (see above) |
| `.github/workflows/forecast_bot.yml` | Selftest gate, scheduled live run, monthly heartbeat commit |

## Modes and live guards

`--live` runs only when all of the following hold; otherwise `main.py` exits 2 without listing or submitting anything:

- `METACULUS_ALLOW_LIVE=1` is set explicitly;
- `METACULUS_TOKEN` and `OPENROUTER_API_KEY` are present (AskNews credentials `ASKNEWS_CLIENT_ID` / `ASKNEWS_SECRET` are optional, as a pair);
- a tournament filter is set (`--tournament <slug>` or `METACULUS_TOURNAMENT_SLUG`), so the bot never forecasts on all open posts;
- no personal paid-provider key is in the environment (`budget_gate.audit_env_vars` flags them).

In live mode the bot reads open questions from the tournament, refreshes the budget tier from the OpenRouter key balance, and submits each validated forecast with one private comment. Any question already recorded as submitted is skipped before any model call.

## Zero-cost budget gate

The gate reads `limit_remaining` from the OpenRouter key endpoint and picks a tier plan:

| Remaining (USD) | Tier | Forecasters | Research |
|---|---|---|---|
| >= 20 | B | 3, critic escalation allowed | yes |
| >= 10 | A | 3 | yes |
| >= 3 | A2 | 2 | yes |
| >= 0.50 | C | 1 free model | yes |
| < 0.50 | C_NO_RESEARCH | 1 free model | no |
| unknown | C | 1 free model, never paid | yes |

OpenRouter is always constructed with `free_only=True`, and the roster contains only `:free` model ids; any other model raises `BudgetViolationError` before a request is built. Per-question cap is $1.00 and session cap is $2.00. The current roster is three `nvidia/...:free` models with two `:free` fallbacks, defined at the top of `main.py`.

## Guardrails and aggregation

Guardrails (`guardrails.py`) are deterministic and side-effect free:

- **binary** — logit shrinkage λ = 0.90, hard clamp [0.03, 0.97], base-rate anchor with max log-odds deviation 2.5
- **multiple choice** — smoothing ε = 0.05, per-option floor 0.01, per-option cap 0.97
- **numeric** — tail widening w = 1.25 about the median, CDF on a 201-point uniform grid, max single-bin mass 0.20, 1% mass beyond each bound
- **discrete (scaled)** — CDF of `inbound_outcome_count + 1` points with minimum and maximum step rules

Aggregation is deliberately simple: equal weights, no stacker, no judge, no extremizer. Opt-in v2 candidates (`--binary-aggregate adaptive`, `--numeric-aggregate robust_mean`) trim a model whose answer sits far from the median and, for binary, shrink by disagreement. Every binary record also carries the shadow candidates under `aggregate.candidates` so aggregates can be re-scored after resolution.

## Optional 750 calibration layer

`--calibration-750` adds a binary-only layer (default off), fitted on an out-of-sample backtest of n = 1,316 resolved binary questions (2015–2024 public Metaculus mirror): a ridge logistic blend of base rate and evidence, bounded Platt calibration, then an extremal cap (0.02 conservative, 0.05 stress). Its own docstring records the limitation: the backtest used the opening community prediction as the evidence input, so the live LLM evidence layer must be measured against the guardrail-only baseline before the layer is relied on. The scheduled workflow does not enable it.

## Scheduled operation

`.github/workflows/forecast_bot.yml` has three jobs:

- **selftest** — runs the five offline test scripts and `calibration_sim.py`; gates the forecast job.
- **forecast** — every 20 minutes (UTC minutes 7, 27, 47) runs `main.py --live --tournament "$METACULUS_TOURNAMENT_SLUG" --daily-call-cap 40 --binary-aggregate adaptive --numeric-aggregate robust_mean --out logs/run_report.jsonl --state-path logs/submission_state.json`, with a 25-minute run budget inside a 35-minute job timeout. Submission state is carried between runs with `actions/cache`; `logs/` is uploaded as a 14-day artifact.
- **heartbeat** — monthly commit appending a line to `CHANGELOG.md` so GitHub does not disable the schedule after 60 inactive days.

Repository secrets required: `METACULUS_TOKEN`, `OPENROUTER_API_KEY`, and optionally `ASKNEWS_CLIENT_ID` / `ASKNEWS_SECRET`. Repository variable: `METACULUS_TOURNAMENT_SLUG`. The live job sets `METACULUS_ALLOW_LIVE=1` itself.

## Idempotency

`state_store.py` keeps a JSON document (`logs/submission_state.json`, not committed) with a record per question and a per-UTC-day OpenRouter call counter. A question is recorded as submitted only after the Metaculus API returns HTTP 200/201. A failed submit stays retryable; an uncertain submit (timeout, disconnect, or 5xx after the POST was sent) is recorded as `uncertain` and blocks automatic re-submission until a human confirms the outcome. Saves are atomic (`os.replace` after fsync), the previous document is kept as `.bak`, and an unreadable state file is quarantined and recovered from the backup.

## Limitations

- Free-model availability changes; the roster and fallbacks are pinned in `main.py` and fail over in order, up to two fallbacks per call.
- Dry-run output uses deterministic offline stand-ins, not model completions — it exercises the code paths, not forecast quality.
- The 750 calibration layer is off by default and was not fitted on LLM evidence.
- The bot follows the tournament rule of one forecast per question; a changed view is not re-submitted.

## License

MIT. See [`LICENSE`](LICENSE).
