# Accuracy

How well ffgraph predicts **weekly half-PPR fantasy points** (receptions worth 0.5), and how to reproduce the numbers.

These figures come from walk-forward runs of the scripts listed at the end, using the current production feature set in `ffgraph/calib.py` (`FEATS`). Nothing here is estimated by hand. Scoring is the default half-PPR config; other scoring presets have not been separately backtested.

## What is predicted

For each skill player (QB, RB, WR, TE) in each regular-season game, the production model outputs a point projection. It starts from a decayed trailing average of recent games, replaces that with a calibrated blend of trailing points, volume, Vegas implied team total, opponent strength, and a few injury/starter flags, then applies a log adjustment from the injury-impact graph (teammates out or returning).

Kickers are included in the graph-only backtest (standard kicker scoring) but are not part of the calibrated production baseline. DST is not modeled.

## How it is measured

**Walk-forward, no peeking.** For week *w* of a test season, coefficients are fit only on 2023 through the previous season, plus earlier weeks of the test season. Training for the calibrated baseline matches `calib.fit_for` and includes Questionable-but-inactive QB rows (actuals set to 0). Evaluation is restricted to players who **actually played** that week and who had **at least 3 games** in their trailing baseline — the same population as `ffgraph.backtest`.

**Seasons.** 2025 is a full-season holdout (weeks 1–18). 2026 is the completed regular-season weeks as of this run (weeks 1–12). 2022 is used when shrinking some opponent features, but is not scored as a holdout for the full production model.

**Metrics** (all in half-PPR points unless noted):

- **MAE** and **RMSE** versus actual weekly points.
- **Bias:** mean (prediction − actual).
- **Spearman ρ:** mean rank correlation within each position-week, keeping weeks with at least 8 players.
- **MAE gain CI:** 95% bootstrap interval on the per-row MAE improvement versus the raw trailing baseline (2,000 resamples, same helper as `ffgraph.backtest_calib`).

**Baselines and comparisons.**

- **Raw trailing average:** decayed mean of the last eight active games (prior-season games down-weighted). This is the naive baseline.
- **Production calibrated baseline:** `calib.FEATS` (volume terms, implied team total, opponent DvP for QB and RB, implied-total deviation for RB/TE, QB Questionable flag, new-starter seed).
- **Production + graph:** that baseline multiplied by the v1 residual graph adjustment (`exp(log_adj)`).
- **FantasyPros ECR:** weekly consensus ranks from the [DynastyProcess archive](https://github.com/dynastyprocess/data). Points are a quadratic map from `log(ECR)` to actuals, **fit in-sample** on the test-season matched rows — this is slightly generous to the experts. Rank ρ uses the ranks directly. The archive does not cover every week (2025 comparison starts in week 2).

## Headline results

### 2025 holdout (weeks 1–18, 6,143 player-weeks)

| Model | MAE | RMSE | Spearman ρ |
|---|---:|---:|---:|
| Raw trailing average | 3.882 | 5.667 | 0.600 |
| Production calibrated baseline | 3.811 | 5.485 | 0.612 |
| Production + graph | 3.790 | 5.479 | 0.613 |

The production model (with graph) cuts MAE by **0.092** points per player-week versus the raw trailing average (bootstrap 95% CI **0.060 to 0.127**). Most of that gain is from the calibrated baseline; the graph adds a smaller increment.

Versus FantasyPros on the 5,172 player-weeks that match the archive (84%):

| Model (ECR-matched rows) | MAE | RMSE | Spearman ρ |
|---|---:|---:|---:|
| ECR-implied points | 3.814 | 5.405 | 0.638 |
| Production + graph | 3.899 | 5.613 | 0.591 |
| 50/50 blend of the two | 3.808 | 5.445 | 0.628 |

ECR ranks players better than the model in 2025. A simple 50/50 blend roughly matches ECR on MAE.

By position, production + graph versus the raw trailing average and versus ECR:

| Pos | n | Raw MAE | Prod+graph MAE | Raw ρ | Prod+graph ρ | ECR n | ECR MAE | ECR ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QB | 629 | 6.673 | 6.656 | 0.423 | 0.420 | 519 | 6.314 | 0.456 |
| RB | 1,508 | 4.112 | 3.964 | 0.732 | 0.743 | 1,247 | 4.208 | 0.751 |
| WR | 2,445 | 3.797 | 3.718 | 0.607 | 0.626 | 2,089 | 3.678 | 0.655 |
| TE | 1,561 | 2.668 | 2.578 | 0.637 | 0.660 | 1,317 | 2.673 | 0.693 |

The graph does not move QB projections in this holdout (prod and prod+graph are identical at QB). Gains are concentrated at RB, WR, and TE.

### 2026 in-season (weeks 1–12, 4,035 player-weeks)

| Model | MAE | RMSE | Spearman ρ |
|---|---:|---:|---:|
| Raw trailing average | 3.930 | 5.682 | 0.601 |
| Production calibrated baseline | 3.864 | 5.504 | 0.623 |
| Production + graph | 3.854 | 5.503 | 0.623 |

MAE gain for production + graph versus raw trailing: **0.076** (CI **0.032 to 0.119**).

Versus FantasyPros on 3,905 matched rows (97%):

| Model (ECR-matched rows) | MAE | RMSE | Spearman ρ |
|---|---:|---:|---:|
| ECR-implied points | 3.834 | 5.410 | 0.639 |
| Production + graph | 3.930 | 5.576 | 0.610 |
| 50/50 blend of the two | 3.837 | 5.424 | 0.639 |

| Pos | n | Raw MAE | Prod+graph MAE | Raw ρ | Prod+graph ρ | ECR n | ECR MAE | ECR ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QB | 400 | 6.372 | 6.162 | 0.473 | 0.491 | 394 | 6.007 | 0.526 |
| RB | 965 | 4.238 | 4.184 | 0.725 | 0.738 | 913 | 4.232 | 0.734 |
| WR | 1,576 | 3.916 | 3.872 | 0.587 | 0.612 | 1,537 | 3.852 | 0.637 |
| TE | 1,094 | 2.786 | 2.693 | 0.620 | 0.649 | 1,061 | 2.659 | 0.663 |

Again the graph does not change QB MAE in this window; the QB gain versus raw trailing is from the calibrated baseline (including the new-starter seed and Questionable flag).

## Injury-graph adjustment alone

`python3 -m ffgraph.backtest_resid` applies the v1 residual graph on top of the **raw** trailing average (no calibrated baseline). “Affected” rows are player-weeks where at least one key teammate absence (or return) produced a nonzero log adjustment.

| Test | Population | n | MAE baseline | MAE + graph | MAE gain (95% CI) | Direction hit rate | Spearman ρ base → graph |
|---|---|---:|---:|---:|---|---:|---|
| 2025 weeks 1–18 | Affected | 2,580 | 4.892 | 4.818 | 0.074 (0.051, 0.098) | 0.571 | 0.503 → 0.500 |
| 2025 | Affected and adjustment ≥ 10% | 361 | 5.095 | 4.890 | 0.206 (0.085, 0.324) | — | — |
| 2025 | All evaluable (incl. K) | 6,747 | 3.888 | 3.860 | — | — | 0.503 → 0.500 |
| 2026 weeks 1–12 | Affected | 1,686 | 4.938 | 4.896 | 0.043 (0.015, 0.069) | 0.521 | 0.504 → 0.501 |
| 2026 | All evaluable (incl. K) | 4,459 | 3.914 | 3.898 | — | — | 0.504 → 0.501 |

Direction hit rate is how often the sign of the graph adjustment matches the sign of (actual − raw baseline). It is **not** a start/sit hit rate. Rank correlation is essentially unchanged; the graph is a small points correction. On 2025 affected rows it helped RB/WR slightly and was near zero or slightly worse for TE and K; QB is rarely in the affected set.

Adding the graph’s point delta to in-sample ECR-implied points on affected, ECR-matched rows reduced MAE from 4.669 to 4.620 in 2025 (n = 2,289) and from 4.640 to 4.629 in 2026 (n = 1,684) — a small increment beyond what the expert ranks already contain.

## Known limitations

- Results are for **half-PPR**. Other `config.yaml` scoring presets will change the point values; they have not been re-run as holdouts.
- The ECR-to-points conversion is fit in-sample on the test season, so the ECR MAE is a best-case reading of the ranks, not a true forecast.
- The DynastyProcess archive does not include every week (no 2025 week 1; 2024 starts in week 4). Week assignment uses that season’s first regular-season kickoff from the nflverse schedule.
- Kickers are only in the graph backtest; DST has no projection at all.
- The model does not emit prediction intervals, so there is no interval-calibration result.
- There is no automated start/sit accuracy (e.g., “picked the higher-scoring of two rostered players”). The closest published figure is the graph direction hit rate above.
- Feature blocks were chosen by holdout tests (see [`ffgraph/README.md`](ffgraph/README.md)); quoting those older incremental tables without re-running them would drift as `FEATS` changes. The numbers in this file supersede them for the current production model.

## Commands to reproduce

From `ffgraph/`, after `pip install -r requirements.txt` and a data download (`./run_weekly.sh <season> <week>` or `PYTHONPATH=. python3 -c "from ffgraph import data; data.download(); data.build()"`). The first run also builds walk-forward residual backtests in `out/` if they are missing. Default scoring is half-PPR (`config.example.yaml`).

```bash
cd ffgraph
export PYTHONPATH=.

# v1 injury graph on the raw trailing average (writes out/backtest_<year>_resid_metrics.json)
python3 -m ffgraph.backtest_resid 2025
python3 -m ffgraph.backtest_resid 2026

# Volume-term calibration variants vs the raw baseline (writes out/backtest_<year>_calib_metrics.json)
python3 -m ffgraph.backtest_calib 2025

# Current production model, with and without the graph, vs trailing average and ECR
# (writes out/backtest_<year>_prod_metrics.csv)
python3 -m ffgraph.backtest_prod 2025 2026
```

`backtest_prod` is the source of the headline tables. It will take a few minutes once processed nflverse tables are in `data/proc/`. Opponent-feature ablations (which terms were kept) can be re-run with `python3 -m ffgraph.backtest_oppd 2025 2024`.
