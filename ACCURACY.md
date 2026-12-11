# Accuracy

How well ffgraph predicts **weekly half-PPR fantasy points** (receptions worth 0.5), and how to reproduce the numbers.

The headline tables below come from walk-forward runs of the scripts listed at the end, using the pre-stack production feature set in `ffgraph/calib.py` (`FEATS`; the model through Dec 10 2026). They have not been re-run for the Dec 11 stack; the experiments section has the current numbers. The [experiments section](#experiments-and-the-production-stack-ecr-blend--role-change) covers candidate improvements on 2023–2025 holdouts, including the stack (ECR blend + role-change features) that beats out-of-sample ECR on MAE and went into production on Dec 11 2026. Nothing here is estimated by hand. Scoring is the default half-PPR config; other scoring presets have not been separately backtested.

## What is predicted

_Since Dec 11 2026 the QB/RB/WR/TE baseline is the stack described in the experiments section (ECR blend + role-change features); the paragraph below describes the earlier calibrated baseline that the stack builds on._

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

## Experiments and the production stack (ECR blend + role change)

`python3 -m ffgraph.experiments` runs the experiment plan below in order. It uses a stricter, longer walk-forward harness than the headline tables above, which describe the earlier production model (calibrated baseline + graph, before the stack below). **The two kept changes (1a + 4) were promoted to production on Dec 11 2026** as `ffgraph/stack.py` (see [Production status](#production-status)). All numbers in this section were re-run with the Week-13 QB fix N1 (`calib.SEED_CONTAM`) on, so the “old” baseline here is the model that was in production just before the switch (K1, the kicker shrinkage, does not touch QB/RB/WR/TE).

**Harness.**

- **Training:** for test season *S*, week *w*, fit on 2022 through *S*−1 plus weeks < *w* of *S*. Training starts in 2022 (not 2023), so 2023 can be a holdout.
- **Graph:** v1 graph log-adjustments come from `backtest_resid <year> --from2022`, which trains on every completed season from 2022 instead of 2024–25 only. The default `backtest_resid` and the tables above are unchanged. It needs `backtest.run(2022, range(5, 19), …, tag="_v1_season_all")`; 2022 weeks 1–4 have too little history to fit edges.
- **Holdouts:** 2023, 2024 and 2025 (weeks 1–18 each). 2026 weeks 1–12 is an out-of-sample check that does not affect any decision.
- **Population:** same as above: players who played, with ≥ 3 baseline games, QB/RB/WR/TE, half-PPR.

**Keep rule.** Each candidate is compared with the current stack (the incumbent). It is kept only if all of these hold:

- MAE improves in **each** of 2023, 2024 and 2025.
- Weekly Spearman ρ drops by no more than 0.005 in any of those seasons.
- The pooled 2023–25 MAE gain has a 95% bootstrap CI above 0.

The bootstrap resamples whole (season, week) slates, 2,000 draws. This is stricter than the row bootstrap used elsewhere in this file. Kept changes stack in order.

**ECR handling.**

- **Out-of-sample map:** ECR points come from a per-position quadratic in log(ECR), fit only on training rows with archive ranks. This replaces the in-sample map used above.
- **No post-kickoff ranks:** the archive is scraped on Fridays, so ranks are blanked for any game that kicked off on or before the scrape date (Thursday and holiday games).
- **Fallback:** rows without ECR fall back to the model. These are archive gaps (2024 weeks 1–3, week 18 every year, week 1 in 2023 and 2025) and Thursday games.

### Experiments log

Δ = candidate − incumbent. Negative ΔMAE and ΔRMSE are better. The CI is the 95% cluster-bootstrap interval on the MAE **gain** (incumbent MAE − candidate MAE), so a positive interval means the candidate is better. The pooled column is the one the keep rule uses; per-season CIs are for context.

| # | Candidate | vs | 2023 ΔMAE (CI) | 2024 ΔMAE (CI) | 2025 ΔMAE (CI) | Pooled gain (CI) | ΔRMSE 23/24/25 | Δρ 23/24/25 | 2026 wk1–12 ΔMAE (CI) | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| 1a | ECR OOS map + learned blend with model (graph multiplier after) | prod+graph | -0.072 (0.021, 0.127) | -0.048 (0.021, 0.075) | -0.077 (0.040, 0.114) | 0.066 (0.041, 0.090) | -0.093 / -0.072 / -0.125 | +0.020 / +0.014 / +0.030 | -0.104 (0.053, 0.161) | **Kept** |
| 1b | ECR OOS map + learned blend, graph as a learned feature instead of a multiplier | 1a | +0.014 (-0.028, -0.002) | +0.010 (-0.019, -0.002) | +0.015 (-0.021, -0.010) | -0.013 (-0.019, -0.008) | +0.006 / -0.003 / -0.000 | +0.000 / -0.001 / -0.000 | +0.010 (-0.021, 0.000) | Dropped |
| 2a | Vegas: implied total (all pos) + team spread | 1a | -0.007 (0.002, 0.013) | +0.004 (-0.009, 0.001) | +0.003 (-0.007, 0.001) | 0.000 (-0.003, 0.003) | -0.004 / +0.001 / +0.003 | -0.000 / -0.001 / -0.000 | -0.000 (-0.005, 0.005) | Dropped |
| 2b | Final injury/practice status for all positions (Q, Limited, DNP, Doubtful; Q-inactive rows in training) | 1a | +0.001 (-0.010, 0.009) | -0.004 (-0.007, 0.016) | -0.003 (-0.008, 0.013) | 0.002 (-0.004, 0.008) | +0.015 / +0.009 / +0.015 | -0.003 / -0.001 / -0.002 | -0.003 (-0.004, 0.009) | Dropped |
| 2c | Depth-chart starter change (promoted / demoted vs prior 2 weeks) | 1a | -0.003 (0.000, 0.006) | +0.004 (-0.007, -0.000) | +0.002 (-0.005, 0.001) | -0.001 (-0.003, 0.001) | -0.001 / +0.003 / +0.003 | -0.000 / -0.001 / -0.001 | +0.001 (-0.003, 0.001) | Dropped |
| 3a | Red-zone usage baselines (rz targets, rz carries, goal-line carries) | 1a | -0.003 (-0.004, 0.009) | -0.001 (-0.006, 0.008) | +0.004 (-0.009, 0.000) | -0.000 (-0.004, 0.004) | -0.005 / -0.001 / +0.009 | +0.000 / -0.000 / -0.000 | +0.001 (-0.004, 0.001) | Dropped |
| 3b | Usage-first two-stage (predict carries/targets/RZ looks, then points) | 1a | -0.008 (0.001, 0.015) | -0.001 (-0.007, 0.010) | -0.003 (-0.006, 0.012) | 0.004 (-0.000, 0.009) | -0.007 / -0.004 / +0.002 | -0.001 / -0.000 / -0.000 | -0.001 (-0.007, 0.008) | Dropped (CI includes 0) |
| 4 | Role change: last-2 snap/target/carry trend, last-3 points vs baseline, team-change flag | 1a | -0.014 (-0.002, 0.031) | -0.021 (0.008, 0.034) | -0.008 (-0.004, 0.018) | 0.014 (0.006, 0.022) | +0.002 / -0.012 / +0.005 | -0.003 / +0.004 / +0.001 | -0.004 (-0.004, 0.013) | **Kept** |
| 5 | Team-specific QB->RB edge (residual by starting QB, shrinkage k=30) | 1a+4 | +0.003 (-0.008, 0.001) | +0.001 (-0.006, 0.003) | -0.003 (-0.001, 0.007) | -0.001 (-0.003, 0.002) | +0.003 / +0.005 / +0.003 | -0.001 / -0.001 / -0.001 | +0.003 (-0.005, 0.000) | Dropped |

Experiment 4 passes on the pooled CI and on point improvement in every holdout season, though its 2023 and 2025 CIs on their own include 0.

### New stacked baseline (1a + 4) vs the old one and vs ECR

All evaluable rows:

| Season | n | Raw trailing MAE | Prod+graph MAE (old) | **New stack MAE** | New stack RMSE | ρ old → new | MAE gain vs old (CI) |
|---|---:|---:|---:|---:|---:|---|---|
| 2023 | 6,245 | 3.731 | 3.702 | **3.616** | 5.197 | 0.638 → 0.655 | 0.086 (0.032, 0.144) |
| 2024 | 6,176 | 3.819 | 3.779 | **3.711** | 5.349 | 0.637 → 0.655 | 0.068 (0.044, 0.095) |
| 2025 | 6,143 | 3.882 | 3.785 | **3.700** | 5.332 | 0.618 → 0.648 | 0.084 (0.046, 0.125) |
| 2023–25 | 18,564 | 3.810 | 3.755 | **3.675** | 5.293 | 0.631 → 0.653 | 0.080 (0.055, 0.105) |
| 2026 wk 1–12 (OOS check) | 4,035 | 3.930 | 3.852 | **3.744** | 5.354 | 0.626 → 0.650 | 0.108 (0.050, 0.167) |

ECR-matched rows (pre-kickoff ranks only), ECR on its **out-of-sample** points map:

| Season | n | ECR (OOS map) MAE / ρ | Old prod+graph MAE / ρ | **New stack MAE / ρ** | New − ECR MAE gain (CI) |
|---|---:|---|---|---|---|
| 2023 | 4,885 | 3.609 / 0.650 | 3.681 / 0.617 | **3.589** / 0.646 | 0.020 (0.003, 0.037) |
| 2024 | 3,902 | 3.794 / 0.627 | 3.828 / 0.609 | **3.748** / 0.635 | 0.047 (0.016, 0.079) |
| 2025 | 4,719 | 3.832 / 0.640 | 3.889 / 0.598 | **3.784** / 0.639 | 0.048 (0.017, 0.075) |
| 2023–25 | 13,506 | 3.741 / 0.640 | 3.796 / 0.608 | **3.703** / 0.640 | 0.037 (0.021, 0.053) |
| 2026 wk 1–12 | 3,525 | 3.824 / 0.643 | 3.909 / 0.616 | **3.791** / 0.642 | 0.032 (-0.002, 0.067) |

By position, 2023–25 pooled:

| Pos | n | Old MAE / ρ | New MAE / ρ | ECR-matched n | ECR (OOS) MAE / ρ | New on same rows MAE / ρ |
|---|---:|---|---|---:|---|---|
| QB | 1,900 | 6.242 / 0.498 | 6.113 / 0.529 | 1,289 | 6.145 / 0.467 | 6.109 / 0.470 |
| RB | 4,550 | 3.959 / 0.730 | 3.909 / 0.745 | 3,321 | 4.103 / 0.736 | 4.021 / 0.741 |
| WR | 7,465 | 3.774 / 0.644 | 3.668 / 0.667 | 5,479 | 3.715 / 0.679 | 3.678 / 0.679 |
| TE | 4,649 | 2.509 / 0.651 | 2.462 / 0.670 | 3,417 | 2.522 / 0.678 | 2.527 / 0.672 |

On the same rows, the new stack beats ECR on MAE in every holdout season and ties it on rank correlation. The old model trailed ECR on both. Most of the gain comes from 1a. At QB the stack and ECR are within 0.04 MAE; at TE ECR is still slightly better on matched rows.

### Start/sit hit rate

**Setup:**

- Within each season, week and position, take the plausible-starter pool by each ranking: top 24 QB, 36 RB, 48 WR, 18 TE.
- Form every pair of players within *k* ranks of each other.
- Hit rate is the share of decided pairs where the higher-ranked player scored more.
- All three rankings are scored on the same ECR-matched rows.

| Pairs within | Ranking | 2023 | 2024 | 2025 | 2023–25 (pairs) | 2026 wk 1–12 |
|---|---|---:|---:|---:|---:|---:|
| 3 ranks | ECR | 0.522 | 0.528 | 0.531 | 0.527 (15,864) | 0.523 |
| 3 ranks | Old prod+graph | 0.532 | 0.525 | 0.525 | 0.527 (15,869) | 0.528 |
| 3 ranks | New stack | 0.520 | 0.525 | 0.533 | 0.526 (15,856) | 0.527 |
| 10 ranks | ECR | 0.561 | 0.565 | 0.560 | 0.562 (46,608) | 0.565 |
| 10 ranks | Old prod+graph | 0.562 | 0.565 | 0.556 | 0.561 (46,587) | 0.559 |
| 10 ranks | New stack | 0.561 | 0.568 | 0.561 | 0.563 (46,607) | 0.569 |

Close start/sit calls (within 3 ranks) are close to coin flips for every source, at about 52–53%. Within 10 ranks, all three land at about 56%. The new stack's MAE gain does not translate into a measurable start/sit edge over ECR; differences of this size are within noise.

### Prediction intervals

**Method:**

- Each week, take the quantiles of the walk-forward training residuals by position and by projection tercile.
- Add them to the point projection.
- Report empirical coverage on the test rows.

| Season | 50% coverage | Mean 50% width | 80% coverage | Mean 80% width |
|---|---:|---:|---:|---:|
| 2023 | 0.501 | 5.3 | 0.806 | 11.2 |
| 2024 | 0.496 | 5.4 | 0.800 | 11.3 |
| 2025 | 0.497 | 5.5 | 0.798 | 11.3 |
| 2026 wk 1–12 | 0.504 | 5.5 | 0.792 | 11.3 |

pooled 2023-25 by pos: QB 0.475/0.767 (widths 9.3/18.4); RB 0.507/0.807 (widths 5.8/12.1); WR 0.495/0.804 (widths 5.4/11.4); TE 0.505/0.805 (widths 3.4/7.4); ALL 0.498/0.801 (widths 5.4/11.3)

Coverage is on target for RB/WR/TE. QB intervals are slightly too narrow in the holdouts (see the pooled QB line). Per-position rows are in `out/experiments_intervals.csv`. Production does not emit intervals yet.

### Production status

Promoted Dec 11 2026 (`ffgraph/stack.py`, called from `week.run`). `calib.apply` still produces the previous calibrated baseline (kept as `base_cal`); `stack.apply` then replaces `base` for QB/RB/WR/TE; the injury-graph multiplier is applied afterwards exactly as before.

- **ECR input:** the FantasyPros weekly position pages `week.run` already reads, using `rank_ave` (average expert rank), which is the same quantity as the archive's `ecr`. Players without a rank on the page fall back to the same model without ECR terms. If no pages are found, the whole run falls back to that no-ECR model and prints a warning.
- **Training window:** 2022 through the previous week (same as the experiments, so the measured numbers apply), refit on every run.
- **Kickers (K1)** keep `calib.apply_k` and are not touched by the stack. **QB new-starter seed (N1)** stays a QB feature (`x_seed`) in both train and apply; with N1 on, the stack's QB MAE is lower than with N1 off in every holdout (6.113 vs 6.157 pooled 2023–25).
- **Rollback:** set `FFGRAPH_STACK=0` (or `stack.STACK = False`) to restore the previous calibrated baseline.
- **Parity:** `stack.fit` / `stack.predict` reproduce the experiment harness predictions exactly (max difference 0.0 on 2025 wk 9, 2026 wk 7 and wk 12).
- **Side effect:** the model now embeds ECR, so “model vs ECR” disagreement flags (`rank_diff`) shrink by design. The graph-only move (`graph_rank_move`) is unchanged.

### Data gaps found

- **Routes run:** not available per player. nflverse participation (`pbp_participation`, 2022–2025 only, none for 2026) records the targeted receiver's route, not every route run. Route share was therefore not tested, and any participation-based feature could not be used in 2026 production.
- **Practice participation:** only the final report's practice status (Full / Limited / DNP) is available, one row per player-week. Day-by-day (Wed/Thu/Fri) history is not in the nflverse injuries file.
- **Depth charts:** formats differ by era. 2022–24 come from nflverse weekly charts. 2025–26 come from ESPN snapshots, using the latest snapshot before the week's first kickoff date. Both are mapped to a starter flag.
- **ECR archive:** no week 1 in 2023 or 2025, 2024 starts in week 4, and week 18 is missing. Friday scrapes mean Thursday and holiday games have no pre-kickoff ranks.
- **Starting QB:** the QB→RB edge (5) and the existing new-starter seed use the realized starting QB from play-by-play. In production that comes from the announced starter.
- **Vegas lines:** nflverse `spread_line` / `total_line` are closing lines. No open-to-close movement is available.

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
- In the production headline tables, the ECR-to-points conversion is fit in-sample on the test season, so that ECR MAE is a best-case reading of the ranks. The experiments section uses an out-of-sample map and blanks post-kickoff ranks.
- The DynastyProcess archive does not include every week (no 2025 week 1; 2024 starts in week 4). Week assignment uses that season’s first regular-season kickoff from the nflverse schedule.
- Kickers are only in the graph backtest; DST has no projection at all.
- Prediction intervals and a start/sit hit rate are measured for the stack (see the experiments section). Production does not emit intervals yet.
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

# Experiment plan on 2023-2025 holdouts + 2026 check (needs out/backtest_2022_v1_season_all_rows.csv, then
# backtest_resid 2023..2026 --from2022; writes out/experiments_*.csv and out/experiments_log.json)
python3 -c "from ffgraph import backtest; backtest.run(2022, range(5, 19), cfg=dict(same_season=True), tag='_v1_season_all')"
for y in 2023 2024 2025 2026; do python3 -m ffgraph.backtest_resid $y --from2022; done
python3 -m ffgraph.experiments
```

`backtest_prod` is the source of the headline tables. It will take a few minutes once processed nflverse tables are in `data/proc/`. Opponent-feature ablations (which terms were kept) can be re-run with `python3 -m ffgraph.backtest_oppd 2025 2024`.
