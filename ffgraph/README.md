# ffgraph: injury-impact dependency graph (v1 production + v2 trait model + calibrated baselines)

> **Note for forks:** this is the long-form method write-up from the original (half-PPR, 2-QB) league. Numbers and example players
> below are from that league and its 2022-2026 backtests. The code now reads scoring and league settings from `config.yaml`
> (see the top-level [README](../README.md)); the model column is still named `half` and holds your league's points.
> `/workspace/...` paths, weekly review files (`week*_review.md`) and saved FantasyPros pages mentioned below are the author's local
> working files and are not in this repo; the weekly pipeline now fetches what it needs at runtime and `run_weekly.sh` replaces the manual steps.


This model estimates how one player's absence (QB, RB, WR, TE, or a starting offensive lineman) changes his teammates' half-PPR output. It uses those estimates to adjust trailing-average weekly projections and then compares the adjusted ranks to FantasyPros ECR.

## Data (all public, cached in `data/raw/`)
- nflverse-data releases for 2023-2026: weekly player stats, snap counts, weekly rosters (including reserve status), injuries, depth charts, play-by-play, players, and schedules. Snap counts map pfr_id to gsis_id through `players.parquet`.
- The ESPN public injuries feed (`site.api.espn.com/.../nfl/injuries`), saved with a timestamp as `data/raw/espn_injuries_*.json`.
- FantasyPros archived weekly ECR from the DynastyProcess scrape (`db_fpecr.parquet`). It is scraped on Fridays, and the 2025 RB/WR/TE pages are **PPR** rather than half-PPR. The model uses it only for the 2025 backtest comparison.
- The current-week FantasyPros pages are saved at `/workspace/fp8_{qb,rb,wr,te,flex}.html` and `/workspace/k8.html`. The model parses `var ecrData` from them. The RB/WR/TE pages are HALF, and the QB/K pages are STD.

## Method
1. **Player-team-game table** (`ffgraph/data.py`): half-PPR = nflverse `fantasy_points` + 0.5 x receptions. Kickers use ESPN-standard scoring (FG 0-39 = 3, 40-49 = 4, 50+ = 5, PAT = 1, misses = -1). A player counts as "active" if he recorded any offensive snap or touch. For kickers, it is any kick or special-teams snap.
2. **Nodes and roles** (`model.assign_roles`): roles use only the previous 6 team games, so there is no leakage. They are QB1, RB1, RB2, WR1-3, TE1 and K1, ranked by usage. "OL" covers each of the top-5 linemen by trailing offensive snaps, so the line is modeled as five individual starter nodes, and multiple absences add up to a unit effect. A key player is *absent* when he is still on the club but logs 0 offensive snaps.
3. **Edges** (`model.fit_edges`): For each pair (A absent, B teammate), the model computes a with/without split of B's half-PPR within the same team-season (minimum 3 "with" games), expressed as a log ratio. These are shrunk with empirical Bayes: a DerSimonian-Laird random-effects prior per (A_role -> B_role) plus a per-pair posterior. Mechanism splits from play-by-play are attached to every edge in `graph_*_edges.csv`: target share, aDOT, EPA/target, rush EPA, goal-line carries, sack/QB-hit rate, and EPA/dropback.
4. **Production edge weights** (`ffgraph/resid.py`): The raw splits turned out to be confounded and over-adjusted in validation (see the backtest below). The weights actually used are therefore a ridge-shrunk regression (prior sd 0.10 on log scale). It is fit on walk-forward residuals, log((actual+2)/(baseline+2)) minus the drift of unaffected players at the same position, against features `A_role>B_role`, with each feature scaled by **f**: the weighted share of B's baseline games in which A actually played. A player who has been out for weeks is therefore already priced into B's baseline (f is about 0).
5. **Projection adjuster** (`model.adjust` + `resid.apply`): baseline = exponentially weighted (0.85/game) half-PPR average of the player's last 8 active games, with prior-season games down-weighted x0.6. The adjusted projection is baseline x exp(sum of beta x f) over the OUT key teammates, capped at x1.8 or /1.8.
   Since Nov 2026 the baseline under the adjustment is the **calibrated baseline** (`ffgraph/calib.py`, section below); the raw points baseline is kept as `base_raw`.
   For the weekly run, two extra steps apply. Neither is backtested.
   - **Return edges:** when a primary QB1/RB1/WR1/TE1 returns after missing part of B's baseline, the adjuster subtracts beta x (1-f).
   - **Backup QB to bench:** a backup QB who held the trailing QB1 role is set to 0 when the primary QB1 is active.
6. **Weekly OUT set:** ESPN status Out, IR, Doubtful, Suspension or PUP; nflverse report_status Out or Doubtful; and weekly roster status RES. Questionable players are assumed to play.

## Backtest (walk-forward, refit every week on prior data only)
Validation was on 2024 and the holdout was 2025. "Affected" = player-weeks where at least one key teammate was absent and the player had 3 or more baseline games.

| 2025 holdout | n | MAE baseline | MAE graph | improvement (95% bootstrap CI) | bias graph | Spearman pos-week, all players (base -> graph) |
|---|---|---|---|---|---|---|
| Raw EB with/without splits (v1) | 2926 | 5.103 | 5.078 | +0.026 (-0.018, +0.071) | -0.36 | (not recomputed) |
| **Residual-calibrated (production)** | 2926 | 5.103 | 5.058 | **+0.045 (+0.018, +0.072)** | +0.02 | 0.502 -> 0.498 |

- **Verdict:** the improvement is statistically detectable but practically tiny, about 0.05 pts/player-week (0.9% MAE), and rank correlation does not improve. RB and WR gain slightly; QB and TE get slightly worse.
- The only clearly real edges are RB1 out -> RB2 (+38%, beta 0.32, se 0.06), WR1 or WR2 out -> other WRs (+13-15%), and OL starter out -> RB1/WR/TE (-6 to -9%). QB1-out edges to teammates are **not distinguishable from zero** once the trailing baseline is used.
- **vs FantasyPros ECR (2025 weeks 2-17, 84% name match):** mean within-position-week Spearman was ECR 0.543, baseline 0.488, graph 0.484. ECR is much better than this trailing-average baseline. Adding the graph's point delta to ECR-implied points cut MAE on affected rows from 4.864 to 4.832, which is weak evidence of a little information ECR doesn't already price in. The ECR-to-points map is fit in-sample.
- Files: `out/backtest_2025_resid_metrics.json` (production), `out/variant_{2024,2025}_*.json` (variant sweep), `out/backtest_2025_v1_season_all_*.csv`.

## Weekly rerun
```
cd /workspace/ffgraph
# save the FantasyPros pages first as /workspace/fp<W>_{qb,rb,wr,te}.html and /workspace/k<W>.html
./run_weekly.sh 2026 9                          # live ESPN injuries; also runs a "Lamar OUT" example scenario
PYTHONPATH=. python3 -m ffgraph.week --week 9 --out 00-00XXXXX --tag _myscenario   # force any gsis_ids OUT
PYTHONPATH=. python3 -m ffgraph.report         # edit season/week defaults in report.make() for other weeks
PYTHONPATH=. python3 -m ffgraph.backtest_resid 2025   # rerun the holdout test (graph edges)
PYTHONPATH=. python3 -m ffgraph.backtest_calib 2025   # rerun the calibrated-baseline holdout + full-pipeline before/after
PYTHONPATH=. python3 -m ffgraph.backtest_oppd 2025 2024   # opponent-feature holdouts (then backtest_oppd.decide(), .pipeline(2025))
```
Outputs land in `out/`:
- `weekWW_SEASON_vs_ecr.csv`: ranks, diffs, flags (|diff| >= 6 inside the top-N: QB24, RB48, WR60, TE24, K24).
- `weekWW_SEASON_projections.csv`
- `weekWW_SEASON_edges_applied.csv` and `..._return_edges.csv`
- `weekWW_SEASON_key_outs.csv`
- `graph_SEASON_wWW_{nodes,edges}.csv`
- `edge_betas_SEASON_wWW.csv`
- `weekWW_SEASON_report.md`

`roster.json` lists the fantasy roster to check.

## Limitations
- The baseline is a trailing average calibrated with volume, (QB) the Vegas implied total, and (QB/RB only) a shrunk opponent DvP term; no role news. Most ECR disagreements still come from the baseline, not the graph.
- Absence in the backtest means 0 snaps, so it is known pre-game and excludes in-game injuries.
- Roles are usage ranks, not depth charts. Rookies or players with <3 games have noisy baselines.
- Questionable players are treated as active. ECR discounts them, which drives the largest "disagreements".
- Return edges and the backup-QB bench rule are untested.
- Week 8 2026: CAR@GB was played Thu 10/29, but nflverse stats are not yet posted, so those projections are moot.
- The 2025 archived ECR is PPR rather than half-PPR, so ranks are close but not identical.

## v2: trait profiles + trait-conditioned edges (Oct 30 2026)

**Data added:** 2022 season (pbp/stats/snaps/rosters/injuries), NGS weekly rushing/passing/receiving, FTN charting 2022-26
(`n_defense_box`, r=0.998 vs participation box), pbp participation 2022-25 (`time_to_throw`, `was_pressure`).
**Missing (not fabricated):** 2026 participation (nflverse 404 -> no 2026 time-to-throw/pressure), slot alignment,
true yards-before-contact (NGS expected-rush-yards/att used as blocking/YBC proxy, qualifiers only), per-lineman block grades
(OL is a snap-weighted absence edge only).

**Traits** (`ffgraph/traits.py`, trailing 17 games strictly before the week): QB designed-run / scramble / total rush rate,
EPA/dropback, aDOT, sack rate, pressure-to-sack, time-to-throw; RB rush share, box avg, 8+ box rate, YPC, rush EPA,
stuff rate; WR/TE target share, air-yard share, aDOT.

**Model** (`ffgraph/resid2.py`): log-residual of B = Σ_edges x·[ R(role pair) + Σ T(role>pos:trait)·z(A) + A(player A>pos) + P(A>B) ],
ridge priors tau R .10 / T .05 / A .07 / P .07 (partial pooling: league role prior -> trait slope -> player -> pair).
x = absent-now minus absent share of B's baseline, so both absences and *returns* (e.g. Lamar back) are modeled.
Traits z-scored vs ≤2024 league norms, clipped ±2.5.

Full-data coefficients (2023-26 wk7, per SD): QB1>RB1 base −0.10; QB rush-rate slope **+0.013 (SE ~.03, ≈0)**;
QB EPA/db slope **−0.058 (SE ~.03)**; RB1 rush share -> RB2 vacuum +0.13 (z 3.4); WR1 tgt share -> WR +0.075.
=> losing a *good* QB hurts the RB; losing a *mobile* QB does not hurt more.

**Case study** `python3 -m ffgraph.case` -> `out/case_henry_lamar_games.csv`, `out/case_league_qb_absence_rb.csv`,
`out/case_league_meta.json` (83 team-seasons; RB pts slope vs QB rush rate +0.036/SD SE .058; vs QB EPA −0.167/SD SE .051).

**Backtest** `python3 -m ffgraph.backtest_v2 2024|2025` (2024 trained on 2023; 2025 on 2023-24). MAE gain vs baseline, any-affected rows:

| | 2024 val (n 3664) | 2025 holdout (n 3684) | 2025 Spearman | ECR+delta MAE 2025 |
|---|---|---|---|---|
| v1 | +0.021 [.005,.038] | **+0.028 [.009,.047]** | 0.500 | **4.805** |
| v2_full | +0.026 [.004,.048] | +0.021 [−.002,.042] | 0.500 | 4.813 |
| v2_role_trait | +0.027 | +0.018 | 0.500 | 4.815 |

v2 is better on 2024 and worse on 2025; all differences are within noise. **The production projection stays v1** (`adj`);
v2 is written alongside as `adj_v2` / `v2_pos_rank` / `drivers_v2` in `week*_vs_ecr.csv`; v2 edges in
`week*_edges_applied.csv` (v1 edges: `*_edges_applied_v1.csv`), v2 betas in `edge_betas_v2_<S>_w<W>.csv`.
Return rows: baselines over-project returning-player teammates by ~0.8 pts in 2025; neither model fixes it.

## Calibrated baselines (Nov 1 2026, after the Week 8 Rodgers / Omar Cooper Jr. retro)

`ffgraph/calib.py` replaces the points-only baseline with a per-position OLS blend of trailing points and trailing
volume. The volume terms use the same weights as the points baseline: last 8 active games, 0.85 decay, prior season x0.6.
The blend is refit walk-forward each week on 2023..S-1 plus season S weeks < W. Missing features (e.g. no Vegas line yet) are filled with the training mean.

| pos | features kept | tested and rejected |
|---|---|---|
| WR, TE | points + targets + offensive snap share | - |
| RB | points + carries + targets | **snap share** (hurt weekly Spearman in both test years: 2025 -0.007, 2024 -0.011; no MAE gain on top of carries+targets) |
| QB | points + Vegas implied team total (total/2 +/- spread/2) | opponent pass-defense deviation, the favored-with-low-total script |

**Fallback roles** (`model.fallback_roles`, RB3/WR4/TE2 depth labels with their own ridge betas, so absence and return edges reach role-less players such as Cooper): this was tested and is **not kept** (`week.FALLBACK_ROLES = False`).
- On the 2025 holdout the 1,006 newly affected rows improved by only +0.014 MAE (CI -0.004, +0.032).
- All-player MAE went 3.870 -> 3.873 and Spearman 0.498 -> 0.498.
- Re-run with `backtest.run(..., cfg=dict(fallback_roles=True), tag="_v1_fb")`, then `python3 -m ffgraph.backtest_resid 2025 _v1_fb`.

**Holdout, baseline only** (`python3 -m ffgraph.backtest_calib 2025`): fit on 2023-24 plus 2025 weeks < w, test on 2025, players with 3+ games.
- "rel" = base >= 8. rho = mean weekly Spearman. Blend = 0.5 x ECR-implied points + 0.5 x model (archived FantasyPros ECR, in-sample ECR-to-points map).
- A static fit (2023-24 only) gives the same numbers to within 0.01.
- Every feature was re-checked on 2024 (fit 2023), and the same choices hold.

| pos | MAE raw -> cal | MAE rel raw -> cal | rho raw -> cal | rho blend raw -> cal (ECR alone) |
|---|---|---|---|---|
| QB | 6.67 -> 6.72 | 6.94 -> 6.80 | .423 -> .420 | .422 -> .428 (.456) |
| RB | 4.11 -> 4.05 | 6.14 -> 5.84 | .732 -> .741 | .746 -> .750 (.751) |
| WR | 3.80 -> 3.74 | 6.04 -> 5.70 | .607 -> .624 | .640 -> .648 (.655) |
| TE | 2.67 -> 2.59 | 5.23 -> 4.66 | .637 -> .659 | .680 -> .685 (.693) |

Most of the rel-MAE gain at every position comes from the OLS shrinkage of points itself. Gains from the volume terms alone, measured against an OLS on points only:
- WR targets: -0.069 MAE, +0.017 rho.
- TE targets: -0.076 MAE, +0.013 rho.
- TE snaps: -0.035 MAE, +0.010 rho.
- WR snaps: -0.013 MAE, rho about 0.
- RB carries+targets: -0.103 MAE, +0.009 rho.
- QB implied total: rel MAE -0.040 (CI excludes 0), all-QB MAE and rank about 0.

The QB block is a small, mostly calibration gain. It does not improve QB ranks.

**Full pipeline before -> after** (v1 graph adjustment on top, 2025 walk-forward, `out/backtest_2025_calib_pipeline.csv`):

| pos | n | MAE | MAE rel | rho | rho blend w/ ECR (ECR alone) |
|---|---|---|---|---|---|
| QB | 639 | 6.78 -> 6.78 | 7.09 -> 6.92 | .432 -> .430 | .430 -> .436 (.475) |
| RB | 1520 | 4.04 -> 4.01 | 5.96 -> 5.74 | .732 -> .742 | .748 -> .753 (.752) |
| WR | 2473 | 3.75 -> 3.71 | 5.96 -> 5.65 | .608 -> .628 | .643 -> .652 (.658) |
| TE | 1574 | 2.66 -> 2.59 | 5.13 -> 4.68 | .637 -> .658 | .681 -> .687 (.694) |
| all | 6206 | 3.85 -> 3.81 (CI of gain +0.011, +0.068) | 6.17 -> 5.90 | .602 -> .615 | .626 -> .632 (.645) |

The calibrated model still ranks worse than ECR on its own. The 50/50 blend matches ECR for RB and stays slightly below ECR elsewhere.

Week 8 2026 effect:
- Omar Cooper Jr.: 15.1 -> 9.8 (WR6 -> WR20; ECR WR25; he scored 0.0).
- Aaron Rodgers: 17.4 -> 16.4 (QB13 -> QB15; ECR QB18; he scored 4.9).
- Pre-change Week 8 outputs are saved in `out/pre_calib/`.

## Opponent features (Nov 1 2026): defense vs position + defensive injuries

Code: `ffgraph/oppd.py` (features), `ffgraph/backtest_oppd.py` (holdouts). Both tests use the production calibrated
baseline as "before" and add one term. Holdouts: fit 2023-24 -> test 2025, and fit 2022-23 -> test 2024 (walk-forward
in the test season, players with 3+ games). A term is kept for a position only if, on **both** holdouts, MAE drops
and weekly Spearman does not drop (or rho rises and MAE does not rise). Calib training rows now include 2022.

**No leakage / shrinkage.** Defense D at week w uses only D's games in weeks < w (weight 1) plus the prior season
(weight 0.5), as a deviation from the league mean over the same window, shrunk toward 0 with EB k = sigma^2/tau^2
(method of moments on 2022-23 team-season means; k is about 17-38 games, i.e. heavy early-season shrinkage).
Regression term = raw base x DvP.
- `dvp_oe`: log(points allowed to the position / those players' own pre-game baselines) (schedule-adjusted).
- `dvp_pts`: half-PPR points allowed to the position vs league.
- `dvp_epa`: EPA/dropback allowed (QB/WR/TE) or EPA/designed run allowed (RB).

**Defensive injuries.** Key defenders = >= 60% defensive snap share over the team's last 6 current-season games, in
CB / S / LB / DL (incl. EDGE). Absent = 0 defensive snaps (inactive). out_g = sum of share x (share of last 4
games he played). Terms: league effect base x out_g (all groups or per group), plus a team-specific with/without
deviation shrunk with k = 38 (between-team variance was negative in 5 of the 16 group x position cells on
2022-23 and small next to the sampling variance in most others; `out/oppd_inj_tau.csv`).

Result per position (walk-forward; MAE and weekly rho, prod -> with term; full table `out/oppd_decision.csv`,
metrics `out/backtest_{2024,2025}_oppd_metrics.json`):

| pos | term | 2025 MAE | 2025 rho | 2024 MAE | 2024 rho | kept |
|---|---|---|---|---|---|---|
| QB | dvp_epa | 6.720 -> 6.697 | .420 -> .422 | 6.390 -> 6.371 | .493 -> .499 | **yes** |
| QB | dvp_pts | 6.720 -> 6.683 | .420 -> .428 | 6.390 -> 6.379 | .493 -> .495 | passes, not used (model-only rho on the ECR set fell in 2024, .401 -> .389) |
| QB | dvp_oe | 6.720 -> 6.690 | .420 -> .427 | 6.390 -> 6.399 | .493 -> .493 | no |
| QB | inj (all) | 6.720 -> 6.731 | .420 -> .421 | 6.390 -> 6.378 | .493 -> .493 | no |
| RB | dvp_pts | 4.046 -> 4.036 | .741 -> .741 | 4.072 -> 4.056 | .707 -> .710 | **yes** |
| RB | dvp_oe | 4.046 -> 4.038 | .741 -> .740 | 4.072 -> 4.062 | .707 -> .709 | no |
| RB | inj (all) | 4.046 -> 4.042 | .741 -> .742 | 4.072 -> 4.071 | .707 -> .707 | no |
| WR | dvp_epa (best) | 3.735 -> 3.731 | .624 -> .624 | 3.836 -> 3.838 | .661 -> .661 | no (oe/pts worse in 2024, CI excludes 0) |
| WR | inj (all) | 3.735 -> 3.736 | .624 -> .624 | 3.836 -> 3.835 | .661 -> .661 | no |
| TE | dvp_epa (best) | 2.591 -> 2.589 | .659 -> .660 | 2.513 -> 2.514 | .650 -> .650 | no |
| TE | inj (all) | 2.591 -> 2.583 | .659 -> .657 | 2.513 -> 2.510 | .650 -> .650 | no |

The per-group and team-specific injury variants were no better: none of them passes at any position.
**Defensive injuries are rejected at every position.** The data are too thin for team-specific effects, and the
league effect is not consistently useful. All kept gains are small, and their bootstrap CIs include 0 except QB 2025.
Three DvP metrics were tried, which is mild multiple testing. The two-holdout rule is the guard against it.

vs FantasyPros ECR (archived; in-sample ECR-to-points map), rho on the ECR-matched set:
- QB model-only: 2025 .360 -> .365, 2024 .401 -> .404 (ECR .456 / .427). QB 50/50 blend: 2025 .428 -> .433, 2024 .435 -> .432.
- RB model-only: 2025 .724 -> .724, 2024 .699 -> .702 (ECR .751 / .718). RB 50/50 blend: 2025 .750 -> .750, 2024 .721 -> .722.

The model still ranks below ECR on its own.

Full pipeline (v1 graph adjustment on top, 2025, `out/backtest_2025_oppd_pipeline.csv`):
- QB: MAE 6.777 -> 6.763, rho .414 -> .415, blend .420 -> .424.
- RB: MAE 4.000 -> 3.982, rho .743 -> .744, blend .752 -> .752.
- All positions: MAE 3.810 -> 3.805 (CI of the gain -0.000, +0.012).

**Production:** `calib.FEATS` now adds `x_dvp_epa` (QB) and `x_dvp_pts` (RB); WR/TE are unchanged. The fitted
coefficients for 2026 week 8 are QB 1.27 x base x dvp_epa and RB 0.77 x base x dvp_pts. One SD of either is
roughly +/-0.5 pt for a typical starter. The pre-change weekly outputs and code are saved in `out/pre_oppd/`.
`run_weekly.sh` rebuilds `data/proc/oppd.parquet` each week.

Week 8 2026 changes (same saved ESPN injury file as before):
- Burrow: 21.3 -> 22.2 (QB2 -> QB1, vs TEN).
- Rodgers: 16.4 -> 15.7 (QB15, vs CLE).
- Nix: 14.3 -> 14.1 (QB19, at KC).
- Henry: 14.4 -> 15.3 (RB12 -> RB6, vs BUF; ECR RB5).
- Warren: 14.8 -> 14.4 (RB8 -> RB11, vs CLE).
- Hubbard: 12.9 -> 13.3 (RB14).
- WR/TE are unchanged.
- The biggest QB moves elsewhere: Goff QB6 -> QB13 (vs MIN) and Cousins QB13 -> QB6 (vs NYJ).

## Week 10 review (Nov 17 2026): changes kept and rejected

Full write-up: `/workspace/accuracy/week10_review.md`. Code and outputs from before the change are in `out/pre_wk10_review/`.
The test rule is walk-forward. Holdout A fits on 2023-24 plus 2025 weeks < w and tests on 2025. Holdout B fits on 2023-25 plus 2026 weeks < w and tests on 2026 weeks 1-10. Both use players with 3+ baseline games.
A change is kept for a position only if it passes all three checks:
- MAE drops on both holdouts.
- Weekly Spearman does not fall by more than .002 on either holdout.
- The pooled bootstrap CI of the per-row MAE gain excludes 0.

Harness: `/workspace/accuracy/exp.py`. Production-code re-check: `/workspace/accuracy/verify_prod.py`.

**Kept**
- `calib.FEATS` RB and TE add `x_imp`, which is the raw base x (Vegas implied team total - 22.5)/22.5.
  - RB MAE: 2025 4.048 -> 4.009, 2026 4.215 -> 4.174. Pooled gain +0.040 [0.011, 0.068].
  - TE MAE: 2025 2.593 -> 2.576, 2026 2.788 -> 2.772. Pooled gain +0.017 [0.004, 0.029]. Spearman is flat or up in both.
- `calib.FEATS` QB adds `x_q`, which is the raw base x a Questionable flag. The flag comes from nflverse final-report `report_status`, plus the ESPN feed's "Questionable" at run time.
  - QB training rows also include Questionable QBs who ended up inactive (half = 0, `calib.build_q_rows`, cache `calib_qrows.parquet`). These rows are kept out of the oppd DvP inputs.
  - QB MAE: 2025 6.826 -> 6.697, 2026 6.413 -> 6.354. Spearman: .416 -> .448 and .512 -> .517. Pooled gain +0.107 [0.016, 0.197].
- `resid.NO_GRAPH_POS = {"QB"}`: graph edges are no longer applied to QB targets. On affected QB rows the v1 adjustment was worse than no adjustment in both years:
  - MAE +0.151 [0.05, 0.26] in 2025 and +0.171 [0.01, 0.34] in 2026.
  - All-QB weekly Spearman: .447 (base) vs .441 (v1) in 2025, and .461 vs .452 in 2026.
  - The backup-QB bench rule is unchanged.

**Rejected** (dMAE on 2025 / 2026; + means worse)
- RB snap share (`snap_b`): +0.008 / +0.013. Spearman -0.001 / -0.003. Rejected again.
- Snap-share trend, base x (last-3 snap share - trailing): RB 0.000 / -0.001, WR 0.000 / +0.001, TE -0.012 / +0.003.
- RB opportunity trend, (carries+targets last 3) - trailing: +0.003 / +0.003.
- Baseline that drops injury-shortened games (snap share below half the player's median): worse at every position. Examples: QB +0.09 / +0.25, WR +0.03 / +0.04, RB +0.01 / +0.06.
- Questionable discount for RB (+0.018 / -0.052) and WR (-0.012 / +0.014): failed one holdout each. A practice-status split (DNP / Limited / Full) did no better than the simple flag.
- Implied total for WR: 0.000 / -0.007 (the 2025 holdout did not improve).
- Team-change flag (player's last-3 team differs from his current team): RB -0.003 / -0.007, WR -0.005 / -0.010. These pass the two-holdout MAE rule, but the pooled CIs include 0 (RB [-0.004, 0.012], WR [-0.007, 0.020]), so they were not kept.
- Team- and pair-specific dependency edges (v2_full: player A and pair P terms) vs v1, affected rows:
  - WR is worse in both years (4.786 -> 4.804, 4.963 -> 4.988).
  - RB is mixed (2025 5.390 -> 5.407, 2026 5.539 -> 5.494).
  - Production stays v1. The v2 betas are still reported as `adj_v2`.

**Week 10 2026 effect (informational; Week 10 was part of holdout B, so it is not an independent test):**
- QB/RB/TE/WR MAE on the FantasyPros-matched set went 5.73/3.98/2.17/3.62 -> 5.77/3.91/2.15/3.62.
- Kittle 10.0 -> 11.6, Black 6.2 -> 7.0, Warren 15.9 -> 15.1, Rodgers 14.9 -> 14.1 (QB graph edge removed).

## Week 11 review (Nov 24 2026): changes kept and rejected

Full write-up: `/workspace/accuracy/week11_review.md`. Backups from before the review: `out/pre_wk11_review/` (code + the Nov 20 week-11 outputs) and `/workspace/accuracy/backup_pre_wk11/` (code, pre-refresh 2026 raw files, proc caches, 11/17 ECR archive).
Same walk-forward rule as Week 10, with holdout B extended to 2026 Weeks 1-11. Harness: `/workspace/accuracy/exp_wk11.py`, `exp_wk11_team.py` (rows: `build_exp_rows_wk11.py`; team context: `team_feats_wk11.py`).

**Kept:** nothing, so production code is unchanged.

**Rejected** (dMAE on 2025 / 2026; + means worse):
- RB raw snap count: trailing +0.004 / +0.006; last-3 +0.010 / +0.015; count trend -0.001 / +0.001.
- Mobile-QB team effects on RBs: base x team QB rush share +0.002 / +0.002; on targets +0.004 / +0.006; mobile-QB flag (QB rush share >= .22) -0.002 / -0.001, but the CI [-0.001, 0.004] includes 0.
- Team-specific RB random effect (shrunk team residual): +0.034 / +0.019. Mobile-QB teams only: +0.007 / +0.001.
- OL sack rate allowed x base for QB/WR/TE, and opponent defensive sack rate x base: mixed signs, all |d| < 0.01.
- Team non-QB rush success x base (RB): -0.001 / 0.000.
- Target share: WR -0.002 / -0.008, but the CI [-0.006, 0.014] includes 0. Re-test next week. TE/RB flat.
- RB carry share: +0.003 / -0.003.

**Process note:** the QB `x_q` term was fit on final-report Questionable tags but gets applied to whatever ESPN status exists at run time. Tuesday snapshots therefore over-cut QBs who are Q early in the week (Week 11: Geno Smith and Mayfield were projected about 4.4 and scored about 19). Re-run after Friday's report before QB calls.

New scorer for frozen snapshots: `/workspace/accuracy/eval_snapshot.py <W>`. It fills actuals from `data/proc/ptg.parquet` and uses ESPN `espn_proj_wk<W>.csv`.
Week 12 frozen projections: `/workspace/accuracy/snapshots/week12_projections.csv` (read-only).

## Week 12 review (Dec 1 2026): changes kept and rejected

Full write-up: `/workspace/accuracy/week12_review.md`. Backup from before the change: `/workspace/ffgraph_backup_wk12_20261201/` (code, proc, out, 2026 raw, ECR archive).
Same walk-forward rule (A: fit 2023-24 -> test 2025; B: fit 2023-25 -> test 2026 Weeks 1-12; MAE down on both, Spearman drop no more than .002, pooled CI excludes 0).

**Kept:** QB `x_seed` (calib.FEATS QB).
- `x_seed` = new_starter x (seed - base). A new starter is this week's starting QB who did not start either of his team's last 2 games.
  - Past games: starter = the first-dropback passer in pbp.
  - Target week: the depth-chart QB1, or QB2 if QB1 is Out/Doubtful/IR on ESPN. `data/raw/qb_starters_<season>_w<WW>.json` overrides.
- seed = mean half-PPR over his prior starts since 2022, shrunk with k=3 toward 14.0.
- QB MAE: 2025 6.697 -> 6.615 (prod re-check 6.601); 2026 6.329 -> 6.118 (prod 6.110); CI [0.063, 0.203]. Spearman is up in both. Still passes with Week 12 excluded.
- The old feature set is kept as `calib.PRE_WK12_FEATS`.

**Rejected** (dMAE on 2025 / 2026):
- RB snap count +0.004 / +0.004.
- Mobile-QB rush share x base (RB) +0.002 / +0.002.
- Mobile-QB flag -0.002 / -0.001 (CI includes 0).
- New PFR OL yards-before-contact x base (RB) +0.002 / +0.004; x carries +0.001 / +0.001; YBC + mobile QB +0.003 / +0.006.
- Own sack rate (QB/WR/TE): mixed, about 0.
- WR target share -0.002 / -0.010, but CI [-0.004, 0.015] includes 0 (2nd week).

**Ops:** nflverse Week 13 weekly rosters weren't published on Tue Dec 1, so the Week 12 roster was carried forward into `roster_weekly_2026.parquet` (CUT/RET/TRD/EXE dropped) for the Week 13 freeze. The next `data.download()` replaces it.
Week 13 frozen projections: `/workspace/accuracy/snapshots/week13_projections.csv` (read-only). Burrow is Questionable on Tuesday, so `x_q` makes his number provisional.

## Production stack (Dec 11 2026)

`ffgraph/stack.py` replaces the QB/RB/WR/TE calibrated baseline in `week.run` with the stack validated in [`ACCURACY.md`](../ACCURACY.md) (experiments 1a + 4): a per-position OLS on the `calib.FEATS` features, role-change terms (last-2-game snap/target/carry trend vs baseline, last-3 points vs baseline, team change) and log(ECR) from the saved FantasyPros weekly pages. Players without a published rank use the same model without ECR terms. The injury-graph multiplier is applied afterwards, as before; kickers keep the Week-13 K1 shrinkage and QB keeps the N1 new-starter seed. `FFGRAPH_STACK=0` restores the previous baseline. The previous calibrated value stays in the `base_cal` column of `out/week<NN>_<season>_projections.csv`, the ECR used in `ecr`.
