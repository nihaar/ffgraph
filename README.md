# ffgraph

Fantasy football projection model for **Sample Team** (ESPN league, half-PPR, 2QB).

It builds an injury-impact **dependency graph** from nflverse play-by-play and snap data, adjusts a trailing (then calibrated) baseline when key teammates are out or returning, optionally blends with **FantasyPros ECR**, and scores those projections in weekly accuracy reviews against actual half-PPR and ESPN pre-game numbers.

The long-form method, backtests, and week-by-week feature decisions live in [`ffgraph/README.md`](ffgraph/README.md).

## Layout

```
ffgraph/                 Model package and weekly runner
  ffgraph/               Python package (data, graph, calib, week, backtests, …)
  run_weekly.sh          End-to-end weekly pipeline
  roster.json            Sample Team roster used in reports
  news_projections/      Snapshot / injury-diff helpers
  data/                  Created at runtime (raw nflverse + processed parquet); gitignored
  out/                   Weekly projection and report outputs; gitignored
accuracy/                Eval scripts and week reviews (Weeks 10–12, plus week13_review/)
```

This checkout is source and review notes only. The live working trees on the box (`/workspace/ffgraph`, `/workspace/accuracy`) also hold nflverse dumps, HTML scrapes, JSON snapshots, and frozen projection CSVs, which are not in git.

Many accuracy scripts still hard-code `/workspace/ffgraph` and `/workspace/accuracy`. To run them from this repo, either keep that layout or point the paths at this checkout.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`curl` is required for `ffgraph.data.download()` (nflverse releases and the DynastyProcess ECR archive).

## Weekly pipeline

From `ffgraph/`:

```bash
# Save current-week FantasyPros pages first:
#   /workspace/fp<WEEK>_{qb,rb,wr,te}.html and /workspace/k<WEEK>.html
./run_weekly.sh 2026 13
```

`run_weekly.sh` refreshes nflverse data, rebuilds processed tables, then runs:

```bash
export PYTHONPATH=.
python3 -m ffgraph.week --season 2026 --week 13
python3 -m ffgraph.report
```

Useful flags for `ffgraph.week`: `--espn path/to/espn_injuries.json` (otherwise it fetches the live ESPN injuries feed), `--out <gsis_id>…` to force players out, `--tag _myscenario`. Outputs land in `ffgraph/out/`.

Holdout / backtest entry points (also from `ffgraph/` with `PYTHONPATH=.`):

```bash
python3 -m ffgraph.backtest_resid 2025
python3 -m ffgraph.backtest_calib 2025
python3 -m ffgraph.backtest_oppd 2025 2024
```

## Scoring a frozen week (`eval_snapshot.py`)

After the week is in the books, score a pre-game snapshot against actuals, Friday FantasyPros ECR, and ESPN projections:

```bash
cd accuracy
python3 eval_snapshot.py 12
```

It reads `accuracy/snapshots/week12_projections.csv`, actuals from `ffgraph/data/proc/ptg.parquet`, saved FP pages, and `espn_proj_wk12.csv`, then writes `week12_accuracy_by_pos.csv` (and a raw eval-rows CSV). Those input snapshots and scrapes are not checked in; they live on the box next to the live trees.

Weekly accuracy write-ups are in `accuracy/week10_review.md`, `week11_review.md`, `week12_review.md`, and `accuracy/week13_review/`.
