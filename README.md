# ffgraph

**Injury-impact fantasy football projections you can run on your own team.**

ffgraph builds a *dependency graph* of NFL teammates from [nflverse](https://github.com/nflverse/nflverse-data)
play-by-play, snap-count and roster data. When a key player (QB, RB, WR, TE or a starting lineman) is out or
returning, the graph estimates how much of that production flows to each teammate (QB out -> WR target share
down; WR1 out -> WR2 and the slot guy up; RB1 out -> backfield mate carries up) and adjusts a calibrated
trailing-average baseline accordingly. It then lines the result up against **FantasyPros expert consensus rank
(ECR)** so you can see where the model and the experts disagree, and why.

- Scoring is configurable (PPR / half / standard plus per-stat overrides such as 6-point passing TDs or TE premium).
- Edge weights are fit walk-forward and every feature has to survive holdout backtests on 2022-2025 before it is kept
  (the write-up is in [`ffgraph/README.md`](ffgraph/README.md)). Current baseline accuracy (MAE, RMSE, rank correlation vs a trailing average and vs FantasyPros) is in [`ACCURACY.md`](ACCURACY.md).
- Your roster comes from Sleeper (public API), ESPN (private leagues via your own cookies) or a hand-written JSON file.
- Everything runs locally. No accounts, no hosted service, no data leaves your machine except the public fetches
  listed under [Data sources](#data-sources-and-terms).

> Not affiliated with nflverse, FantasyPros, ESPN, Sleeper or Yahoo. Projections are a decision aid, not advice.

## Quickstart

Requires Python 3.11+, `curl`, and about 1 GB of disk for the nflverse downloads.

```bash
git clone https://github.com/nihaar/ffgraph.git && cd ffgraph
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp config.example.yaml config.yaml          # edit: platform, league_id, team_id, season, scoring, slots
cp ffgraph/roster.example.json ffgraph/roster.json   # only for platform: manual (see below)

cd ffgraph
./run_weekly.sh 2026 13                     # season, NFL week
python3 -m ffgraph.lineup --week 13         # best lineup from your roster
```

The first run downloads nflverse data and builds three walk-forward backtests that train the edge weights, so expect
roughly 10-15 minutes; later runs take a couple of minutes. Outputs land in `ffgraph/out/` (gitignored):

| file | what it is |
|---|---|
| `week13_2026_projections.csv` | one row per modelled player: baseline, graph-adjusted points, injury status, `drivers` |
| `week13_2026_vs_ecr.csv` | the same joined to FantasyPros ECR (rank, rank difference, how far the graph moved him) |
| `week13_2026_key_outs.csv` | the key players treated as out and why |
| `week13_2026_edges_applied.csv` | every teammate edge that fired (who is out -> who benefits, by how much) |
| `week13_2026_report.md` | readable summary: biggest disagreements with ECR, biggest graph moves, your roster |

After one `run_weekly.sh` has downloaded the data you can re-run just the model (e.g. after the Friday injury report) with
`cd ffgraph && PYTHONPATH=. python3 -m ffgraph.week --season 2026 --week 13`.
Add `--no-ecr` to skip FantasyPros, `--espn saved_injuries.json` to use a saved ESPN injury feed instead of the live one,
and `--out <gsis_id> ...` to force players out for a what-if scenario (`--tag` names the output files).

## Configure your league

Copy `config.example.yaml` to `config.yaml` (gitignored; override the path with `FFGRAPH_CONFIG`).

```yaml
league:
  platform: manual        # manual | sleeper | espn
  league_id: ""
  team_id: ""
  season: 2026
  name: "Sample Team"
scoring:
  preset: half            # ppr | half | standard
  overrides: {}           # e.g. {pass_td: 6, te_reception_bonus: 0.5}
slots: {QB: 1, RB: 2, WR: 2, TE: 1, FLEX: 1, K: 1, DST: 1, BENCH: 6}
roster_path: ffgraph/roster.json
```
The full annotated template is [`config.example.yaml`](config.example.yaml) (identical to `examples/sample_config.yaml`).
Sleeper example: `platform: sleeper`, `league_id: "289646328504385536"`, `team_id: "<your username>"`.
Superflex / 2-QB: `slots: {QB: 2, ...}`. PPR with 6-pt pass TDs: `scoring: {preset: ppr, overrides: {pass_td: 6}}`.

Key points:

- `scoring.preset` sets points per reception; `overrides` replaces nflverse's per-stat defaults
  (`pass_yd`, `pass_td`, `pass_int`, `rush_yd`, `rush_td`, `rec_yd`, `rec_td`, `fumble_lost`, `reception`, `te_reception_bonus`).
  The internal column is still called `half` for historical reasons; it holds *your* league's points. Changing scoring
  automatically resets cached tables and backtests on the next run.
- `slots` drives `python -m ffgraph.lineup`. `FLEX` = RB/WR/TE, `SUPERFLEX` = QB/RB/WR/TE, `RB_WR`, `WR_TE`.
  2-QB league: `QB: 2`.
- `keepers` and `faab` are stored for tools built on top; the projection model doesn't use them yet.

### Platforms

| `league.platform` | what you provide | status |
|---|---|---|
| `manual` | hand-edit `ffgraph/roster.json` | works |
| `sleeper` | `league_id` (number in the league URL) and `team_id` (your username, user_id or roster_id). No auth. | works (run live against a public league) |
| `espn` | `league_id` (`leagueId=` in the URL), `team_id` (`teamId=`), and for private leagues the env vars `ESPN_S2` and `ESPN_SWID` | implemented, unit-tested on a fixture; not yet run against a live league by the author |
| `yahoo` | - | TODO (OAuth). Implement `LeagueAdapter` in `ffgraph/leagues/yahoo.py`; PRs welcome. Use `manual` meanwhile |

Pull your roster into `ffgraph/roster.json` with `python3 -m ffgraph.leagues`.

**ESPN cookies.** Log in at fantasy.espn.com, open your browser's DevTools -> Application (Chrome) / Storage (Firefox)
-> Cookies -> `https://fantasy.espn.com`, and copy the values of `espn_s2` and `SWID` (keep the braces). Put them in
environment variables, e.g. copy `.env.example` to `.env` and `set -a; source .env; set +a`. They behave like a password:
never commit them or paste them in issues. `.env` is gitignored.

### Roster input

`ffgraph/roster.json` is a list of `[name, NFL team, position]` (nflverse team abbreviations, `LA` for the Rams):

```json
{"team": "Sample Team",
 "players": [["Dak Prescott","DAL","QB"], ["Jahmyr Gibbs","DET","RB"], ["James Cook","BUF","RB"],
             ["Bijan Robinson","ATL","RB"], ["CeeDee Lamb","DAL","WR"], ["Ja'Marr Chase","CIN","WR"],
             ["Amon-Ra St. Brown","DET","WR"], ["Tee Higgins","CIN","WR"], ["Trey McBride","ARI","TE"],
             ["George Kittle","SF","TE"], ["Ka'imi Fairbairn","HOU","K"]]}
```
Full file: [`examples/sample_roster.json`](examples/sample_roster.json). For Sleeper/ESPN, `python3 -m ffgraph.leagues` writes this file for you.

## Example run

Everything below is **real output** from a fresh clone of this branch (no local files), using the example config
(half-PPR, 1 QB, 2 RB, 2 WR, 1 TE, 1 FLEX, 1 K) and the example roster above, run on **Fri Dec 4, 2026, ~3:26 PM PT** for
NFL **week 13**. The injury report is whatever ESPN served at that moment, so your numbers will differ.

```bash
cp config.example.yaml config.yaml
cp ffgraph/roster.example.json ffgraph/roster.json
cd ffgraph
./run_weekly.sh 2026 13          # 11 min 20 s on the first run, including all downloads and backtests
python3 -m ffgraph.lineup --week 13
```

### 1. Weekly projections for the roster (`out/week13_2026_vs_ecr.csv`, roster rows)

`expert_rank_pos` is FantasyPros ECR rank within position, `model_rank_pos` is the graph-adjusted rank,
`baseline_pts` is the calibrated trailing baseline, `model_proj_pts` is after the injury graph, `injury_adj_pts` is the difference,
and `reason` lists the teammates whose absence (or a teammate returning to the lineup, `-back`) moved this player and by how much (e.g. `Deebo Samuel Sr.(WR2) -5%`
means the WR2 being out lowers this player's projection by 5%). Excerpt, [full CSV](examples/sample_output.csv):

| player | pos | team | expert_rank_pos | model_rank_pos | baseline_pts | model_proj_pts | injury_adj_pts | inj_status | reason |
|---|---|---|---|---|---|---|---|---|---|
| Dak Prescott | QB | DAL | 8 | 1 | 20.93 | 20.93 | 0.0 | Active |  |
| James Cook III | RB | BUF | 5 | 3 | 18.38 | 18.48 | 0.1 | Active | DJ Moore(WR1-back) +1% |
| CeeDee Lamb | WR | DAL | 4 | 1 | 15.73 | 15.33 | -0.4 | Active | Jake Ferguson(TE1-back) -3% |
| Tee Higgins | WR | CIN | 62 | 10 | 12.05 | 12.05 | 0.0 | Questionable |  |
| Trey McBride | TE | ARI | 1 | 1 | 10.39 | 10.45 | 0.06 | Active | Kendrick Bourne(WR2) -3%; Michael Wilson(WR1) +3% |
| George Kittle | TE | SF | 2 | 2 | 10.83 | 9.61 | -1.23 |  | Deebo Samuel Sr.(WR2) -5%; Colton McKivitz(OL) -5%; Mike Evans(WR1-back) -2% |

Tee Higgins' large rank gap (ECR 62 vs model 10) coincides with a Questionable tag: the model assumes Questionable
players play (it zeroes only Out/Doubtful/IR), while the expert board is likely pricing in availability risk.

### 2. Injury impact: who benefits when teammates are out (Jacksonville, same run)

ESPN had three JAX skill starters ruled Out (RB1 Bhayshul Tuten, WR1 Parker Washington, TE1 Brenton Strange), plus OL Walker Little and another lineman on reserve.
The graph moves their teammates' projections ([full CSV](examples/sample_injury_impact_JAX.csv)):

| player | pos | role | baseline_pts | model_proj_pts | injury_adj_pts | reason |
|---|---|---|---|---|---|---|
| Chris Rodriguez Jr. | RB | RB2 | 6.32 | 7.81 | 1.49 | Walker Little(OL) -3%; Bhayshul Tuten(RB1) +29% |
| Josh Cameron | WR | WR3 | 5.45 | 6.42 | 0.98 | Walker Little(OL) -9%; Parker Washington(WR1) +16%; Anton Harrison(OL) -1%; Brenton Strange(TE1) +10%; Bhayshul Tuten(RB1) +2% |
| Jakobi Meyers | WR | WR2 | 8.48 | 9.43 | 0.95 | Walker Little(OL) -6%; Parker Washington(WR1) +13%; Brenton Strange(TE1) +4%; Bhayshul Tuten(RB1) +2% |

`out/week13_2026_key_outs.csv` lists every player the run treated as out (60 league-wide that Friday), and
`out/week13_2026_edges_applied.csv` has the underlying edge for each row above (who is out -> who benefits, log multiplier, weight).

### 3. Start/sit (`python3 -m ffgraph.lineup --week 13`)

Fills your `slots` greedily from this week's projections, Out players projected at zero. The `why` column is the same injury
reason as above. [Saved output](examples/sample_lineup.txt):

```
Sample Team - week 13 lineup (half scoring)

slot      player                pos team   base  proj  status       why
QB        Dak Prescott          QB  DAL    20.9  20.9  Active       
RB        Jahmyr Gibbs          RB  DET    27.8  27.8  Active       
RB        James Cook            RB  BUF    18.4  18.5  Active       DJ Moore(WR1-back) +1%
WR        CeeDee Lamb           WR  DAL    15.7  15.3  Active       Jake Ferguson(TE1-back) -3%
WR        Ja'Marr Chase         WR  CIN    13.0  13.0  Active       
TE        Trey McBride          TE  ARI    10.4  10.5  Active       Kendrick Bourne(WR2) -3%; Michael Wilson(WR1) +3%
K         Ka'imi Fairbairn      K   HOU    12.3  12.2  Active       
FLEX      Bijan Robinson        RB  ATL    16.2  16.6  Active       Brian Robinson(RB2) +2%

bench / out:
  Amon-Ra St. Brown     WR  DET    12.6  12.6  
  Tee Higgins           WR  CIN    12.1  12.1  
  George Kittle         TE  SF     10.8   9.6
```

Note how Kittle (SF) is projected 1.2 points below his baseline because Deebo Samuel is Out and a starting lineman is down.

The same run also writes `out/week13_2026_report.md` (biggest disagreements with ECR, biggest graph moves, your roster).

## Data sources and terms

Nothing third-party is stored in this repository; it is all fetched when you run the code, for your own personal use.

| source | used for | how | notes |
|---|---|---|---|
| [nflverse-data](https://github.com/nflverse/nflverse-data) | stats, snaps, rosters, injuries, depth charts, play-by-play, schedules/Vegas lines | `curl` from GitHub releases into `ffgraph/data/raw/` | open data, see nflverse's licenses |
| ESPN public injury feed (`site.api.espn.com`) | current injury designations | one request per run | unofficial endpoint, may change |
| FantasyPros ECR pages | expert consensus ranks for the current week | 5 page requests per run into `ffgraph/data/raw/fp/` | personal, non-commercial use; follow [their terms](https://www.fantasypros.com/about/terms-of-service/); don't redistribute. If unreachable or not showing your week, the run continues with model-only output |
| DynastyProcess `db_fpecr` archive | historical ECR for backtest comparisons only | `curl` once | [dynastyprocess/data](https://github.com/dynastyprocess/data) |
| Sleeper API | your roster (optional) | public, no auth | rate limit: stay well under 1000 calls/min |
| ESPN fantasy API | your roster (optional) | your own cookies | see above |

Optional expert sources used by the original author (Establish the Run, Yahoo, The Athletic) are not wired into this repo.

## What is not in git

`config.yaml`, `.env`, `ffgraph/roster.json`, everything in `ffgraph/data/` and `ffgraph/out/`, saved FantasyPros
pages, and the author's weekly review notes and snapshot CSVs. They are gitignored so that your local copies stay
local. Do not `git add -f` them.

## Backtesting

Current production accuracy, how it is measured, and the exact commands to reproduce it: [`ACCURACY.md`](ACCURACY.md). Its experiments section covers the walk-forward experiment log (`python3 -m ffgraph.experiments`, 2023–2025 holdouts): ECR blend, Vegas/injury/depth-chart, usage-first, role-change and team-edge candidates, plus start/sit hit rate and interval coverage.

Holdout entry points (from `ffgraph/` with `PYTHONPATH=.`):

```bash
python3 -m ffgraph.backtest_resid 2025       # edge-weight residual model, holdout 2025
python3 -m ffgraph.backtest_calib 2025       # calibrated-baseline blocks
python3 -m ffgraph.backtest_oppd 2025 2024   # opponent features, both holdouts
```

The method, the feature tests that were kept and the ones that were rejected, are in [`ffgraph/README.md`](ffgraph/README.md).
The scripts in `accuracy/` score a frozen week against actuals and ECR; they are research scripts that still hard-code the
author's `/workspace/...` paths (TODO: parametrize), so treat them as examples.

## Layout

```
ACCURACY.md              current baseline accuracy and how it is measured
config.example.yaml      league config template (copy to config.yaml)
.env.example             ESPN cookie variable names (copy to .env)
examples/                sample config, roster and real output from a run
ffgraph/
  run_weekly.sh          end-to-end weekly pipeline
  roster.example.json    sample roster (copy to roster.json for platform: manual)
  ffgraph/               package: data, graph, model, calib, oppd, week, report, lineup, fetch, config, leagues/
  news_projections/      small helper scripts (with/without splits, scenarios)
accuracy/                research scripts for scoring past weeks
tests/                   offline unit tests: python -m unittest discover -s tests
```

## Contributing

Issues and PRs are welcome. Useful places to start: a Yahoo adapter, live-testing the ESPN adapter, parametrizing
`accuracy/` scripts, DST projections, and more scoring options (bonuses, kicker scoring).
House rule from the project's history: **a model change is only kept if it also holds up on past seasons (2022-2025
holdouts), not just last week.** Run `python -m unittest discover -s tests` before opening a PR, and never commit league
data, cookies or tokens.

## License

MIT, see [LICENSE](LICENSE).
