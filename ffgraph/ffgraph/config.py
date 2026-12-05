"""League configuration: platform, ids, scoring, lineup slots.

Looks for (first hit wins):
  1. $FFGRAPH_CONFIG
  2. <repo>/config.yaml          (gitignored, yours)
  3. <repo>/config.example.yaml  (shipped defaults: half-PPR, 1 QB)

Scoring is expressed as the *difference* from nflverse's built-in ``fantasy_points`` (standard scoring: 0 PPR,
4-pt passing TD, -2 INT/fumble lost, 0.1/yd rushing + receiving, 0.04/yd passing) so that the default half-PPR config
reproduces the original model exactly.
"""
import os, copy
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # .../<repo>
PRESET_REC = {"ppr": 1.0, "half": 0.5, "standard": 0.0, "std": 0.0}
NFLVERSE_DEFAULTS = {"pass_yd": 0.04, "pass_td": 4.0, "pass_int": -2.0, "rush_yd": 0.1, "rush_td": 6.0,
                     "rec_yd": 0.1, "rec_td": 6.0, "fumble_lost": -2.0, "te_reception_bonus": 0.0}
SLOT_ELIGIBLE = {"QB": {"QB"}, "RB": {"RB"}, "WR": {"WR"}, "TE": {"TE"}, "K": {"K"}, "DST": {"DST"},
                 "FLEX": {"RB", "WR", "TE"}, "SUPERFLEX": {"QB", "RB", "WR", "TE"},
                 "RB_WR": {"RB", "WR"}, "WR_TE": {"WR", "TE"}}
DEFAULT = {
    "league": {"platform": "manual", "league_id": "", "team_id": "", "season": 2026, "name": "My Team"},
    "scoring": {"preset": "half", "overrides": {}},
    "slots": {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "SUPERFLEX": 0, "RB_WR": 0, "WR_TE": 0, "K": 1, "DST": 1,
              "BENCH": 6},
    "keepers": {"enabled": False, "max_keepers": 0},
    "faab": {"enabled": False, "budget": 100},
    "roster_path": "ffgraph/roster.json",
}


def config_path():
    env = os.environ.get("FFGRAPH_CONFIG")
    if env:
        return env
    for name in ("config.yaml", "config.example.yaml"):
        p = os.path.join(REPO, name)
        if os.path.exists(p):
            return p
    return None


def _merge(base, over):
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


_cache = {}


def load(reload=False):
    p = config_path()
    if p in _cache and not reload:
        return _cache[p]
    cfg = copy.deepcopy(DEFAULT)
    if p:
        with open(p) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    cfg["_path"] = p
    preset = str(cfg["scoring"].get("preset", "half")).lower()
    if preset not in PRESET_REC:
        raise ValueError(f"scoring.preset must be one of ppr|half|standard, got {preset!r}")
    cfg["scoring"]["preset"] = preset
    unknown = set(cfg["scoring"].get("overrides") or {}) - set(NFLVERSE_DEFAULTS) - {"reception"}
    if unknown:
        raise ValueError(f"unknown scoring overrides {sorted(unknown)}; valid: {sorted(NFLVERSE_DEFAULTS) + ['reception']}")
    _cache[p] = cfg
    return cfg


def scoring_weights(cfg=None):
    """Resolved per-stat point values (reception included)."""
    cfg = cfg or load()
    w = dict(NFLVERSE_DEFAULTS)
    w["reception"] = PRESET_REC[cfg["scoring"]["preset"]]
    w.update({k: float(v) for k, v in (cfg["scoring"].get("overrides") or {}).items()})
    return w


def scoring_signature(cfg=None):
    return {k: round(v, 6) for k, v in sorted(scoring_weights(cfg).items())}


def roster_path(cfg=None):
    cfg = cfg or load()
    p = cfg.get("roster_path") or DEFAULT["roster_path"]
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def default_season(cfg=None):
    return int((cfg or load())["league"].get("season") or 2026)
