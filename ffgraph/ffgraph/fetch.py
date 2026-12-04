"""Runtime fetchers for third-party expert data. Nothing fetched here is committed to git.

FantasyPros publishes consensus expert rankings (ECR) as public web pages. We download the current-week pages once per
run for *personal, non-commercial analysis* and keep them in data/raw/fp/ (gitignored). Please respect FantasyPros'
terms of use, keep the request volume low (5 requests per run), and do not redistribute what you download.
"""
import os, re, json, time
import requests
from . import data, config

UA = {"User-Agent": "Mozilla/5.0 (ffgraph personal-use fetcher)"}
BASE = "https://www.fantasypros.com/nfl/rankings/"
FP_DIR = os.path.join(data.RAW, "fp")


def page_name(pos, preset=None):
    preset = preset or config.load()["scoring"]["preset"]
    if pos in ("qb", "k"):
        return pos                                    # QB board is the 2QB-style page; K has one scoring
    return {"ppr": "ppr-", "half": "half-point-ppr-", "standard": "", "std": ""}[preset] + pos


def local_paths(week):
    return {p: os.path.join(FP_DIR, f"week{week:02d}_{p}.html") for p in ("qb", "rb", "wr", "te", "k")}


def _page_week(path):
    m = re.search(r"var ecrData = (\{.*?\});\s*\n", open(path).read(), re.S)
    return int(json.loads(m.group(1)).get("week")) if m else None


def fetch_fp(week, refresh=False):
    """Download current-week FantasyPros pages. Returns {pos: path}, or None if unavailable / not the requested week."""
    os.makedirs(FP_DIR, exist_ok=True)
    paths = local_paths(week)
    if not refresh and all(os.path.exists(p) for p in paths.values()):
        return paths
    for pos, path in paths.items():
        try:
            r = requests.get(f"{BASE}{page_name(pos)}.php", headers=UA, timeout=30)
            r.raise_for_status()
        except Exception as e:
            print(f"[fetch] FantasyPros {pos} unavailable ({e}); continuing without expert ranks")
            return None
        open(path, "w").write(r.text)
        w = _page_week(path)
        if w != week:
            print(f"[fetch] FantasyPros is currently showing week {w}, not {week}; skipping expert ranks for this run")
            os.remove(path)
            return None
        time.sleep(1.0)
    return paths


if __name__ == "__main__":
    import sys
    print(fetch_fp(int(sys.argv[1]), refresh=True))
