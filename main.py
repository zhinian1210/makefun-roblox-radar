"""Undervisited Radar: rank the next Roblox breakout.

Reads every snapshot mounted at /input/<id>.in, and for each one writes a
ranked shortlist of game ids to /output/<id>.out: the games still under
25,000 visits that look most likely to pass 100,000 visits within the
30 days after the snapshot, surest first, at most 10 of them.

How a game is judged
--------------------
Only the part of the daily series from its first non-zero day on is used.
From that segment three log-linear trend slopes are measured (the last
4 days, the last 7 days and the whole segment) and blended.  A game's
staying power -- how many of its visits turned into favorites, and how
long its sessions run -- scales that trend up or down, because growth
only carries a game to 100,000 if it lasts.  The blended daily growth
rate, capped and slowly decaying, is then compounded for 30 days from
the game's current level (the median of its last 5 days, which shrugs
off a single spike day) to estimate its 30-day gain.  The estimate is
divided by the gain the game actually needs (100,000 minus its visits)
and discounted when the last week's growth is ragged rather than a
smooth climb (the R^2 of the last 7 days' log-linear fit), which is
what separates a real climb from a spike that is already fading.

How the week is judged
----------------------
The whole platform's daily visits, last 3 days against first 3, drift
up in a viral week, sit flat in a normal week and sag in a quiet one.
When that drift is weak and the snapshot is a full one, nothing is
breaking out and the answer is an empty list.  Otherwise the shortlist
is kept short in a quiet week (3 picks), medium in a normal week (8)
and full in a viral week (10): every extra wrong pick dilutes the
score, so the list only grows when the week supports it.

Deterministic, standard library only, no randomness, no network.
"""

import json
import math
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
TARGET = 100000
ELIGIBLE_UNDER = 25000


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def log_slope(values):
    """Least-squares slope of log(value + 1) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    denom = sum((i - mean_x) ** 2 for i in range(n))
    if denom == 0.0:
        return 0.0
    numer = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(ys))
    return numer / denom


def fit_quality(values):
    """R^2 of the log-linear fit over the given window (1 = smooth climb)."""
    n = len(values)
    if n < 3:
        return 0.0
    ys = [math.log(v + 1.0) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    denom = sum((i - mean_x) ** 2 for i in range(n))
    if denom == 0.0:
        return 0.0
    slope = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(ys)) / denom
    total = sum((y - mean_y) ** 2 for y in ys)
    if total == 0.0:
        return 0.0
    resid = sum((y - (mean_y + slope * (i - mean_x))) ** 2
                for i, y in enumerate(ys))
    return max(0.0, 1.0 - resid / total)


def as_number(value, default=0.0):
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def game_score(game):
    """Breakout score for one game, or None when it cannot be ranked."""
    visits = as_number(game.get("visits"), 0.0)
    if visits >= ELIGIBLE_UNDER:
        return None
    raw_daily = game.get("daily_visits")
    if not isinstance(raw_daily, list):
        return None
    daily = [as_number(v, 0.0) for v in raw_daily]
    start = None
    for i, v in enumerate(daily):
        if v > 0:
            start = i
            break
    if start is None:
        return None
    segment = daily[start:]
    level = median(segment[-5:])
    if level <= 0:
        return None

    favorites = as_number(game.get("favorites"), 0.0)
    fav_ratio = favorites / visits if visits > 0 else 0.0
    session = as_number(game.get("avg_session_min"), 0.0)
    staying = 1.0 + 0.5 * (fav_ratio - 0.045) * 10.0 \
        + 0.3 * (session - 13.0) / 10.0
    staying = max(0.2, min(2.2, staying))

    trend = (0.34 * log_slope(segment[-4:])
             + 0.33 * log_slope(segment[-7:])
             + 0.33 * log_slope(segment))
    rate = max(-0.05, min(0.16, trend * staying))

    gain = 0.0
    current = level
    step = rate
    for _ in range(30):
        current *= 1.0 + step
        gain += current
        step *= 0.97

    need = TARGET - visits
    if need <= 0:
        return None
    score = gain / need
    score *= 0.6 + 0.4 * fit_quality(segment[-7:])
    return score


def platform_drift(games):
    """Total daily visits of the last 3 days over the first 3 days."""
    first = 0.0
    last = 0.0
    for game in games:
        raw_daily = game.get("daily_visits")
        if not isinstance(raw_daily, list) or not raw_daily:
            continue
        daily = [as_number(v, 0.0) for v in raw_daily]
        first += sum(daily[:3])
        last += sum(daily[-3:])
    if first <= 0:
        return 1.0
    return last / first


def rank_snapshot(snapshot):
    if isinstance(snapshot, list):
        games = snapshot
    elif isinstance(snapshot, dict):
        games = snapshot.get("games")
    else:
        games = None
    if not isinstance(games, list):
        return []
    games = [g for g in games if isinstance(g, dict)]

    drift = platform_drift(games)
    if len(games) > 20 and drift < 1.08:
        return []  # a dead week: nothing is breaking out
    if drift < 1.28:
        cap = 3
    elif drift < 1.48:
        cap = 8
    else:
        cap = 10

    scored = []
    seen = set()
    for game in games:
        gid = game.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        score = game_score(game)
        if score is None:
            continue
        seen.add(gid)
        scored.append((score, gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for score, gid in scored if score >= 0.5][:cap]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    text = json.dumps({"ranked": ranked})
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(out_path, 0o644)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        names = sorted(os.listdir(INPUT_DIR))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(INPUT_DIR, name)
        if not os.path.isfile(in_path):
            continue
        out_path = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
        process_file(in_path, out_path)


if __name__ == "__main__":
    main()
