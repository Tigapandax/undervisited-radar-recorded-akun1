#!/usr/bin/env python3
"""Undervisited Radar: rank under-visited games by breakout likelihood.

Reads one JSON snapshot {"snapshot_date": ..., "games": [...]} and writes
{"ranked": [ids]} with at most 10 unique ids of eligible games
(visits < 25000), likeliest breakout first. A breakout means the game
reaches 100000 visits within the next 30 days.

Method: a ridge regression (weights.json, refit by train.py) predicts
log1p(visits gained over the next 30 days) from 27 per-game features
built from the recent daily-visit series, favorites and session length.
The prediction is turned into a breakout probability and blended with a
physics-style projection margin (exponential extrapolation of the recent
trend, damped by a staying-power factor). A platform-wide drift estimate
(median log-trend of already-popular games) detects quiet weeks with no
breakouts at all and calibrates how many picks to return.

Usage:
  python3 main.py <input.in> <output.out>     single-case mode
  python3 main.py                             grader mode: scan
      $MAKEFUN_INPUT_DIR (default /input) for *.in and write same-stem
      .out files into $MAKEFUN_OUTPUT_DIR (default /output).
"""

import json
import math
import os
import statistics
import sys
import tempfile

ELIGIBLE_VISITS_MAX = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10
DRIFT_EMPTY_THRESHOLD = -0.017
DRIFT_MIN_GAMES = 30

FEATURE_NAMES = [
    "log_recent3",
    "log_recent7",
    "log_last1",
    "slope_all",
    "slope5",
    "slope7",
    "accel",
    "fav_ratio",
    "session",
    "log_age",
    "spike_share",
    "cv",
    "up_frac",
    "last3_share",
    "s_eff",
    "margin",
    "log_need",
    "hist_n",
    "log_visits",
    "runway",
    "growth_ratio",
    "young_launch",
    "slope_x_sp",
    "level_x_slope",
    "last3_vs_prev",
    "log_favcount",
    "sess_x_fav",
]
MARGIN_INDEX = FEATURE_NAMES.index("margin")


def _num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def ols_slope(values):
    """Least-squares slope of values against day index 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(values):
        dx = i - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    if den <= 0.0:
        return 0.0
    return num / den


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def effective_series(game):
    """Daily visits trimmed to the game's age (zeros before release)."""
    raw = game.get("daily_visits") or []
    series = [_num(v) for v in raw]
    if not series:
        series = [0.0]
    age = int(_num(game.get("days_since_release"), 1.0))
    if 0 < age < len(series):
        return series[len(series) - age:]
    if age <= 0:
        return series[-1:]
    return series


def game_fields(game):
    visits = _num(game.get("visits"))
    favorites = _num(game.get("favorites"))
    session = _num(game.get("avg_session_min"))
    age = _num(game.get("days_since_release"), 1.0)
    return visits, favorites, session, age


def compute_features(game):
    """Return (feature list in FEATURE_NAMES order, need)."""
    visits, favorites, session, age = game_fields(game)
    eff = effective_series(game)
    n = len(eff)
    logs = [math.log1p(v) for v in eff]

    recent3 = eff[-3:]
    recent7 = eff[-7:]
    recent3_mean = _mean(recent3)
    recent7_mean = _mean(recent7)

    log_recent3 = math.log1p(recent3_mean)
    log_recent7 = math.log1p(recent7_mean)
    log_last1 = math.log1p(eff[-1])

    slope_all = ols_slope(logs) * (n / (n + 3.0))
    k5 = min(n, 5)
    slope5 = ols_slope(logs[-5:]) * (k5 / (k5 + 3.0))
    k7 = min(n, 7)
    slope7 = ols_slope(logs[-7:]) * (k7 / (k7 + 3.0))

    h = max(2, n // 2)
    accel = ols_slope(logs[-h:]) - ols_slope(logs[:h])

    fav_ratio = favorites / max(visits, 1.0)
    log_age = math.log(max(age, 1.0))

    total = sum(eff)
    spike_share = (max(eff) / total) if total > 0 else 0.0
    mean_eff = _mean(eff)
    if mean_eff > 0:
        var = sum((v - mean_eff) ** 2 for v in eff) / n
        cv = math.sqrt(var) / mean_eff
    else:
        cv = 0.0
    if n >= 2:
        ups = sum(1 for i in range(n - 1) if eff[i + 1] > eff[i])
        up_frac = ups / (n - 1)
    else:
        up_frac = 0.0
    last3_share = (sum(recent3) / total) if total > 0 else 0.0

    sp = _clip(0.35 + 4.0 * fav_ratio + 0.02 * session, 0.3, 1.0)
    s_eff = slope_all * sp
    level = max(recent3_mean, 0.5)
    if abs(s_eff) < 1e-9:
        proj = level * 30.0
    else:
        proj = min(level * (math.exp(min(30.0 * s_eff, 700.0)) - 1.0) / s_eff, 1e12)
    need = BREAKOUT_TARGET - visits
    margin = math.log(max(proj, 1e-9) / max(need, 1.0))

    log_need = math.log(max(need, 1.0))
    hist_n = float(n)
    log_visits = math.log1p(max(visits, 0.0))
    runway = math.log(max(need, 1.0) / max(recent3_mean, 0.5))
    growth_ratio = math.log((recent3_mean + 1.0) / (recent7_mean + 1.0))
    young_launch = math.log1p(recent3_mean) if age <= 3 else 0.0
    slope_x_sp = slope_all * sp
    level_x_slope = math.log1p(recent3_mean) * slope_all
    if n >= 7:
        prev = _mean(eff[-7:-3])
    elif n > 3:
        prev = _mean(eff[:-3])
    else:
        prev = recent3_mean
    last3_vs_prev = math.log((recent3_mean + 1.0) / (prev + 1.0))
    log_favcount = math.log1p(max(favorites, 0.0))
    sess_x_fav = session * fav_ratio

    feats = [
        log_recent3,
        log_recent7,
        log_last1,
        slope_all,
        slope5,
        slope7,
        accel,
        fav_ratio,
        session,
        log_age,
        spike_share,
        cv,
        up_frac,
        last3_share,
        s_eff,
        margin,
        log_need,
        hist_n,
        log_visits,
        runway,
        growth_ratio,
        young_launch,
        slope_x_sp,
        level_x_slope,
        last3_vs_prev,
        log_favcount,
        sess_x_fav,
    ]
    return feats, need


def platform_drift(games):
    """Median log-trend of popular games, or None when undefined."""
    slopes = []
    for game in games:
        visits = _num(game.get("visits"))
        if visits < ELIGIBLE_VISITS_MAX:
            continue
        raw = game.get("daily_visits") or []
        series = [_num(v) for v in raw]
        if len(series) < 2:
            continue
        slopes.append(ols_slope([math.log1p(v) for v in series]))
    if len(slopes) < DRIFT_MIN_GAMES:
        return None
    return statistics.median(slopes)


def load_weights():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {
            "mu": [float(v) for v in data["mu"]],
            "sd": [float(v) for v in data["sd"]],
            "w": [float(v) for v in data["w"]],
            "b0": float(data["b0"]),
            "resid_sd": float(data["resid_sd"]),
        }
    except (OSError, ValueError, KeyError, TypeError):
        k = len(FEATURE_NAMES)
        return {"mu": [0.0] * k, "sd": [1.0] * k, "w": [0.0] * k,
                "b0": 0.0, "resid_sd": 1.0}


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _percentiles(values):
    """Ascending percentile ranks: lowest 0, highest 1 (stable ties)."""
    count = len(values)
    if count <= 1:
        return [1.0] * count
    order = sorted(range(count), key=lambda i: values[i])
    pct = [0.0] * count
    for rank, idx in enumerate(order):
        pct[idx] = rank / (count - 1)
    return pct


def rank_snapshot(snapshot, weights):
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift is not None and drift < DRIFT_EMPTY_THRESHOLD:
        return []

    eligible = []
    seen_ids = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        visits = _num(game.get("visits"))
        if visits >= ELIGIBLE_VISITS_MAX:
            continue
        gid = str(game.get("id", ""))
        if not gid or gid in seen_ids:
            continue
        seen_ids.add(gid)
        eligible.append(game)
    if not eligible:
        return []

    mu = weights["mu"]
    sd = weights["sd"]
    w = weights["w"]
    b0 = weights["b0"]
    resid_sd = weights["resid_sd"] if weights["resid_sd"] > 0 else 1.0

    entries = []
    for game in eligible:
        feats, need = compute_features(game)
        pred = b0
        for j, x in enumerate(feats):
            pred += w[j] * (x - mu[j]) / sd[j]
        z = (pred - math.log(max(need, 1.0))) / resid_sd
        prob = _phi(0.7 * z - 0.3)
        entries.append({
            "id": str(game.get("id", "")),
            "prob": prob,
            "margin": feats[MARGIN_INDEX],
        })

    pct_prob = _percentiles([e["prob"] for e in entries])
    pct_margin = _percentiles([e["margin"] for e in entries])
    for i, entry in enumerate(entries):
        entry["blend"] = 0.65 * pct_prob[i] + 0.35 * pct_margin[i]

    ranked = sorted(entries, key=lambda e: (-e["blend"], e["id"]))

    drift_value = drift if drift is not None else 0.0
    prob_sum = sum(e["prob"] for e in entries)
    e_t = _clip(0.5 * (5.2 + 380.0 * drift_value) + 0.5 * prob_sum, 1.0, 18.0)
    base = min(round(e_t), MAX_PICKS)

    disc = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS + 1)]

    def value(length):
        if length == 0:
            return 0.0
        earned = sum(ranked[i]["prob"] * disc[i] for i in range(length))
        denom_len = max(length, base)
        denom = sum(disc[i] for i in range(denom_len)) if denom_len > 0 else 1.0
        return earned / denom

    best_len = 0
    best_val = value(0)
    max_len = min(MAX_PICKS, len(ranked))
    for length in range(1, max_len + 1):
        val = value(length)
        if val > best_val + 1e-12:
            best_val = val
            best_len = length

    return [ranked[i]["id"] for i in range(best_len)]


def solve_snapshot(snapshot):
    return {"ranked": rank_snapshot(snapshot, load_weights())}


def _write_atomic(path, text):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".out")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _solve_file(input_path, output_path, weights):
    with open(input_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot, weights)
    _write_atomic(output_path, json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    weights = load_weights()
    if len(argv) >= 3:
        _solve_file(argv[1], argv[2], weights)
        return 0
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(input_dir):
        return 0
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        _solve_file(os.path.join(input_dir, name),
                    os.path.join(output_dir, stem + ".out"), weights)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
