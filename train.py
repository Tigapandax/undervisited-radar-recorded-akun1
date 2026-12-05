#!/usr/bin/env python3
"""Refit weights.json for the Undervisited Radar ridge model.

Usage: python3 train.py <kit-dir>

Reads the 12 practice snapshots (examples/input/p01.in .. p12.in) and
their reference outcomes (examples/reference/pXX.out) from the kit,
builds the feature matrix for every eligible game present in outcomes,
and fits a ridge regression predicting log1p(visits gained over the
next 30 days). Features are standardized (population sd); the system
(Z^T Z + lam*I) w = Z^T (y - mean(y)) is solved by Gaussian elimination
with partial pivoting. The result is written to weights.json next to
this file, deterministically.
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as radar

LAM = 1.0


def solve_linear(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-300:
            continue
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_val = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot_val
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]
    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        total = aug[row][n]
        for k in range(row + 1, n):
            total -= aug[row][k] * x[k]
        x[row] = total / aug[row][row] if abs(aug[row][row]) > 1e-300 else 0.0
    return x


def fit(rows, targets):
    """Ridge fit on standardized features; returns the weights dict."""
    k = len(radar.FEATURE_NAMES)
    n = len(rows)
    mu = [sum(row[j] for row in rows) / n for j in range(k)]
    sd = []
    for j in range(k):
        var = sum((row[j] - mu[j]) ** 2 for row in rows) / n
        s = math.sqrt(var)
        sd.append(s if s > 1e-9 else 1.0)
    b0 = sum(targets) / n
    z = [[(row[j] - mu[j]) / sd[j] for j in range(k)] for row in rows]
    yc = [t - b0 for t in targets]
    a = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for i in range(n):
        zi = z[i]
        for r in range(k):
            b[r] += zi[r] * yc[i]
            zr = zi[r]
            arow = a[r]
            for c in range(k):
                arow[c] += zr * zi[c]
    for j in range(k):
        a[j][j] += LAM
    w = solve_linear(a, b)
    sse = 0.0
    for i in range(n):
        pred = b0 + sum(w[j] * z[i][j] for j in range(k))
        sse += (targets[i] - pred) ** 2
    resid_sd = math.sqrt(sse / n)
    if resid_sd == 0.0:
        resid_sd = 1.0
    return {
        "names": list(radar.FEATURE_NAMES),
        "mu": mu,
        "sd": sd,
        "w": w,
        "b0": b0,
        "resid_sd": resid_sd,
        "lam": LAM,
    }


def collect(kit_dir, case_ids):
    rows = []
    targets = []
    for case_id in case_ids:
        with open(os.path.join(kit_dir, "examples", "input", case_id + ".in"),
                  "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        with open(os.path.join(kit_dir, "examples", "reference", case_id + ".out"),
                  "r", encoding="utf-8") as fh:
            reference = json.load(fh)
        outcomes = reference.get("outcomes") or {}
        for game in snapshot.get("games") or []:
            visits = radar._num(game.get("visits"))
            if visits >= radar.ELIGIBLE_VISITS_MAX:
                continue
            gid = str(game.get("id", ""))
            if gid not in outcomes:
                continue
            feats, _need = radar.compute_features(game)
            gained = max(radar._num(outcomes[gid]) - visits, 0.0)
            rows.append(feats)
            targets.append(math.log1p(gained))
    return rows, targets


def main(argv):
    if len(argv) < 2:
        sys.stderr.write("usage: python3 train.py <kit-dir>\n")
        return 1
    kit_dir = argv[1]
    case_ids = ["p%02d" % i for i in range(1, 13)]
    rows, targets = collect(kit_dir, case_ids)
    weights = fit(rows, targets)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(weights, indent=1) + "\n")
    print("trained on %d rows -> %s" % (len(rows), out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
