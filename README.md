# Undervisited Radar

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given a snapshot of games, rank up to 10 under-visited games
(`visits < 25000`) by how likely they are to break out (reach 100,000
visits within the next 30 days), likeliest first.

![status](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tigapandax/undervisited-radar-recorded-akun1/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tigapandax/undervisited-radar-recorded-akun1/reward.svg)

## Method

- **Features (per eligible game):** level and trend of the recent daily
  visit series (3/7-day means, last day, shrunk OLS log-slopes over the
  full series and the last 5/7 days, acceleration), shape statistics
  (spike share, coefficient of variation, up-fraction, last-3 share),
  engagement (favorites ratio, session minutes), age, and a
  physics-style projection: the recent trend is extrapolated 30 days
  with a staying-power damping factor derived from favorites ratio and
  session length, giving a log-margin against the visits still needed
  to break out.
- **Model:** ridge regression (lambda = 1) on standardized features
  predicting `log1p(visits gained over the next 30 days)`, fit on the
  12 practice snapshots (`train.py` refits `weights.json` from the kit,
  bit-identically). The prediction is converted to a breakout
  probability through a calibrated normal CDF.
- **Ranking:** percentile-rank blend of the model probability (0.65)
  and the projection margin (0.35); ties broken by game id.
- **List length:** a platform drift estimate (median log-trend of
  already-popular games) detects no-breakout weeks (drift below
  -0.017 returns an empty list) and, blended with the summed breakout
  probabilities, sets the expected number of breakouts. The final list
  length maximizes the expected discounted score under that
  expectation.

Dev results: 100/100 (example exact, all 12 practice cases pass).
Leave-one-snapshot-out mean score 0.745; estimated hidden score 88/100.
Runtime ~0.08 s per case; output is deterministic and byte-identical
across runs.

## Usage

```
python3 main.py <input.in> <output.out>   # single case
python3 main.py                           # grader mode: /input -> /output
python3 train.py <kit-dir>                # refit weights.json
```

Python 3.13, standard library only.
