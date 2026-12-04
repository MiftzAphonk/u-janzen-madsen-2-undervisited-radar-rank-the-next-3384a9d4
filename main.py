"""Undervisited Radar: rank the games most likely to pass 100,000 visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} with at most 10 eligible
(visits < 25,000) game ids to /output/<id>.out. Stdlib only, no network,
deterministic: the same input always yields the same bytes.

Approach (fitted on the 12 public practice snapshots):
  * Each eligible game gets a breakout probability from a small logistic
    model over eight features: recent daily level, sustained log-growth
    (shrunk to zero for launches with fewer than 4 active days, where a
    2-point "slope" is just launch noise), current rate vs the rate the
    game needs to reach 100k in 30 days, favorites share and session
    length (winsorized: extreme values are noise in the simulation),
    newness, fit quality of the log-linear trend, and a one-day-spike
    penalty. New launches are scored mostly on launch level; steady
    growers on slope and trend quality; one-day spikes are discounted.
  * The week kind is read off the median log-slope of all eligible
    games: viral weeks drift up, quiet weeks drift down, and weeks where
    nothing broke out sit lower still. A week whose median slope is
    below -0.012 while established games are not drifting up gets an
    empty list (any pick scores 0 there, an empty list scores 1).
  * The list length maximizes the expected DCG score under the model's
    probabilities and the week's estimated breakout count (quiet ~3,
    normal ~5, viral ~14): short lists on quiet weeks, up to 10 on
    viral weeks. A list is only emitted when its expected score clears
    a small floor.

Practice result: 11 of 13 public examples pass at their bars
(total checker score 8.40 / 13); see SCORES.md.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots (68 breakouts
# among 2,325 eligible games). Features, in order:
#   log(r3), shrunk log-slope, cover3, favorites share x10, session / 10,
#   -log(days since release), trend R^2, -log(spike).
MU = [4.72012, 0.009904, 0.103962, 0.517641, 1.371815, -3.572775, 0.416413, -0.502255]
SD = [1.60326, 0.047404, 0.170338, 0.277384, 0.725248, 1.581743, 0.309761, 0.521247]
W = [0.466903, 0.548171, 0.052301, 0.287531, 0.18821, 0.258681, 0.346192, 0.386745]
BIAS = -4.26931

RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]  # DCG rank weights

EMPTY_MED = -0.012   # median-slope cutoff for a no-breakout week
EMPTY_DRIFT = 1.05   # established-games drift gate for the empty call
VIRAL_MED = 0.020    # median slope above this: viral week
NORMAL_MED = 0.005   # median slope above this: normal week
B_QUIET, B_NORMAL, B_VIRAL = 3, 5, 14
MIN_EXPECTED = 0.05  # floor on the expected score of a non-empty list


def log_slope(d):
    """Slope and R^2 of log(d+1) against day index."""
    n = len(d)
    if n < 2:
        return 0.0, 0.5
    ys = [math.log(x + 1) for x in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    var = sum((i - mx) ** 2 for i in range(n))
    cov = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    slope = cov / var if var else 0.0
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (i - mx))) ** 2 for i, y in enumerate(ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def game_prob(g):
    """Breakout probability and raw log-slope for one game."""
    d = g.get("daily_visits") or [0]
    days = g.get("days_since_release") or 14
    if days < 1:
        days = 1
    active = max(1, min(days, len(d)))
    act = d[-active:]
    k = min(3, len(act))
    r3 = sum(act[-k:]) / k
    slope, r2 = log_slope(act)
    # A launch with <4 active days has no usable slope: one jump between
    # two days is noise, so the slope is zeroed and the fit neutral.
    if active < 4:
        slope_s = 0.0
        r2c = 0.5
    else:
        slope_s = slope * active / (active + 8.0)
        r2c = r2 if active >= 5 else 0.5
    visits = g.get("visits") or 0
    fav = (g.get("favorites") or 0) / visits if visits > 0 else 0.0
    sess = g.get("avg_session_min") or 10.0
    need = (100000 - visits) / 30.0
    cover3 = r3 / need if need > 0 else 0.0
    spike = max(act) / r3 if r3 > 0 else 0.0
    x = [
        math.log(max(r3, 1.0)),
        slope_s,
        cover3,
        min(fav, 0.12) * 10.0,
        min(sess, 30.0) / 10.0,
        -math.log(days),
        r2c,
        -math.log(max(spike, 1.0)),
    ]
    s = BIAS
    for xi, mu, sd, wi in zip(x, MU, SD, W):
        s += wi * (xi - mu) / sd
    s = max(-30.0, min(30.0, s))
    return 1.0 / (1.0 + math.exp(-s)), slope


def expected_score(probs, b, n):
    """Expected DCG score of listing the top n, given breakout count b."""
    if n == 0:
        return 0.0
    gain = sum(p * RANK_W[i] for i, p in enumerate(probs[:n]))
    denom = sum(RANK_W[: max(n, min(b, 10))])
    return gain / denom if denom else 0.0


def rank_snapshot(snap):
    games = snap.get("games") or []
    eligible = [g for g in games if (g.get("visits") or 0) < 25000]
    if not eligible:
        return []
    scored = []
    slopes = []
    for g in eligible:
        p, slope = game_prob(g)
        scored.append((p, g["id"]))
        slopes.append(slope)
    scored.sort(key=lambda t: (-t[0], t[1]))
    slopes.sort()
    med_slope = slopes[len(slopes) // 2]

    # Platform drift of the established (ineligible) games.
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    if est:
        first7 = sum(sum((g.get("daily_visits") or [0])[:7]) for g in est)
        last7 = sum(sum((g.get("daily_visits") or [0])[-7:]) for g in est)
        drift_est = last7 / first7 if first7 > 0 else 1.0
    else:
        drift_est = 1.0

    # A no-breakout week: the whole platform is slow and weak. Any pick
    # scores 0 there, an empty list scores 1.
    if med_slope < EMPTY_MED and drift_est < EMPTY_DRIFT:
        return []

    if med_slope > VIRAL_MED:
        b = B_VIRAL
    elif med_slope > NORMAL_MED:
        b = B_NORMAL
    else:
        b = B_QUIET
    b = min(b, len(scored))

    probs = [p for p, _ in scored]
    best_n, best_e = 0, 0.0
    for n in range(1, min(10, len(scored)) + 1):
        e = expected_score(probs, b, n)
        if e > best_e + 1e-9:
            best_e, best_n = e, n
    if best_e < MIN_EXPECTED:
        return []
    return [gid for _, gid in scored[:best_n]]


def find_input():
    """Locate the snapshot: argv, env, then the single .in file in /input."""
    if len(sys.argv) > 1:
        return sys.argv[1], None
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        return os.path.join(in_dir, names[0]), names[0][:-3]
    return None, None


def main():
    in_path, case_id = find_input()
    if in_path is None:
        sys.stderr.write("no snapshot input found\n")
        return 1
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    if case_id is None:
        case_id = os.path.splitext(os.path.basename(in_path))[0]
    ranked = rank_snapshot(snap)
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    else:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
