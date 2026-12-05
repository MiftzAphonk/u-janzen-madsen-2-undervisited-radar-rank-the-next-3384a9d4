"""Undervisited Radar challenger: 18-feature logistic, L2=0.5.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} with at most 10 eligible
(visits < 25,000) game ids to /output/<id>.out. Stdlib only, no network,
deterministic: the same input always yields the same bytes.

Practice result (kit formula, 12 public snapshots + brief example):
challenger 9.32 / 13 vs standing entry 8.40 / 13; leave-one-snapshot-out
7.94 vs 7.40. See SCORES.md.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots (68 breakouts
# among 2,325 eligible games), L2 = 0.5. Features, in order (see features()):
#   log(r3), shrunk log-slope, cover3, favorites share x10, session / 10,
#   -log(days since release), trend R^2, -log(spike),
#   log(r7), shrunk 7-day slope, acceleration, log(last day), log(visits),
#   launch level, fav x sess, <=2-day launch flag, slope x log r3,
#   cover3 x slope.
MU = [4.7201200441518285, 0.009904067302369625, 0.10396185964596293, 0.5176413682371919, 1.3718150537634402, -3.5727746340272803, 0.4164126343897107, -0.5022551541038613, 4.7379774701422495, 0.006798898877598401, 0.0045505966855527175, 4.696691057957086, 8.059431624644303, 0.740130198092017, 0.8359478564640909, 0.056344086021505375, 0.06525788864908214, 0.0030575888565044077]
SD = [1.6032596563020345, 0.0474035316341755, 0.17033836942693034, 0.27738350277707896, 0.7252476449048622, 1.5817431155028097, 0.30976067675002106, 0.5212468662002616, 1.593302989227357, 0.06414860227643551, 0.06580133044630071, 1.614792365672087, 1.3163214084674832, 1.9722643494707526, 0.7394774590301202, 0.23058497347378823, 0.2763483571010062, 0.016097423693885945]
W = [0.4089655119302856, -0.02442612686515456, -0.755135107044448, 0.8685344675115106, 0.7882021341006544, 0.23874814638300326, -0.513923522471168, 2.087636486275864, -0.15075249837673116, -0.43790393458957155, -0.8210276188545419, 2.034495975422657, 0.35025676360976554, 0.09118431159822563, -0.5980332721577124, 0.16959404988770885, 1.842108240408737, 0.08262028794680974]
BIAS = -7.027386879129515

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


def features(g):
    """18 features: the standing 8, then the 10 extras."""
    d = g.get("daily_visits") or [0]
    days = g.get("days_since_release") or 14
    if days < 1:
        days = 1
    active = max(1, min(days, len(d)))
    act = d[-active:]
    k = min(3, len(act))
    r3 = sum(act[-k:]) / k
    slope, r2 = log_slope(act)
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
    fav_c = min(fav, 0.12) * 10.0
    sess_c = min(sess, 30.0) / 10.0
    log_r3 = math.log(max(r3, 1.0))
    base = [log_r3, slope_s, cover3, fav_c, sess_c,
            -math.log(days), r2c, -math.log(max(spike, 1.0))]
    k7 = min(7, len(act))
    r7 = sum(act[-k7:]) / k7
    w7 = act[-7:]
    if len(w7) < 4:
        slope7 = 0.0
    else:
        s7, _ = log_slope(w7)
        slope7 = s7 * len(w7) / (len(w7) + 8.0)
    if len(act) > 7:
        s_rest, _ = log_slope(act[:-7])
        accel = slope7 - s_rest * (len(act) - 7) / (len(act) - 7 + 8.0)
    else:
        accel = 0.0
    launch_level = math.log(max(sum(act) / len(act), 1.0)) if active <= 4 else 0.0
    extras = [
        math.log(max(r7, 1.0)),
        slope7,
        accel,
        math.log(max(act[-1], 1.0)),
        math.log(max(visits, 1.0)),
        launch_level,
        fav_c * sess_c,
        1.0 if days <= 2 else 0.0,
        slope_s * log_r3,
        cover3 * slope_s,
    ]
    return base + extras


def game_prob(g):
    """Breakout probability and raw log-slope for one game."""
    d = g.get("daily_visits") or [0]
    days = g.get("days_since_release") or 14
    if days < 1:
        days = 1
    active = max(1, min(days, len(d)))
    act = d[-active:]
    slope, _ = log_slope(act)
    x = features(g)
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
