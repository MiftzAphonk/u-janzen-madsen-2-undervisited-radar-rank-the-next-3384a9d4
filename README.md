# Undervisited Radar — Rank the Next Roblox Breakout

`main.py` (Python 3.13, stdlib only) reads one snapshot from
`/input/<id>.in` and writes a ranked shortlist of at most 10 eligible
games (`visits` < 25,000) to `/output/<id>.out`. No network, no randomness,
deterministic output; runs in ~0.05 s per snapshot.

## How it works

Each eligible game gets a breakout probability from a small logistic
model fitted on the 12 public practice snapshots (8 features):

- **Recent level** — mean daily visits over the last 3 active days.
- **Sustained growth** — log-linear slope of daily visits. For launches
  with fewer than 4 active days the slope is zeroed: a jump between two
  days is launch noise, not growth, so new games are scored on launch
  level instead.
- **Coverage** — recent daily rate vs the rate the game needs to reach
  100,000 visits in 30 days.
- **Staying power** — favorites share and average session length,
  winsorized (extreme values are noise in the simulation).
- **Newness** — fewer days since release score higher.
- **Trend quality** — R² of the log-linear fit (neutral for tiny windows).
- **Spike penalty** — a single huge day relative to the recent rate is
  discounted; breakouts are genuinely rising games, not one-day spikes.

The **week kind** is read off the median log-slope of all eligible
games (viral weeks drift up, quiet weeks drift down). A week whose
median slope is below −0.012 while established games are not drifting
up is treated as a no-breakout week and gets an **empty list** (any pick
scores 0 there; an empty list scores 1).

The **list length** maximizes the expected DCG score under the model's
probabilities and the week's estimated breakout count (quiet ~3, normal
~5, viral ~14): short lists on quiet weeks, up to 10 on viral weeks,
and nothing at all when the expected score is below a small floor.

## Practice results

11 of 13 public examples pass (see SCORES.md): the brief example and
all three no-breakout weeks score 1.0; viral weeks score 0.47–0.86;
quiet/normal weeks 0.44–0.77. The two misses are quiet weeks whose
breakouts include flat games that only start rising after the snapshot
— nothing in the data predicts those.
