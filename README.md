# Undervisited Radar — Rank the Next Roblox Breakout

`main.py` (Python 3.13, stdlib only) reads one snapshot from
`/input/<id>.in` and writes a ranked shortlist of at most 10 eligible
games (`visits` < 25,000) to `/output/<id>.out`. No network, no randomness,
deterministic output; runs in ~0.05 s per snapshot.

## How it works

Each eligible game gets a breakout probability from an 18-feature
logistic model fitted on the 12 public practice snapshots (L2 = 0.5).
The eight base features are the standing entry's — recent level,
sustained log-slope (zeroed for launches with fewer than 4 active days),
coverage vs the rate needed to reach 100,000 visits in 30 days, favorites
share and session length (winsorized), newness, trend R², and a one-day
spike penalty — plus ten more: 7-day level and slope, acceleration,
last-day level, total visits, launch level, a favorites × session
interaction, a ≤2-day launch flag, and slope × level / slope × coverage
interactions.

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

Kit total **9.32 / 13** vs the standing entry's 8.40 / 13 (see SCORES.md):
the brief example and all three no-breakout weeks score 1.0; viral weeks
0.56–0.86; quiet/normal weeks 0.31–0.77. The one miss is a quiet week
whose breakouts include flat games that only start rising after the
snapshot — nothing in the data predicts those. Leave-one-snapshot-out
total is 7.94 / 12, ahead of an 8-feature re-fit's 7.21 / 12, so the
extra features generalize rather than just memorizing the practice set.
