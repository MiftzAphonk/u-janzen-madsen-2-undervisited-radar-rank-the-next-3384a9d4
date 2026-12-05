# Practice scores (kit checker, bar 0.4 except ex1 bar 1.0)

Challenger: 18-feature logistic, L2=0.5 (see main.py). Week classification
and expected-DCG list length follow the standing entry's policy.

| case | kind | breakouts | standing | challenger |
|------|------|-----------|----------|------------|
| ex1  | brief example | 1 | 1.0000 | 1.0000 |
| p01  | quiet | 2 | 0.0000 | 0.0000 |
| p02  | quiet | 2 | 0.4693 | 0.7654 |
| p03  | quiet | 3 | 0.7654 | 0.7654 |
| p04  | normal | 5 | 0.5087 | 0.5531 |
| p05  | normal | 4 | 0.4415 | 0.6367 |
| p06  | normal | 7 | 0.3109 | 0.3109 |
| p07  | viral | 15 | 0.4737 | 0.5619 |
| p08  | viral | 14 | 0.8630 | 0.8643 |
| p09  | viral | 16 | 0.5685 | 0.8604 |
| p10  | none | 0 | 1.0000 | 1.0000 |
| p11  | none | 0 | 1.0000 | 1.0000 |
| p12  | none | 0 | 1.0000 | 1.0000 |

Kit total: challenger **9.32 / 13** vs standing **8.40 / 13**.
Leave-one-snapshot-out (12 practice cases): challenger 7.94 vs 8-feature
re-fit baseline 7.21. Runtime ~0.05 s per snapshot (2 s cap), output
byte-identical across repeated runs.
