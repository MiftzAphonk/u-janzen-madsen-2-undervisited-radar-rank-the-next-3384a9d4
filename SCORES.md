# Practice scores (kit checker, bar 0.4 except ex1 bar 1.0)

Final model: 8-feature logistic (see main.py), median-slope week
classification, expected-DCG list length. 11/13 pass.

| case | kind | breakouts | score | pass |
|------|------|-----------|-------|------|
| ex1  | brief example | 1 | 1.0000 | yes |
| p01  | quiet | 2 | 0.0000 | no — breakouts are a flat game and a declining 3-day launch |
| p02  | quiet | 2 | 0.4693 | yes |
| p03  | quiet | 3 | 0.7654 | yes |
| p04  | normal | 5 | 0.5087 | yes |
| p05  | normal | 4 | 0.4415 | yes |
| p06  | normal | 7 | 0.3109 | no — list too short (3) for 7 breakouts |
| p07  | viral | 15 | 0.4737 | yes |
| p08  | viral | 14 | 0.8630 | yes |
| p09  | viral | 16 | 0.5685 | yes |
| p10  | none | 0 | 1.0000 | yes (empty list) |
| p11  | none | 0 | 1.0000 | yes (empty list) |
| p12  | none | 0 | 1.0000 | yes (empty list) |

Total checker score: 8.40 / 13. Runtime ~0.05 s per snapshot
(2 s cap), output byte-identical across repeated runs.
