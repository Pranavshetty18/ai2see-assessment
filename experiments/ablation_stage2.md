# Stage 2 ablation (fixed weight, reused zoom index)

| Variant | Correct | Right video, wrong moment | Wrong video |
|---|---|---|---|
| full-only | 10 | 1 | 2 |
| full+grid w=0.55 | 10 | 1 | 2 |
| full+grid w=0.90 | 10 | 2 | 1 |
| full+motion w=0.55 | 9 | 2 | 2 |
| full+motion w=0.90 | 9 | 4 | 0 |
| full+grid+motion w=0.55 | 10 | 1 | 2 |
| full+grid+motion w=0.90 | 10 | 3 | 0 |
| full+grid+motion adaptive(colour rule) | 11 | 2 | 0 |

Picks per variant are in `ablation_stage2.json`. Accept windows are post-hoc eye labels on the tuning queries.
