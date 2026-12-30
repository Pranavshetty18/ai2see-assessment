# Stage 3 baseline vs rejection (all 20 queries)

Baseline = Stage 2 system (zoom index + transition auto), always FOUND, saved in `experiments/stage3_baseline/` before any Stage 3 change. Truth for Q14-Q20 eye-verified at full resolution: Q15 sign on pole (V1), Q17 light handbag beside seated person in light top (V1 58s), Q19 sunglasses customer at snack table (V4 ~50-52s) are present; Q14 cyclist-in-gym, Q16 yellow bus (bus is white), Q18 yellow helmet, Q20 red bicycle by pink bench are absent near-matches. Q14-Q20 are no longer held out after review; the set below was later relabelled a rewording test (mostly rewordings of public queries), not a held-out fresh set.

## Refined rejection (after external review)

Changes: threshold reset by the rule "keep every genuine calibration query" (just below Q12, the lowest genuine calibration score; Q01-Q13 only), subject-deletion test (full query vs context alone), decoy line-up (subject vs suitcase/trolley/person/nothing in the same context), weakest-fact veto, and fact checks over every view within +-1 s of the pick instead of only the winning box. Action/order facts are logged UNVERIFIED in metrics, never vetoed. Leave-one-source-query-out genuine scores are published in `stage3_calibration.json`: they fall to -3.70 (Q05), so keeping every LOO genuine score would reject only 1/13 synthetic absents -- the fit is small-sample unstable and that cost is shown in the trade-off curve there. At the chosen threshold calibration is 13/13 genuine kept, 6/13 synthetic absents rejected (balanced 73%); the old threshold was 10/13 + 11/13 (81% balanced on calibration) but lost genuine Q17/Q19. Genuine recall was prioritised explicitly.

| Query | Truth | Pick | Final | Rejection score | Weakest fact |
|---|---|---|---|---|---|
| Q01-Q13 | present (calibration) | as Stage 2 | all FOUND | -1.22 to 5.13 | -0.0145 to 0.062 |
| Q14 | absent | V3 38.0s | NOT_FOUND | -1.41 | 0.025 |
| Q15 | present | V1 39.5s | FOUND | 0.13 | -0.001 |
| Q16 | absent | V2 20.0s | NOT_FOUND | -2.61 | 0.034 |
| Q17 | present | V1 58.0s | FOUND | -0.19 | -0.006 |
| Q18 | absent | V4 12.0s | NOT_FOUND (vetoed) | -2.84 | -0.024 |
| Q19 | present | V4 50.5s | FOUND | -0.95 | 0.005 |
| Q20 | absent | V1 33.5s | FOUND (false) | 0.87 | -0.007 |

All 20: **16/16 genuine kept, 3/4 absent rejected, 19/20 decisions, balanced average 87.5%** (always-FOUND: 16/20, balanced 50%). Q20 remains false: its weakest fact (-0.007, deletion) overlaps genuine Q08 (-0.014), Q15 (-0.001) and Q17 (-0.006), so no veto threshold separates it without losing genuine matches. The line-up margin for Q20 is ~0.000: the bicycle adds essentially nothing over decoys, but genuine small objects score the same.

## Fresh queries, run once

`queries_fresh20.json` (10 present, 10 absent; labels in `fresh_labels.json`, authored before the run, never used for fitting): **8/10 genuine kept (F07 vetoed, F10 below threshold), 7/10 absent rejected (F13 red bicycle, F17 elephant, F20 dog false FOUND), balanced 75%** vs 50% always-FOUND. Results in `experiments/fresh/`. **Relabelled post-submit:** F01-F14 reword public queries (F03 identical to Q03 after cleaning), F15/F16 match synthetic calibration negatives, only F17-F20 are new (2/4). This is a wording-robustness test, not a generalisation estimate.
