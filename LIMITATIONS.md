# Limitations / failure taxonomy

| Class | Example | Cause | Status |
|---|---|---|---|
| Scene-texture leak | Q20 red bicycle by pink bench; elephant, dog, red bicycle false `FOUND` in rewording set | CLIP bag-of-features: context noun dominates, subject absent; weakest-fact overlaps genuine small objects | Disclosed, not tuned away; next: background-residual embedding / larger noun line-up, tested on new examples |
| Wording fragility | F07/F10 rejected though Q08/Q15 pass; "looking after" once parsed as order | Hand-written parse/contrast rules | Rules fixed where found; rewording consistency is the metric |
| Tiny / occluded object | Q04/Q06/Q07 winning box misses evidence; Q13 1 s early | Object below CLIP patch scale even after 2x3 tiling; box is winning view region, not a detection | Fact checks search ±1 s views; never treat box as detection |
| Ambiguous temporal anchor | Q24 light-blue arrival unresolved; impossible orders 1/3 | Flat anchor contrast curve; order window satisfiable by scene texture | No cutoff invented; fallback logged in metrics |
| Direction | Left/right vetoes only on a clear opposite centroid track; never boosts ranking | Single-frame CLIP has no motion; centroid track is crude | Diagnostic + clear-opposite veto only |
| Calibration | Rejection threshold from Q01-Q13 + synthetic swaps; LOO genuine scores fall to -3.70 | Small sample, zoom-score calibration | Keep-genuine rule, trade-off curve published |
| Cost | Zoom index 822.7 s / 480 frames CPU; search verification ~8-10x baseline before caching | 5,261 views embedded; per-query verification prompts | Thread cap + prompt cache: warm ~4.1x, cache-cold ~1.6x; split indexing rejected (accuracy) |
| Sampling | 2 fps can miss brief events | Fixed sampling | Next: coarse-to-fine local resampling around candidates |
| Tests | 33/33 synthetic, no footage in repo | Logic tests, not video-level reliability | Needs blind unseen-video run (see UNSEEN.md) |

Scores are ranking scores (fused z / raw cosine), never probabilities.
`NOT_FOUND` means evidence was insufficient under the rejection rule,
not proof of absence. Action/order facts that still frames cannot
verify are logged `UNVERIFIED`, not silently passed.
