# Stage 1 notes (real runs, 30 Dec 2026)

Videos identified by inspecting frames: V1 = indoor waiting area / people on
benches, V2 = parking lot. Both 60 s, 1920×1080, 30 fps. Clips in
`videos/V1.mp4` / `videos/V2.mp4` (git-ignored, not committed).
SHA-256: V1 `126d5e25…66e4`, V2 `4b485d12…5843` (full hashes in
`index/config.json`).

## Refinement after external review (same day)
Review flagged: probable HF centre-crop discarding ~44% of frame width;
Q05 ablation changed two variables; silent open_clip fallback; unpinned
versions; smoothing argued not measured; contact sheet didn't mark the
known miss and wrapped mid-word. All addressed and measured
(`experiments/compare_preprocess.py`, results in
`experiments/preprocess_comparison.json`):

- **Preprocessing:** centre 4/5 (58.2 s), letterbox **5/5** (46.9 s),
  tiles 4/5 (119.9 s, embeddings 1.37 MB vs 0.46 MB). Default is now
  letterbox. Tiles score higher on small objects (Q04 0.2826 vs 0.2339,
  Q03 margin 0.0115 vs 0.0004) — kept as `--preprocess tiles` for Stage 2.
- **Q05 exact ablation:** centre A(full) 20.5✗ B(minus clause only)
  V1 23.5✗ C(B+parking lot) 56.0✓ D 56.5✓; letterbox all rows 51–51.5✓;
  tiles A 21.0✗ B/C/D 56.5✓. Negation attraction is real under tiles; my
  original "index/sampling are fine" was too strong and the B row actually
  fails under centre. (A later claim that the centre crop hid the Q05
  pedestrian was itself wrong — see second-review correction below.)
- **Smoothing:** letterbox on 5/5 vs off 4/5 (Q03 spike); centre/tiles
  same count either way. Kept on, `--no-smoothing` available.
- **Backends explicit:** default Transformers CLIP only; open_clip and
  colour fallback only via explicit `--backend`; search errors on
  backend/model mismatch with index config (tested).
- **Pinned:** requirements.txt exact versions (Python 3.12.3, torch
  2.16.0 (plain PyPI pin; installed wheel reports +cpu), transformers 4.57.6, numpy 2.6.0, Pillow 13.0.0,
  opencv-python 5.1.0.95); model revision
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; config.json records versions,
  templates, kernel, preprocessing, video SHA-256/dims/fps.
- **Timestamps:** CAP_PROP_POS_MSEC vs frame_index/fps max diff 0.0 s on
  both clips. Decode now grab()-skips non-sampled frames; text prompts
  batched; index size split embeddings 457,790 B / thumbnails 3,443,930 B.
- **Contact sheet:** word-boundary wrapping, 4-decimal scores matching
  answers.json, `--known-miss` red marking (centre sheet saved at
  `experiments/centre_contact_sheet_known_miss.svg` (embedded copy of the generated JPG)).
- **Temporal mode (switchable, off by default):** `--temporal-mode order`
  parses after/before, anchor sustained-interval hysteresis, ranks target
  after cutoff. Tiles Q05 21.0✗ → 56.5✓ (cutoff 22.5 s, bus only — bicycle
  anchor missed, so ordering not proven); letterbox Q05 unchanged 51.0✓.
  Submitted answers are temporal-off baseline.
- **FOUND:** still uncalibrated; centre wrong Q05 0.2588 > correct Q04
  0.2443, so no global threshold separates them. Stage 3 problem.

## Final picks (letterbox, smoothing on, temporal off) — all verified by eye
- Q01 V1 t=46.5 s, 0.3090 — rows of benches, people seated. OK.
- Q02 V2 t=19.0 s, 0.3611 — large white bus foreground. OK.
- Q03 V2 t=31.0 s, 0.3032 — cyclist left foreground beside parked cars.
  Weaker evidence for "between parked cars" than centre pick t=35.0 s
  (cyclist clearly between parked rows); margin only 0.0004. Fragile;
  not retuned.
- Q04 V1 t=10.0 s, 0.2339 — person on pink bench near window. OK.
- Q05 V2 t=51.0 s, 0.2842 — pedestrian crossing foreground, bus/bicycle
  gone **from the foreground** (bus still visible far-right background).
  Margin 0.0005; "walking left" not verifiable from a still.

## Numbers (final run)
Model openai/clip-vit-base-patch32 @3d74acf9, CPU, 240 frames,
index 3,925,557 B, indexing 46.0 s, warm latency 0.3953 s median of 3
runs [0.399, 0.3934, 0.3953] / 5 queries. Indexing median of 3:
centre 50.324 s, letterbox 45.982 s (experiments/indexing_median.json) —
letterbox was faster in these runs, but both feed CLIP 224×224, so no
smaller-input explanation is claimed.
Centre mode reproduces original answers exactly (regression check).
Tests: see Stage 2 refinement (17/17).

## Second-review corrections (same day)
- Q05 crop story retracted: pedestrian at t=51.0 s is ~51% across the
  frame, inside the centre crop's 22–78% band; centre rows C/D find the
  pedestrian. Letterbox changed the pick, reason unproven (scale/padding/
  context move near-tied scores; margin 0.0005).
- "Bus gone" = gone from foreground only; bus visible far-right background
  at t=51.0 s. Stage 4 "gone" must be region-aware.
- Q03 letterbox frame (31.0 s) weaker than centre frame (35.0 s); noted,
  not retuned.
- Install: torch pin is plain `torch==2.16.0` (a `+cpu` suffix is not on
  default PyPI). pytest pinned in `requirements-dev.txt`; documented test
  command verified (17/17 after Stage 2 refinement).
- Model load: `snapshot_download` of the pinned revision (8 files), then
  `local_files_only=True, use_safetensors=False`; Xet transfer disabled
  (failed through a proxy in testing). Cached-snapshot load + embed exits
  cleanly in ~6 s. From-scratch re-download test was network-throttled
  (327 MB of ~605 MB in 5 min) and timed out — bandwidth, not exit hang.
- Timing claims: `grab()` still decodes under FFmpeg (skips colour
  conversion/copy); letterbox and centre both feed CLIP 224×224, so no
  "smaller input" speed claim. Warm latency is now median of 3 runs,
  recorded with all runs in metrics.json; README metrics table is
  generated from metrics.json (experiments/update_readme_metrics.py).
  Indexing centre vs letterbox compared as median of 3 runs
  (experiments/indexing_median.json).

## Run notes
- Real CLIP backend, not colour fallback.
- First online run hung on exit in HF safetensors auto-conversion thread
  after printing complete output; superseded by the explicit local
  snapshot load above.

## Stage 2 (30 Dec 2026): V3 gym, V4 locker corridor, Q06-Q13
- Videos by frames: ea/...=V3 basketball gym, 9c/...=V4 locker corridor,
  both 60s. Copied to videos/V3.mp4, V4.mp4 (git-ignored).
- Frozen letterbox baseline first (experiments/stage2_baseline/):
  Q01-Q05 unchanged; Q06-Q10 correct; Q11 V1 4.5 WRONG, Q12 V3 6.5
  WRONG (centre court), Q13 V1 36.5 WRONG. 10/13. Indexing 94.5s, 7.35MB.
- Miss cause: Q11/Q13 people ~100-150px tall; letterbox details <1 CLIP
  patch; V1 scene similarity wins. Prediction recorded in README.
- Zoom: full + 2x3 grid (670px tiles) + <=4 motion crops (colour
  absdiff vs median background; grey diff missed red-on-grey in tests,
  hence colour). 5,261 views, indexing 822.7s (embed 730s), index
  17.1MB, warm search ~1.53s/13q median.
- Fusion measured: fixed w=0.55 kept Q11/Q13 wrong; w=0.90 broke Q05;
  MAD z inflated Q07 to 6.4. Final: mean/std z per kind, query-adaptive
  w (0.90 colour/attribute detail, 0.55 scene/large). Heuristic tuned
  on these queries; may not generalise.
- Result 11/13 + Q11/Q13 partial (right person/video, wrong action
  moment: bending ~28-34s vs pick 57.5s; getting up ~10-12s vs 51s).
  Global motion-change bonus tried offline, rejected (hijacked queries).
- Winning box = view region, not object box; Q06/Q07 boxes miss object.
- Tests 14/14 at that point. Baseline rerun for top-5: answers identical.
- Box caveats (review): Q04 box has bench not person; Q10 box cuts the
  person; Q11 box is chair+dark coat, "right person" unsupported; Q09/Q11
  identical motion box = parked object vs median background, not motion.
  Strict gain was 1 query (Q12) for 8.7x indexing; letterbox restored as
  default, zoom/split are experiments.
- Ablation (fixed weight, reused index): no fixed weight beats baseline
  strict-correct (10); adaptive colour rule 11 -- fitted to tuning queries.
- Erase test: empty-room paste drops cosine only 0.009-0.060 (Q13 -0.004);
  blur drops 0.09-0.19. Scene texture carries the score.
- Transition scoring (--transition-mode auto): Q11 57.5->V4 30.5,
  Q13 51.0->V4 9.0, Q12 54.0->54.5, rest unchanged; reversed control
  peaks V4 48.5. General verb table, no per-query tuning.
- Split mode: changed-tile + motion-dedup embedding reuse; profile:
  2 threads/batch32 fastest 63.5ms/view, PIL tile resize 6.7ms vs
  cv2.INTER_AREA 3.7ms. Tests 17/17.
- Split real run: 1,352 embedded/5,261 logical, 269.0s, 9.7MB, but
  regressed (Q05 bus frame, Q10/Q12 wrong moments, Q11 partial). Stale
  reused embeddings + duplicated-z distortion. Negative result; not used
  for submitted answers (zoom + transition auto, 13/13 tuning queries).
- Grok review (30 Dec 2026, external review of Stage 2 pack): solid =
  honest measurement (frozen baseline, ablation, erase test, split
  regression), fusion > crops (no fixed weight beats 10/13 strict;
  adaptive colour rule buys the extra query, fitted to these 13),
  transition scoring as cleanest Stage 2 contribution, split as
  documented negative result, letterbox correctly remaining default.
  Weak, prioritised: (1) scene texture dominates score (erase drops
  only 0.009-0.060) -> negative queries will fail, highest Stage 3
  priority; (2) action timing patched for a handful of verbs only,
  no motion model -> Stage 4 wall on walking-left / after-gone /
  overlapping events; (3) colour rule + verb table tuned on the 13,
  re-measure on held-out queries; (4) box quality poor (Q06/Q07 miss,
  Q10 cuts person, Q11 chair+coat) -- right video/moment, not right
  evidence region; (5) margins tiny, FOUND uncalibrated.
  Stage 3 direction: promote erase residual
  cos(q,crop)-cos(q,empty-room paste) from median background into an
  inspectable per-pick rejection feature, add explicit negative
  queries, measure false-positive rate; no per-video/per-query
  hard-coded thresholds. Stage 4 direction: extend transition curves
  with order templates, region-aware "gone from foreground", cheap
  centroid track on existing motion crops for direction; keep
  temporal/transition modes explicit off-by-default switches.

## Stage 3 (30 Dec 2026)
- Baseline (Stage 2 system, Q01-Q20, always FOUND) saved in
  experiments/stage3_baseline/ before changes. Truth eye-verified:
  present Q15 sign, Q17 handbag, Q19 sunglasses customer; absent
  Q14 cyclist-gym, Q16 yellow bus, Q18 yellow helmet, Q20 red bicycle.
- Rejection (--rejection-mode auto, off default): contrast swap,
  blur/empty-room erase from index thumbnails, empty-scene diff,
  subject/context joint z, raw cosine, margin, peak, duration;
  sign-constrained logistic, calibrated ONLY on Q01-Q13 present +
  synthetic detail-swapped absents (stage3_calibration.py).
  Calibration 10/13 kept, 11/13 synthetic rejected.
- Held-out Q14-Q20: Q14/Q16/Q18 NOT_FOUND correct, Q15 kept,
  Q17/Q19 genuine lost, Q20 false FOUND. All 20: 11/16 genuine,
  3/4 absent rejected (stage3_comparison.md). Trade-off disclosed.
- OWL-ViT verifier tried, rejected: genuine small-object scores
  overlap absent; subject extraction fails for "a person ... helmet".
- Cost: warm search ~43s/20 queries CPU vs ~4.5s baseline.

- Refined after Claude review: threshold = keep every genuine
  calibration query (-1.233, below Q12); LOO genuine scores to -3.70
  published with trade-off curve (keeping every LOO genuine rejects
  only 1/13 synthetic). Subject deletion + decoy line-up
  (suitcase/trolley/person/nothing) + weakest-fact veto (-0.019),
  fact checks over all views within +-1s, action/order UNVERIFIED.
  All 20: 16/16 genuine, 3/4 absent, 19/20, balanced 87.5%; Q20
  still false (weakest -0.007 overlaps genuine Q08/Q15/Q17).
  Fresh 20 run once: 8/10 genuine, 7/10 absent, balanced 75%.
  Cost ~35s/20 queries (~8-10x baseline, not 50x). Tests 20/20.
- Grok review (30 Dec 2026, external review of Stage 3 pack): solid =
  multi-feature inspectable rejection, explicit conservative calibration
  rule with LOO/trade-off published, fact checks over evidence region
  not just winning box, OWL-ViT discarded with measured reason, honest
  cost. Fresh 75% balanced is the generalisation number; 19/20 secondary.
  Weak: scene texture only partially mitigated (Q20 + fresh F13/F17/F20
  false FOUND, weakest-fact inside genuine band), small-sample
  calibration, search cost, box quality only indirectly improved.
  Stage 4 direction: region-aware "gone"/order on existing curves +
  residual, cheap centroid track on motion crops for direction,
  per-video empty reference normalised by view kind, cheaper rejection
  pass near threshold, held-out temporal suite authored before run.

## Stage 4 (30 Dec 2026)
- Baseline Stage 3 system on all 24 saved experiments/stage4_baseline/
  (Q21 V2 51.5, Q22 V2 20.5, Q23 V4 30.5 WRONG anchor moment,
  Q24 V3 54.5). Final: Q23 V4 57.5, others unchanged, Q01-Q20 picks
  unchanged. Eye-verified full-res.
- Temporal: suffix/prefix parse, gone/appears/present, foreground
  region-aware gone (bus run 14-21.5, bicycle 30.5-34.5 in fg views),
  contrast anchor curves, same-video joint choice, unresolved anchor
  (Q24 light-blue prom 0.32, peak 10.5s, no cutoff invented).
  Transition verbs from target only; verify target not anchor/full.
- Direction: motion-crop centroids jump, optical flow wrong sign at
  Q24; median-diff centroid track diagnostic only (Q05 dx -0.52,
  Q24 -0.34, Q03 control rightward).
- Optimisation bottleneck repeated search: torch threads 4->2
  (text8 0.87->0.43s) + exact-prompt/index/thumb caches, verification
  images never cached. Benchmark identical protocol subprocesses:
  median 1.984->0.487s, p95 2.811->0.590s, passes ~48.9->~11.8s,
  cache-cold final 30.2s, cold 11.09 vs 15.90s (worse, disclosed).
  Index 480 frames, 5261 views, 822.7s, 17,094,354 bytes.
- Defaults now zoom/order/auto/auto; same two commands. Tests 24/24.
  REPORT.md is the two-page submission report.

## Post-submit code review (30 Dec 2026)
- Fresh set relabelled rewording test (see REPORT.md); only F17-F20
  new, 2/4. Unseen-video estimate still outstanding (new footage,
  blind queries).
- Bugs fixed with regression tests: empty-transition crash +
  per-query isolation, weak late anchor run (70% peak rule),
  four-pass search -> --benchmark, unreadable-video skip + rollback,
  strict JSON, contact-sheet NOT_FOUND marking + SVG size, wording
  rules (looking after / walks left / traffic light / grey-navy).
  Direction is diagnostic plus clear-opposite veto, not diagnostic
  only. Tests 33/33.
