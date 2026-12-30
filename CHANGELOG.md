# Changelog

## Stage 1 — Semantic video retrieval baseline
- `main.py index` / `main.py search` CLI exactly as specified in the brief.
- 2 fps sampling, CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) image embeddings,
  saved index (`index.npz` + `metadata.json` + thumbnails + `config.json`) so a
  second process can query without re-indexing.
- Query cleaning (drop leading "Find/Show"), 3-template prompt ensembling,
  cosine ranking with 0.25/0.5/0.25 temporal smoothing within each video.
- Contact sheet (`contact_sheet.jpg`) and `metrics.json` written next to answers.
- Synthetic pytest suite (no footage / weights / network needed).
- Colour-histogram fallback backend for smoke tests only, loudly labelled;
  never used for submitted answers when CLIP is installed.
- Real Stage 1 run recorded: 240 frames, CPU, 66.8 s indexing, 0.584 s warm
  latency for 5 queries; Q01–Q04 verified on the contact sheet, Q05 temporal
  failure analysed with a query-text ablation (see README/NOTES).

## Stage 1 refinement — preprocessing measured, explicit backends
- `--preprocess centre|letterbox|tiles`: stock HF centre-crop discards ~44%
  of 16:9 width. Measured on Q01–Q05: centre 4/5, letterbox 5/5 (46.9 s),
  tiles 4/5 (119.9 s, higher small-object scores). Default now letterbox;
  comparison script + results in `experiments/`.
- Q05 ablation redone one-variable-at-a-time; original two-variable version
  retracted in README. Centre crop identified as biggest Q05 cause.
- Smoothing on/off measured (letterbox 5/5 vs 4/5); `--no-smoothing` added.
- Backends explicit: no silent open_clip/fallback substitution; search
  refuses backend/model mismatch with index config.
- Pinned requirements, model revision, video SHA-256 and full config
  (templates, kernel, versions) recorded in `index/config.json`.
- Contact sheet: word-boundary wrap, consistent 4-decimal scores,
  `--known-miss` marking. Margins to separated runner-up in metrics.
- `--temporal-mode order` switchable experiment (off by default): anchor
  sustained-interval cutoff + target ranking; fixes tiles Q05, leaves
  letterbox Q05 unchanged. Baseline answers remain temporal-off.
- Final answers (letterbox): Q01 V1 46.5, Q02 V2 19.0, Q03 V2 31.0,
  Q04 V1 10.0, Q05 V2 51.0 — 5/5 verified on contact sheet.

## Stage 1 second-review corrections
- Retracted the Q05 centre-crop explanation: the pedestrian at V2 t=51.0 s
  is inside the kept centre band and centre ablation rows C/D find them;
  why letterbox changed the pick is unproven. "Bus gone" corrected to
  "gone from the foreground" (bus visible far-right background).
- Q03 letterbox pick (31.0 s) documented as weaker evidence than the
  centre pick (35.0 s); not retuned.
- Install fixed: plain `torch==2.16.0` pin (no `+cpu` suffix, absent from
  default PyPI); `requirements-dev.txt` pins pytest for the documented
  test command (10/10 verified).
- Model load: explicit `snapshot_download` of pinned revision, then
  local-only load (`use_safetensors=False`, Xet disabled) to avoid the
  first-run exit hang; cached load verified clean, from-scratch download
  test was network-throttled.
- Timing honesty: `grab()` still decodes under FFmpeg; letterbox/centre
  both feed CLIP 224×224 (no smaller-input claim); warm latency and
  indexing reported as medians of 3 runs; README metrics table generated
  from metrics.json. Answers unchanged after rerun.

## Stage 2 — small objects and interactions
- Frozen letterbox baseline on V1-V4/Q01-Q13 saved first
  (experiments/stage2_baseline/): 10/13, Q11/Q12/Q13 wrong, Q01-Q05
  unchanged.
- New `--preprocess zoom` (default): letterbox full frame + 2x3 grid
  tiles (real zoom, 670px on 1080p) + up to 4 OpenCV motion crops vs
  median background (colour absdiff). Variable views/frame stored in
  views.json; winning view box drawn on contact sheet; top-5 separated
  evidence frames in metrics.
- Query-adaptive per-kind z fusion (w=0.90 colour/attribute detail,
  0.55 scene/large); fixed weights and MAD-z measured and rejected.
- Result: 11/13 correct + Q11/Q13 partial (right person/video, wrong
  action moment), no Q01-Q05 regression. Cost: indexing 822.7s vs
  94.5s, index 17.1MB vs 7.3MB, 5,261 views.
- Comparison with top-5 before/after: experiments/stage2_comparison.*
  (compare_stage2.py). Tests 14/14 incl. fusion-vs-scene-bias test.

## Stage 2 refinement (30 Dec 2026, after review)
- Letterbox restored as default preprocess; zoom/split are experiments
  (strict gain was 1 query for 8.7x indexing on tuning queries).
- Fixed-weight/kinds ablation (`--fusion-weight`, experiments/ablation_stage2.*):
  no fixed weight beats baseline; colour rule isolated as fitted heuristic.
- Erase test + empty-room subtraction per winning box
  (experiments/erase_empty_test.*); raw winning-view cosine in metrics.
- Transition scoring (`--transition-mode auto`): general verb table,
  step/dip curves; Q11/Q13 action moments fixed on tuning queries,
  reversed control peaks elsewhere.
- Split mode (`--preprocess split`): changed-tile + motion-dedup embedding
  reuse; profile in experiments/profile_split.*. Tests 17/17.
- README/NOTES contradictions fixed (default, score meaning, test count);
  box caveats Q04/Q10/Q11 added; Q11 "right person" claim withdrawn.

## Stage 3 -- negative queries (30 Dec 2026)
- queries_all20.json (Q01-Q20); baseline saved experiments/stage3_baseline/.
- --rejection-mode auto: contrast/erase/joint-evidence rejection,
  NOT_FOUND answers, per-pick features in metrics.json, red-marked
  rejected candidates on contact sheet. Calibrated on Q01-Q13 +
  synthetic swaps only; Q14-Q20 held out. Tests 19/19.

- Stage 3 refinement: keep-genuine threshold + LOO trade-off curve,
  subject deletion, decoy line-up, weakest-fact veto, +-1s
  neighbouring-view evidence, UNVERIFIED action facts, fresh-query
  evaluation run once (8/10 genuine, 7/10 absent).

## Stage 4 -- event order + repeated search (30 Dec 2026)
- queries_all24.json (Q01-Q24); baseline saved experiments/stage4_baseline/.
- Temporal order default: prefix/suffix parsing, gone/appears/present
  anchors, region-aware foreground gone, contrast anchor curves,
  same-video constraint, unresolved-anchor fallback with reason logged.
- Direction diff-centroid diagnostic in metrics (not a ranking term).
- Repeated-search optimisation: torch thread cap 2 (AI2SEE_THREADS
  override) + exact-prompt/index/median-thumbnail caches; benchmark
  experiments/benchmark_stage4.py + stage4_benchmark.json (warm median
  1.984->0.487 s/query, p95 2.811->0.590 s, cache-cold pass disclosed).
- Search timing protocol: 1 warm-up + 3 timed passes, individual
  queries, median/p95 + cold first pass in metrics.json.
- Defaults: zoom index, temporal order, transition auto, rejection
  auto (same two commands; all switchable off). REPORT.md added.
  Tests 24/24.

## Stage 4 refinement (Claude review)
- Headline corrected: 23/24 at ±2s, 22/24 strict; fresh 75% balanced leads REPORT.
- Cache-cold 1.6x reported beside warm 4.1x; 2x2 threads/cache benchmark added.
- Letterbox on fresh20: 55% balanced (calibration caveat) vs zoom 75%.
- README = current system only; stage history moved to HISTORY.md.
- Anchor hysteresis edges + 1s guard, first/last run selection, impossible order -> NOT_FOUND, clear opposite direction veto, reverse-time test. Tests 25/25. Q01-Q24 answers unchanged.

## Post-submit code-review fixes (30 Dec 2026)
- "Fresh 20" relabelled a rewording test everywhere (F01-F14 reword
  public queries, F03 identical to Q03, F15/F16 calibration-negative
  variants, only F17-F20 new at 2/4); 75% balanced is wording
  robustness, not unseen-video generalisation.
- Crash fixed: unsatisfiable order + action verb no longer reaches
  np.min on an all -inf array; per-query failures return NOT_FOUND
  without losing other answers.
- Anchor first/last run now requires >=70% of the strongest run's
  prominence (weak late cyclist blip no longer counts as last sighting).
- Search runs one pass by default; 1 warm-up + 3 timed passes moved
  behind --benchmark. Unreadable videos are skipped with a warning
  and recorded in config.json skipped_videos.
- Strict JSON everywhere (non-finite -> null; impossible/metrics.json
  repaired); contact sheet marks every NOT_FOUND (order/direction/
  error, not only rejection); contact_sheet.svg regenerated at true
  image size via write_contact_sheet_svg.
- Wording rules: "looking after" is not event order; walks/walking
  to the left/leftward direction; "traffic light" protected in
  contrast swaps; grey/navy/etc. are detail cues. Dead
  sustained_interval removed. Tests 33/33.
- Impossible-order set rerun after the 70% run fix: 1/3 (I02 bus-
  after-cyclist now false FOUND V2 57.5s; previously NOT_FOUND only
  via the weak late run). Q01-Q24 answers verified identical.

## Post-submit review docs (30 Dec 2026)
- UNSEEN.md (what transfers, what breaks, adaptation, blind-test protocol),
  LIMITATIONS.md (failure taxonomy), EVIDENCE_LEDGER.md +
  experiments/make_evidence_ledger.py (per-query pick/margin/rejection/
  temporal/direction record from metrics.json).
