# Unseen-video readiness

What is known: public Q01-Q24 were developed against (23/24 at ±2 s,
22/24 strict). The 20-query set once called "fresh" is a **rewording
test** (75% balanced; F01-F14 reword public queries, only F17-F20 are
new subjects, 2/4). Neither estimates performance on new footage.

## What should transfer unchanged
- Indexing is per-video and derived from the footage itself: 2 fps
  sampling, letterbox + 2x3 grid + motion crops vs that video's median
  background, per-kind z-fusion. No per-video or per-query constants,
  no retraining, same two commands.
- Rejection features (contrast swap, erase/empty-scene residual,
  subject deletion, decoy line-up, weakest-fact veto) and temporal
  logic (target/anchor parse, contrast anchor curves, hysteresis
  edges, unresolved-anchor fallback) are computed from the index.

## What will break first on new cameras
1. **Scene-texture false `FOUND`** — right place, missing object
   (Q20 red bicycle; elephant/dog in the rewording set). CLIP matches
   context; weakest-fact scores overlap genuine small objects.
2. **Median background** — moving camera, lighting drift, or a scene
   that is never empty corrupts motion crops and erase residuals.
3. **Scale** — objects far smaller than ~1 CLIP patch after tiling,
   heavy occlusion, low light, motion blur.
4. **Threshold shift** — rejection was calibrated on zoom fused-z
   scores from 4 videos; different resolution/crowd density shifts
   score distributions (letterbox scored 55% under zoom calibration).
5. **Anchor prominence** — subtle/occluded anchors go unresolved
   (Q24) and fall back to unordered search, logged, not invented.
6. **Indexing cost** — zoom indexing was 822.7 s for 480 frames on
   this CPU; letterbox is ~9x faster at lower small-object recall.

## Adaptation procedure (no code edits)
1. Index the new videos with the same command; check
   `config.json` for skipped/unreadable videos.
2. Run queries; inspect `EVIDENCE_LEDGER.md`/`metrics.json` per pick
   (margin, weakest fact, rejection score vs threshold, anchor
   resolved/unresolved) before trusting `FOUND`.
3. If labelled examples exist, recalibrate **only** the rejection
   threshold on a small held-out set, keeping the keep-genuine rule,
   and republish the trade-off curve. Do not tune on the test set.
4. Report present recall, absent rejection and balanced accuracy
   separately, per video, with sample size.

## The honest next experiment
Two fixed-camera 60 s clips the system has never seen, 20 queries
written blind (half absent, incl. missing-subject-in-familiar-scene
and impossible orders), freeze code, run once, publish whatever
comes out. That number, not 23/24, is the generalisation claim.
