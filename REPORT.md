# Stage 4 report — event order + repeated search

Same two commands, now with the measured configuration as default
(zoom index, temporal order, transition, rejection; each switchable
off for ablation):

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries_all24.json --out answers.json
```

Original MP4s stay outside the repository (`videos/`, `index/`
git-ignored). New queries need no source edits: order/direction
handling is parsed from query text, with no per-query or per-video
constants.

## Headline: rewording test, honestly labelled

Post-submit code review relabelled this set: it is a **rewording
test, not fresh queries**. F01-F14 reword public queries (F03 is
identical to Q03 after cleaning), F15 matches a synthetic
calibration negative and F16 is a close variant; only F17-F20 are
new subjects, and they score 2/4. On the full 20 (10 present, 10
absent, run once): **8/10 present kept, 7/10 absent rejected, 75%
balanced**. The 8 kept picks are also the right moment, not just
`FOUND`. What it actually shows is wording fragility: Q08 and Q15
pass, but their rewordings F07 (drink dispensers) and F10 (sign)
are rejected. False `FOUND`: red bicycle, elephant, dog — all
"right place, missing object". Public Q01-Q24 below were developed
against: **±2 s tolerance 20/20 present + 3/4 absent = 23/24;
strict 19/20 + 3/4 = 22/24** (Q13 at 9.0 s is 1 s before the
10-12 s getting-up window). Neither number estimates unseen-video
performance; that needs new footage with queries written blind.
Zoom vs letterbox on the rewording set, same search defaults: zoom
75% balanced, letterbox 4/10 present kept + 7/10 absent rejected =
55% (caveat: rejection thresholds were calibrated on zoom fused-z
scores, handicapping letterbox cosines; `experiments/fresh_letterbox/`).

## Event order

Parser handles suffix ("X after/before Y"), prefix ("After Y, show
X"), anchor events *gone* / *appears* (incl. "has arrived") /
*present* (a plain event interval), and a *foreground* region.
Anchor presence is a contrast curve — anchor minus its detail-swapped
twin (cyclist−pedestrian, bus−truck), identity+transition z for
action anchors (bending), and for foreground "gone" the max raw
cosine over foreground views only, so a bus still visible in the
background does not count as present. The strongest run of the curve
gives first/last sighting. Both events must be in one video: the
video maximising full-query peak + anchor prominence is chosen, and
the target is ranked only at times in that video satisfying the
order. An anchor curve with prominence below a generic threshold
(0.5 fused-z, 0.02 raw region) is **unresolved**: no cutoff is
invented, the fallback and reason are logged in `metrics.json`.
Transition verbs are read from the target only, and temporal picks
are verified against the target text/curve, not the anchor words.
Direction ("walking left") gets a centroid track of
|frame − median thumbnail| inside the winning box over ±2 s, logged
per pick; it is not a ranking term, but a clear opposite track
(|dx| > 0.15) vetoes the pick.

Results (eye-verified at full resolution; baseline = Stage 3 system
on all 24, preserved in `experiments/stage4_baseline/`):

| Query | Baseline | Final | Evidence |
|---|---|---|---|
| Q05 pedestrian after bus+bicycle gone | V2 51.5 s | V2 51.5 s | Foreground anchor runs bus 14–21.5 s, bicycle 30.5–34.5 s; direction dx −0.52 (left) |
| Q21 dark pedestrian left of red SUV | V2 51.5 s | V2 51.5 s | Pedestrian left of red SUV on driveway |
| Q22 bus before cyclist appears | V2 20.5 s | V2 20.5 s | Bus occluding orange lift; cyclist anchor run starts 30.5 s (cyclist visible from ~28 s, so cutoff is late but excludes the cyclist peak) |
| Q23 upright after bending over bag | V4 30.5 s ✗ | **V4 57.5 s ✓** | Anchor run 30–31 s; customer upright, bag on shoulder, at snack table |
| Q24 dark person walking left after light-blue arrival | V3 54.5 s | V3 54.5 s | Anchor **unresolved** (prominence 0.32, flat curve — no cutoff invented); same-video V3 fallback; direction dx −0.34 (left); light-blue person at drinks table in frame |

Q01-Q20 picks are unchanged from baseline (only temporal-query
scores changed). Overall: 20 present, 4 absent — 23/24 at ±2 s,
22/24 strict, Q20 still a false `FOUND` (below). Only Q23 shows
ordering changing a pick; Q24 is right through the unresolved-anchor
fallback, stated plainly. Anchor edges use hysteresis (core above
high threshold, extended to a looser one) + 1 s guard, first run
for before-appears, last run for after-gone: cyclist run is now
28.0-35.5 s (seen ~28 s to at least 35 s; was 30.5-34.5 s), bus
foreground run 13.5-22.5 s; bending run stays 30-31 s (curve is
sharp; guard still keeps the target out of the bend). First/last
runs must peak at >=70% of the strongest run (post-submit fix: a
weak cyclist blip at 55-58.5 s previously counted as the last
sighting). Impossible orders (`experiments/impossible/`, rerun
after that fix): pedestrian walking *right* after bus/bicycle gone
-> `NOT_FOUND` (clear opposite direction track vetoes); cyclist
before the bus appears -> false `FOUND` at V2 10.5 s, and bus after
cyclist gone -> false `FOUND` at V2 57.5 s (the order window is now
correctly satisfiable, but no bus crosses the lift then; rejection
passed scene texture). It was previously `NOT_FOUND` only by luck,
via the weak late run — so impossible orders are **1/3**, disclosed.
The same fix means a valid "pedestrian after the cyclist is gone"
is no longer wrongly rejected. A
synthetic reverse-time test (flipped curve swaps before/after
allowed sets) is in the test suite.

## Optimisation: repeated-search embedding

Bottleneck: every query re-embeds verification sub-prompts (contrast
swaps, decoys, poses, anchors) and verification images with CLIP.
Measured cause: thread oversubscription — 8 text prompts took
0.87 s median at the default 4 torch threads vs 0.43 s at 2 on this
CPU; 12 images 1.60 s vs 1.18 s. Improvement: cap torch threads at
2 (`AI2SEE_THREADS` overrides) and cache exact prompt embeddings,
the loaded index and median thumbnails in-process. Verification
images are re-embedded every query, every pass; nothing is cached
across processes. Trade-off: on a many-core machine the thread cap
may underuse the CPU (hence the override); cached prompts are exact
strings, so evidence quality is unchanged — answers differ from
baseline only where temporal logic changed them.

Benchmark (`experiments/benchmark_stage4.py`, results in
`experiments/stage4_benchmark.json`): identical protocol for both
systems in fresh subprocesses — same CPU device, same zoom index,
same 24 queries, same resolution. Cold start = import + backend +
index load + first answer. Warm = 1 warm-up pass + 3 timed passes,
individual queries timed including feature extraction and
verification, GPU synchronised before timing reads (CPU here).

| | Baseline (Stage 3) | Final (Stage 4) |
|---|---|---|
| Cold start | 11.09 s | 15.90 s |
| Warm pass totals (24 q) | 46.9 / 50.0 / 48.9 s | 11.8 / 12.5 / 11.6 s |
| Per-query median / p95 | 1.984 s / 2.811 s | **0.487 s / 0.590 s** |
| Cache-cold pass (final only) | — | 30.2 s total, 1.26 s median |

Two numbers, because warm passes repeat the same 24 queries and
every prompt is cached: **repeated queries ~4.1x** (1.984 -> 0.487 s
median); **new queries ~1.6x** (cache-cold median 1.984 -> 1.26 s).
A 2x2 check (threads 2/4 x cache on/off, first 8 queries, caches
cleared per query when off; `experiments/stage4_benchmark_2x2.json`)
separates the effects: median 1.255 s (2t, cache on), 1.414 s (2t,
off), 1.607 s (4t, on), 1.658 s (4t, off) — thread cap helps with
or without cache; cache helps at either thread count. The cap is
fixed at 2 with `AI2SEE_THREADS` override, not auto-tuned per
machine (disclosed limitation).
Cold start is worse (model load dominates and varies; no cold claim
is made). Index: 480 frames (4 videos × 120 at 2 fps), 5,261 views,
built in 822.7 s, 17,094,354 bytes on disk (17,095,988 recorded in
config incl. config itself). The submitted `metrics.json` records
the same warm protocol for the final run (median pass 11.42 s,
per-query median 0.477 s, p95 0.557 s, cold first pass 30.42 s).

## Failure analyses

1. **Q23, baseline V4 t=30.5 s.** The pick is the bending moment
   itself — exactly the anchor event the query says to go *after*.
   Cause: single-frame CLIP has no order, and transition scoring
   read the verb "bending" from the anchor clause, boosting the
   wrong moment. Fix: parse target/anchor, read transition verbs
   from the target only, rank the target after the anchor run
   (30–31 s) in the same video → V4 57.5 s. A first version then
   falsely rejected this pick (rejection verified the full query,
   whose bending words are absent when upright); verifying the
   target event fixed that without touching calibrated thresholds.
2. **Q20, V1 t=33.5 s, false `FOUND`** (red bicycle beside pink
   bench; no bicycle exists). Weakest fact −0.007 overlaps genuine
   Q08/Q15/Q17, so the Stage 3 veto cannot separate it without
   rejecting genuine queries. Scene texture (pink bench, waiting
   room) carries the score. Unfixed, disclosed: rejection remains
   recall-first. Q24's flat light-blue anchor curve is the same
   phenomenon in temporal form and is handled by declaring the
   anchor unresolved rather than fabricating an arrival time.

## AI log — suggestions accepted, changed, rejected

- **Accepted:** cap torch threads at 2 + cache exact sub-prompts.
  Evidence: thread/batch profile above; benchmark 4.1× warm median,
  1.6× cache-cold, answers unchanged except temporal fixes.
- **Changed:** direction from motion-crop centroids / optical flow
  → median-background diff-centroid track (diagnostic; only a clear
  opposite track vetoes, never a ranking term).
  Evidence: motion-crop centres jump between parked objects;
  thumbnail optical flow at Q24 pointed right (+4.0 px median) for a
  leftward walker; diff-centroid tracks moved left for Q05/Q24 and
  right for the Q03 cyclist control.
- **Rejected:** reusing stale embeddings for unchanged tiles
  (Stage 2 `split`) as the indexing optimisation, and inventing a
  cutoff for Q24's anchor. Evidence: split regressed accuracy
  (Q05/Q10/Q12 wrong) despite 3× faster indexing; Q24 anchor
  prominence 0.32 with peak at 10.5 s would have produced a
  confident, wrong arrival time.

Tests: 33/33 synthetic (`python -m pytest -q`), including temporal
parsing (prefix/before/appears/gone/foreground), same-video and
unresolved-anchor masks, direction centroid track, and prompt
cache. Only Python + PyTorch + OpenCV + Transformers; no TensorRT,
Jetson, DeepStream or ROS.
