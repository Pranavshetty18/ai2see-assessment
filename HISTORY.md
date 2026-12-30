# Stage history (Stages 1-3, superseded defaults)

Historical notes; defaults and test counts in this file describe
the stage at the time, not the current system. Current system:
README.md + REPORT.md.

## Stage 2 — small objects and interactions (Q06-Q13, V3 gym + V4 lockers)

Frozen baseline first, before any code change: Stage 1 letterbox code on
all four videos, Q01-Q13 (`experiments/stage2_baseline/`, 480 frames,
94.5 s indexing). Eye-verified: **10/13 correct, 3 wrong** -- Q11 picked
V1 (man walking, no bun/green shoes/bag), Q12 picked V3 centre court
(light-blue person not at the drink table), Q13 picked V1 (snack table
is in V4). Q01-Q05 were unchanged (no regression from adding videos).
Miss inspection: the Q11/Q13 people are ~100-150 px tall in a 1920px
frame; letterboxed to 224px their defining details (green shoes, bun,
blue shirt behind a table) are a few pixels -- under one 32px CLIP patch
-- so scene similarity (benches/chairs/bags in V1) beats the event.
Prediction: real zoom views should move Q11/Q13 to V4 and Q12 to the
drink table, at large indexing cost; action *timing* (bending/getting
up) is not in a still frame and may not improve.

### Improvement: `--preprocess zoom` (experimental; letterbox stays default)

Per sampled frame, ~11 views: letterbox full frame (scene context) +
**2x3 grid tiles** (square, side 62% of frame height = 670px on 1080p,
~2.9x zoom vs letterbox; static small objects: backpack, hydrant,
dispensers, snack packets) + up to **4 motion crops** (colour absdiff
vs the video's median background, OpenCV morphology/contours, padded
square crops; people/actions). Fixed cameras make the median background
an empty-scene estimate; anything present >half the clip is background,
so motion crops deliberately miss static subjects -- the grid covers
those. Views are stored flat (`views.json`: frame, kind, normalised
box); the contact sheet draws the winning view's box in green. That box
is the winning *view region*, not a detected object box. Counterexamples
where the frame is right but the box misses the evidence: Q06/Q07 (tile
does not contain the backpack/hydrant), Q04 (part of the pink bench, not
the seated person), Q10 (top edge cuts through the person, red top mostly
outside), Q11 (mostly a chair with a dark coat -- CLIP may have matched
"black jacket" to the coat, so "right person" for Q11 is **not**
supported by the box). Q09 and Q11 also win with the identical motion
box, which suggests a parked object differing from the median background,
not motion. Right video / right moment / right box are three different
scores; only the first two are claimed here, and the box score is poor.

Fusion is the unconventional part, and it mattered more than the crops:
raw cosines are not comparable across view kinds (tight crops score
higher; max-of-11 inflates), so each kind is z-normalised against its
own distribution for that query, then fused query-adaptively:
`(1-w)*z(full) + w*z(best grid/motion)`, w=0.55 for scene/large queries,
w=0.90 when the query carries a colour/pattern attribute and no
"large" (detail letterboxing destroys). Measured failures that shaped
this: fixed w=0.55 kept the wrong-video Q11/Q13 picks; fixed w=0.90
broke temporal Q05 (cyclist frame); median/MAD z inflated to 6.4 on
static-scene Q07, so mean/std z is used. The colour-cue rule is a
heuristic tuned on these 13 queries -- stated plainly, it may not
generalise; it is one small function (`zoom_weight_for_query`) to ablate.

### Stage 2 results (eye-verified, `experiments/stage2_comparison.md`)

**11/13 correct + 2 partial, no Q01-Q05 regression -- but strict scoring
gained only one query (Q12) for 8.7x the indexing time.** Q12 fixed
(V3 54.0 s, person reaching at drink table). Q11/Q13 moved to the right
video (V4; Q11's box does not prove it is the right person, see above)
but the wrong action moment: Q11 pick 57.5 s is standing (bending over
the bag is ~28-34 s), Q13 pick 51.0 s is already standing (getting up is
~10-12 s). Identity/scene retrieval improved; action timing did not -- a
global motion-change bonus was tried offline and rejected (it hijacked
unrelated queries). Transition scoring below addresses timing directly. Top-5
separated evidence frames before/after are in
`experiments/stage2_comparison.json` (baseline search rerun for top-5;
answers byte-identical to the frozen run).

Cost is the honest downside: 5,261 views (480 full + 2,880 grid +
1,901 motion), indexing **822.7 s vs 94.5 s** baseline on this CPU
(embed 730 s of it), index 17.1 MB vs 7.3 MB. Warm search latency is
similar (~1.5 s/13 queries, dominated by text embedding + index load,
noisy on this box). `--preprocess letterbox` remains available and is
the right choice when indexing time matters more than small objects.
Answers are now Q01-Q13 in `answers.json` (score = smoothed fused z,
not a cosine, not a probability); Stage 1 answers are preserved in
`experiments/stage1_answers.json`. Tests: 17/17, including grid
coverage, motion-crop extraction, fusion outvoting scene bias (the
Q13 failure), and variable-view index round-trip.


### Stage 2 refinement after review: ablation, erase test, transitions, split

**Fixed-weight ablation** (`experiments/ablation_stage2.py`, reusing the
saved zoom index, no re-embedding; accept windows are post-hoc eye labels
on the tuning queries):

| Variant | Correct | Right video, wrong moment | Wrong video |
|---|---|---|---|
| full-only (= letterbox baseline) | 10 | 1 | 2 |
| full+grid w=0.55 / w=0.90 | 10 / 10 | 1 / 2 | 2 / 1 |
| full+motion w=0.55 / w=0.90 | 9 / 9 | 2 / 4 | 2 / 0 |
| full+grid+motion w=0.55 / w=0.90 | 10 / 10 | 1 / 3 | 2 / 0 |
| full+grid+motion adaptive (colour rule) | 11 | 2 | 0 |

No single fixed weight beats the baseline on strict correctness; the
colour-word rule is what buys the extra query, and it is fitted to these
13 queries -- the easiest thing for a reviewer to attack, stated plainly.
`--fusion-weight` now forces one fixed weight so anyone can ablate it.

**Erase test / empty-room subtraction** (`experiments/erase_empty_test.py`):
re-embedding each winning crop with the median background pasted over it
drops the query cosine by only 0.009-0.060 (Q13: -0.004, i.e. the empty
room scores *higher* than the pick; Q08: 0.009; Q01/Q07: ~0.016), while
blurring the crop drops it by 0.09-0.19. Scene texture, not the named
evidence, carries most of the score -- exactly the Stage 3 rejection
problem. `cos(query,crop) - cos(query,empty crop)` is recorded per pick
as a candidate rejection signal; static objects are part of the median
background, so it only applies to moving evidence.

**Transition scoring** (`--transition-mode auto`, off by default): search
for the change, not the pose. A general verb table maps getting up /
sitting down / reaching to a step curve
`after(t+d)+before(t-d)-before(t+d)-after(t-d)` and bending to a dip
curve (bent now, upright either side), d=1.5 s, combined as
z(identity score) + z(curve). On the zoom index it moves Q11
57.5 s -> **V4 30.5 s** (bending window ~28-34 s) and Q13
51.0 s -> **V4 9.0 s** (getting-up window ~10-12 s; 9.0 s is 1 s before
that window, so Q13 counts as right-video/near-moment, i.e. partial
under a strict window, correct only with a +-2 s tolerance), Q12
54.0 -> 54.5 s, others unchanged: **12/13 strict + Q13 partial on
the tuning queries**, which proves little
beyond the mechanism working -- the reversed control (sitting-down
prompts on Q13) peaks elsewhere (V4 48.5 s), as it should. Direction
verbs (walking left) are deliberately not in the table: pose prompts
cannot tell left from right; that needs track centroids.

**Place/event split** (`--preprocess split`): same logical views as zoom,
but a grid tile is re-embedded only when it changed since its last
embedding (mean abs diff > 4 on a 32x32 signature) and a motion crop only
when it does not duplicate the previous frame's crop (IoU > 0.7);
unchanged views reuse the earlier embedding. Index the empty room once,
then only what changes. Measured real run: 1,352 embedded of 5,261
logical views, indexing 269.0 s vs zoom 822.7 s, index 9.7 MB vs 17.1 MB
-- but accuracy **regressed**: split+transition picks Q05 V2 21.0 s (bus
frame, wrong), Q10 V3 48.5 s and Q12 V3 48.5 s (wrong moments), Q11
57.5 s (partial again); only Q13 stayed fixed. Stale reused embeddings
score highly at frames where the evidence has moved on, and duplicated
embeddings distort the per-kind z distribution. A well-supported negative
result: split as implemented is not used for the submitted answers, and
letterbox remains the default. Fixing it needs reuse that expires (or
place views scored once per video, not copied per frame), which is
future work, not a claim.

**Profile** (`experiments/profile_split.py`, CPU, noisy shared box):
embed throughput is thread-bound, not batch-bound -- 2 threads x batch 32
was fastest (63.5 ms/view), 4 threads x batch 64 slowest (148 ms/view);
preprocessing a 670px tile costs 6.7 ms in PIL vs 3.7 ms with
cv2.INTER_AREA first, small next to embedding. Changed-tile estimate at
threshold 4: 503 of 2,880 grid tiles; motion dedup: 539 of ~1,900 crops;
split embedded-view estimate 1,522 vs zoom 5,261.


## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Put the supplied clips in ./videos/ named by video ID, e.g. videos/V1.mp4, videos/V2.mp4
python main.py index  --videos videos --out index
python main.py search --index index --queries queries_all24.json --out answers.json
```

Stage 4 defaults are zoom + temporal order + transition + rejection
(see Stage 4 above and REPORT.md). Historically, default indexing was `letterbox` (the frozen Stage 1 baseline). Zoom
gained one strict query for ~8.7x indexing time on the tuning queries,
so it stays an experiment (`--preprocess zoom`), as does the cheaper
`--preprocess split` below, until either beats letterbox on queries it
was not tuned on. The submitted Stage 2 answers were produced with:
`python main.py index --videos videos --out index --preprocess zoom` then
`python main.py search --index index --queries queries_all.json --out answers.json --transition-mode auto`.

First run downloads the CLIP weights (`openai/clip-vit-base-patch32`, pinned
revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, ~600 MB) from Hugging
Face via `snapshot_download` (only the 8 files needed), then loads that
local snapshot with `local_files_only=True, use_safetensors=False`. Loading
by repo id instead let Transformers probe for optional files absent at
this revision and, in the first online run, hang on exit in a safetensors
auto-conversion thread after printing complete output; the explicit local
load exits cleanly (verified from cache; a from-scratch re-download in
testing was network-throttled and timed out before completing, which is a
bandwidth limit, not the exit hang). Outputs: `answers.json` (one item per query), `contact_sheet.jpg` (committed copy: `contact_sheet.svg`, same image embedded, since the push tool is text-only)
(best frame per query, labelled with query ID, video, timestamp and score),
and `metrics.json` next to the answers file. The index directory holds
`index.npz` (embeddings), `metadata.json` (video ID + timestamp per frame),
`config.json` (model + revision, backend, device, preprocessing, prompt
templates, smoothing kernel, package versions, per-video SHA-256/dimensions,
frames, index size breakdown, indexing time) and small thumbnails used for
the contact sheet. Footage and the index are git-ignored; only code, answers,
contact sheet and notes are committed.

Useful switches (defaults are the letterbox baseline):

```bash
python main.py index  --videos videos --out index --preprocess tiles   # or centre
python main.py search --index index --queries queries.json --out answers.json --no-smoothing
python main.py search --index index --queries queries.json --out answers.json --temporal-mode order
```

## How it works

1. **Sampling — 2 fps.** The clips are ~1 minute, fixed-camera, and the queried
   events (a bus passing, a cyclist, a pedestrian crossing) last a few seconds.
   1 fps risks sampling only the edges of a short action; the native frame rate
   (~30 fps) would embed ~15× more near-duplicate frames for almost no extra
   evidence. 2 fps (one frame every 0.5 s, ~120 frames per clip) keeps the best
   frame within 0.25 s of the true peak. Non-sampled frames are skipped with
   `grab()` — with OpenCV's FFmpeg backend `grab()` still decodes; it mainly
   skips colour conversion and copying the frame out, so it is cheaper than
   `retrieve()`, not free. Timestamps are checked against `CAP_PROP_POS_MSEC`:
   on both supplied clips it agreed with `frame_index / source_fps` exactly
   (max disagreement 0.0 s, recorded in `config.json`), so constant-fps
   timestamps are safe here.
2. **Preprocessing — letterbox (measured, see comparison below).** The stock
   HF CLIP processor resizes the short side to 224 then *centre-crops*, which
   on 16:9 video discards ~44% of the width. (That crop does **not** explain
   Q05: at the letterbox pick, V2 t=51.0 s, the pedestrian is near the
   horizontal centre, well inside the kept 22–78% band, and centre-crop
   rows C/D of the ablation below find the pedestrian too. Letterbox
   changed the Q05 pick; *why* is unproven — see the weak-result section.)
   `--preprocess` offers `centre` (stock),
   `letterbox` (whole frame padded to square; **default**), `tiles` (3
   overlapping square tiles, max score across tiles, 3× embedding cost),
   `zoom` (Stage 2 experiment: full + 2×3 grid + motion crops, fused
   per-kind z) and `split` (same logical views as zoom, embeddings reused
   for unchanged tiles / duplicate motion crops).
3. **Embeddings — CLIP ViT-B/32** (`openai/clip-vit-base-patch32` via
   Transformers, pinned revision). CLIP maps images and text into one space,
   so a text query can rank frames zero-shot with no labels for these scenes.
   Device is MPS on Apple Silicon, else CUDA, else CPU; recorded in config.
   **Backends are explicit, never silent:** open_clip's LAION weights are a
   different model and run only with `--backend open-clip`; the
   colour-histogram smoke-test backend only with `--backend fallback`.
   `search` refuses to run if the requested backend/model differs from the
   index config, instead of producing meaningless scores.
4. **Query handling.** Leading imperatives ("Find…", "Show…") are stripped
   because CLIP was trained on captions, not commands. Each query is embedded
   under three templates (`{}`, `a video frame showing {}`,
   `a surveillance camera view of {}`), all templates × queries in batched
   forward passes, normalised embeddings averaged (prompt ensembling).
5. **Ranking — cosine similarity + light temporal smoothing.** Frame scores
   are smoothed with sampled neighbours in the same video (0.25/0.5/0.25;
   `--no-smoothing` disables). A real event persists across neighbouring
   frames; a one-frame spike does not. Smoothing never crosses a video
   boundary. The single argmax frame is returned, so for an action query the
   chosen frame sits *during* the action. `metrics.json` also reports the
   margin to the best separated runner-up (>2 s away or another video).
6. **Score and status meaning.** In letterbox/centre/tiles modes `score`
   is the smoothed cosine similarity; in zoom/split modes it is a smoothed
   fused per-kind z-score. Either way it is a ranking score, not a
   probability. The z-score is query-relative (each query scaled against
   itself, so absent events still get a high peak and scores shift when
   videos are added -- correct Q01 z=1.51 already sits below partial Q11
   z=1.81), which is why `metrics.json` now also records the raw cosine of
   the winning view, whose scale does not depend on the query set.
   `status` is always `FOUND` in this Stage 1 baseline (Stage 3 adds
   `NOT_FOUND` rejection, see below): no calibrated rejection
   threshold can be read off these five queries
   (under centre-crop, wrong Q05 at 0.2588 outscored correct Q04 at 0.2443).
   Learning when to return no match is Stage 3's job.

## Preprocessing comparison (measured, same queries/index protocol)

`experiments/compare_preprocess.py` builds a fresh index per mode and
searches Q01–Q05; raw results in `experiments/preprocess_comparison.json`.
Correctness is manual, from inspecting the picked frames.

| Mode | Correct | Indexing (single run) | Embeddings file | Q03 cyclist | Q04 pink bench | Q05 pedestrian |
|---|---|---|---|---|---|---|
| centre (stock crop) | 4/5 | 58.2 s | 0.46 MB | V2 35.0 s, 0.3024 | V1 18.5 s, 0.2443 | V2 20.5 s, 0.2588 ✗ bus frame |
| **letterbox (default)** | **5/5** | **46.9 s** | 0.46 MB | V2 31.0 s, 0.3032 | V1 10.0 s, 0.2339 | **V2 51.0 s, 0.2842 ✓** |
| tiles (3× views) | 4/5 | 119.9 s | 1.37 MB | V2 31.5 s, 0.3258 | V1 27.5 s, 0.2826 | V2 21.0 s, 0.2851 ✗ bus frame |

Reading: letterbox is the only mode that sees the whole frame *and* keeps
one embedding per frame, and on this query set it is the most correct.
Indexing times above are single runs; both centre and letterbox end at a
224×224 CLIP input, so letterbox does **not** give CLIP a smaller input
and the single-run time gap should not be read as a speed claim — median
of 3 indexing runs per mode is reported in the metrics section. Tiles give
clearly higher scores/margins
on the small-object queries (Q03 margin 0.0115 vs letterbox 0.0004; Q04
0.2826 vs 0.2339), so tiles are kept as a switch for the small-objects stage,
but they cost 2.5× indexing time and still fail Q05. Five queries is a tiny
sample — this choice is "best measured here", not a general claim.

Index size breakdown (letterbox, final run): 3,925,557 bytes total, of which embeddings
457,790 bytes (240 × 512 float32, compressed) and thumbnails 3,443,930 bytes.
Thumbnails dominate; dropping them would shrink the index ~8× at the cost of
the contact sheet.

## Smoothing on/off (measured)

| Mode | Smoothing on | Smoothing off |
|---|---|---|
| centre | 4/5 | 4/5 (picks shift ≤3.5 s) |
| letterbox | **5/5** | 4/5 (Q03 jumps to V2 50.5 s, the pedestrian) |
| tiles | 4/5 | 4/5 (identical picks) |

Smoothing earns its keep in exactly one case here — it stops a single-frame
spike (pedestrian) beating the sustained cyclist under letterbox — and never
hurts correctness in these runs. It can in principle suppress an event
visible in only one sample; that trade-off is why `--no-smoothing` exists.

## Weak result, revisited: Q05, and a retracted crop explanation

Original centre-crop run: Q05 ("a pedestrian walking left across the
foreground **after the bus and bicycle are gone**") picked V2 t=20.5 s, the
bus frame, no pedestrian. My first ablation changed two variables at once
(removed the clause *and* added "of a parking lot"), so it proved less than
I claimed. Redone exactly, one variable per row, per preprocessing mode:

| Query text | centre | letterbox | tiles |
|---|---|---|---|
| A. Full original | V2 20.5 s ✗ | **V2 51.0 s ✓** | V2 21.0 s ✗ |
| B. A minus temporal clause, nothing else changed | V1 23.5 s ✗ (wrong video) | V2 51.0 s ✓ | V2 56.5 s ✓ |
| C. B + "of a parking lot" | V2 56.0 s ✓ | V2 51.5 s ✓ | V2 56.5 s ✓ |
| D. "a pedestrian walking in a parking lot" | V2 56.5 s ✓ | V2 51.5 s ✓ | V2 56.5 s ✓ |

Honest conclusion, corrected after external review: my earlier claim that
"the centre crop was the biggest cause because the pedestrian crosses the
cropped-out left foreground" is **wrong and retracted**. In the letterbox
pick (V2 t=51.0 s) the pedestrian is at roughly 51% of frame width, well
inside the centre crop's kept 22–78% band, and centre rows C/D find the
pedestrian (56.0/56.5 s). So the crop did not hide this pedestrian.
Letterbox changed the full-query pick from the bus frame to the pedestrian,
but *why* is unproven: letterboxing changes scale, padding and scene
context for every frame, any of which can move near-tied cosine scores
(Q05's letterbox margin is only 0.0005). What the table does support:
(i) under tiles, removing the temporal clause flips ✗→✓, clean evidence
that "bus/bicycle" words attract bus frames (no negation/order in
single-frame CLIP); (ii) under centre, the exact-minus-clause row B fails
in the wrong video, so scene similarity can beat the event; (iii) adding
"of a parking lot" (row C) rescues centre. "Walking left" is never
verified by a still frame. Also note the bus is not literally gone at
t=51.0 s: a bus is visible at the far right in the background. The query
is satisfied in the sense "gone **from the foreground**" — a distinction
any Stage 4 "gone" logic must respect (region-aware, not frame-global).

`--temporal-mode order` is a separate switchable experiment for that problem
(off by default): it splits "X after Y are gone" into target/anchors, finds
each anchor's sustained interval from its score-vs-time curve (hysteresis:
≥2 samples above a low threshold, peak above a high one), and ranks the
target only after the last anchor sighting. On the tiles index it moves Q05
from 21.0 s ✗ to 56.5 s ✓ (anchor cutoff V2 t=22.5 s — it detects the bus
leaving but not the later bicycle, so the cutoff is early and the target
ranking does the rest; Q05 alone cannot prove the ordering logic). On
letterbox it leaves the already-correct 51.0 s pick unchanged. The baseline
answers below are temporal-mode **off**.

The centre-crop contact sheet with Q05 marked as a known miss is kept at
`experiments/centre_contact_sheet_known_miss.svg` (embedded copy of the generated JPG) (`--known-miss Q05`); the
submitted letterbox sheet needs no mark.

## Metrics (Stage 1 final run, 30 Dec 2026, letterbox)

<!-- METRICS_TABLE_START -->
| Item | Value |
|---|---|
| Model / weights | `openai/clip-vit-base-patch32` @ `3d74acf9…`, Transformers CLIP |
| Device | CPU |
| Frames processed | 240 (120 per clip at 2 fps, 2 clips × 60 s, 1920×1080@30) |
| Index size | 3,925,557 bytes (embeddings 457,790; thumbnails 3,443,930) |
| Indexing time (this run) | 46.0 s (excludes weight download) |
| Indexing time, median of 3 runs | centre 50.3 s (runs [56.759, 50.324, 48.339]); letterbox 46.0 s (runs [45.403, 47.99, 45.982]) |
| Warm query latency (all 5 queries) | 0.3953 s median of 3 warm runs [0.399, 0.3934, 0.3953] (~79 ms/query) |
<!-- METRICS_TABLE_END -->

Picks (`answers.json` / `contact_sheet.jpg` (committed copy: `contact_sheet.svg`, same image embedded, since the push tool is text-only)), all five verified by eye:
Q01 V1 t=46.5 s (0.3090, rows of benches), Q02 V2 t=19.0 s (0.3611, large
white bus in foreground), Q03 V2 t=31.0 s (0.3032, cyclist in the left foreground beside parked
cars — a **weaker** frame for "between parked cars" than the centre-crop
pick at t=35.0 s, where the cyclist is clearly between parked rows; the
letterbox margin is only 0.0004, so this pick is fragile and was not
retuned to the nicer frame), Q04 V1 t=10.0 s (0.2339, person seated on
pink bench near window), Q05 V2 t=51.0 s (0.2842, pedestrian crossing the
foreground with bus/bicycle gone **from the foreground**; a bus remains
visible far-right in the background). Margins to separated runner-up are
small (0.0004–0.0123): these are argmax picks on a 0.5 s grid, not
confident detections, and 5/5 on the same five queries used to choose
letterbox is tuning on the test set, not a generalisation estimate.

## Verification

- Synthetic tests, no footage/weights/network:
  `pip install -r requirements-dev.txt && python -m pytest -q`
  (pytest is pinned in `requirements-dev.txt`, not a runtime dependency)
  (query cleaning; smoothing prefers sustained evidence and never crosses
  videos; index → save → fresh load → search round-trip; contact-sheet
  generation, word-wrap and known-miss marking; exact answer schema;
  preprocessing view shapes; temporal-query parsing; sustained-interval
  hysteresis; search refuses backend mismatch). **19/19 passed** via the
  documented command above.
- Centre mode reproduces the original Stage 1 answers exactly, confirming
  the refactor (grab()-skip, batched text, explicit backends) did not
  change baseline behaviour.
- Manual check: open `contact_sheet.jpg` (committed copy: `contact_sheet.svg`, same image embedded, since the push tool is text-only), confirm each labelled frame
  visibly contains the queried evidence at the stated timestamp.

## Stage 3: negative queries / rejection (30 Dec 2026)

Baseline first: the frozen Stage 2 system (zoom index +
`--transition-mode auto`) on all 20 queries is saved in
`experiments/stage3_baseline/` -- always `FOUND`, including the four
absent near-matches. Eye-verified truth for Q14-Q20 (full-res frames):
present = Q15 (small sign on slim pole, V1), Q17 (light handbag on
black bench beside seated person in light top, V1 58 s), Q19 (customer
in dark sunglasses at the snack table, V4 ~50-52 s); absent = Q14
(cyclist in gym), Q16 (yellow school bus; the bus is white), Q18
(yellow motorcycle helmet in locker hallway), Q20 (red bicycle beside
pink bench).

`--rejection-mode auto` (off by default) asks which fact in the query
has no evidence. Features, all logged per pick in `metrics.json`:
contrast swap, blur/empty-room erase, empty-scene difference,
subject/context joint evidence, raw cosine, margin, peak, duration --
combined by a small sign-constrained logistic model -- plus, after
external review, three fact checks over **every view within +-1 s of
the pick** (the winning box often cuts off the evidence): subject
deletion (full query vs context alone; if deleting the subject costs
nothing the match is scenery), a decoy line-up (subject vs
suitcase/trolley/person/"nothing" in the same context, general list,
never per query), and a weakest-fact veto (the lowest fact decides; a
great background cannot outvote a missing object). Action/direction/
order facts are logged `UNVERIFIED`, never vetoed. Below threshold or
vetoed, the answer is exactly `{"id": ..., "status": "NOT_FOUND"}`.

Calibration (`experiments/stage3_calibration.py`, Q01-Q13 present +
synthetic detail-swapped absents only; Q14-Q20 and fresh queries never
used): threshold rule is "keep every genuine calibration query" (just
below Q12, the lowest genuine score), veto just below the weakest
genuine calibration fact. Leave-one-source-query-out genuine scores
fall to -3.70 (Q05): keeping every LOO genuine score would reject only
1/13 synthetic absents, so the small-sample instability and the full
trade-off curve are published in `experiments/stage3_calibration.json`
rather than hidden. At the chosen threshold calibration is 13/13
genuine kept, 6/13 synthetic rejected -- genuine recall prioritised
over absent rejection, explicitly.

Results (`experiments/stage3_comparison.md`): all 20 queries **16/16
genuine kept, 3/4 absent rejected (19/20, balanced 87.5%** vs 50%
always-`FOUND`); Q20 remains a false `FOUND` because its weakest fact
(-0.007) overlaps genuine Q08/Q15/Q17. Q14-Q20 are no longer held out,
so the honest number is the fresh set: `queries_fresh20.json`, 10
present / 10 absent, labels authored before a single run --
**8/10 genuine kept, 7/10 absent rejected, balanced 75%**.
OWL-ViT was tried as a verifier and rejected (genuine small-object
scores overlap absent ones).

Submitted Stage 3 answers were produced with:
`python main.py search --index index --queries queries_all20.json --out answers.json --transition-mode auto --rejection-mode auto`
(warm latency ~35 s for 20 queries on CPU vs ~4.5 s baseline search,
about 8-10x, because rejection embeds contrast/erase variants per
query; measured, not hidden). Tests: 20/20.

## Limitations

Single-frame CLIP retrieval has no notion of motion, direction ("walking
left"), object identity, counting, negation, or event order; letterbox
shrinks small objects (tiles help there, at 3× cost); margins are tiny;
`FOUND`/`NOT_FOUND` rejection is calibrated only on Q01-Q13 + synthetic swaps and still false-accepts missing-subject queries like Q20/F13/F17/F20 (see Stage 3); and five queries on two clips cannot validate
generalisation. Those are exactly what later stages (small objects,
negative queries, temporal reasoning) are for.

## Data credit

MEVA dataset excerpts — see `CREDIT.txt` and `CREDIT_STAGE2.txt` (Kitware / IARPA, CC BY 4.0).
Original clips are not redistributed in this repository.
