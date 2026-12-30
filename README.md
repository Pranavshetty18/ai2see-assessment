# Semantic video retrieval — AI2See Stages 1-4

Find a moment across a small video archive with a natural-language
query. Each video is indexed **once**; queries run against the saved
index. Same two commands for every stage:

```bash
python main.py index  --videos videos --out index
python main.py search --index index --queries queries_all24.json --out answers.json
```

Original MP4s stay outside the repository (`videos/`, `index/`
git-ignored). New queries need no source edits and no per-query or
per-video constants. Only Python + PyTorch + OpenCV + Transformers
CLIP (`openai/clip-vit-base-patch32`, pinned revision); no TensorRT,
Jetson, DeepStream or ROS.

## Current defaults (measured configuration)

- **Index `--preprocess zoom`**: per 2 fps frame, letterbox full frame
  + 2x3 grid tiles (~2.9x zoom, static small objects) + up to 4
  OpenCV motion crops vs the median background (people/actions),
  fused by per-kind z-normalisation with a query-adaptive weight
  (tuned on Q01-Q13, disclosed; `--fusion-weight` ablates it).
  Zoom is default because on the 20-query rewording test (below) it
  scored 75% balanced vs 55% for letterbox under the same search
  defaults (caveats: rejection was calibrated on zoom scores, so
  letterbox is handicapped, and the set is mostly rewordings of
  public queries, not fresh footage; see REPORT.md). `--preprocess letterbox` remains for
  fast indexing (94.5 s vs 822.7 s, 7.3 MB vs 17.1 MB).
- **Search**: temporal order, transition scoring and rejection are
  **on by default**; each is switchable off for ablation
  (`--temporal-mode off`, `--transition-mode off`,
  `--rejection-mode off`). Absent evidence returns
  `{"id": ..., "status": "NOT_FOUND"}`.
- Score in `answers.json` is a smoothed fused z (ranking score, not
  a probability); raw winning-view cosine, margins, temporal
  cutoffs, rejection features and direction diagnostics are logged
  per pick in `metrics.json`. The green contact-sheet box is the
  winning *view region*, not a detected object box.

## Headline results (see REPORT.md for detail)

- **Rewording test (not fresh footage): 8/10 present kept, 7/10
  absent rejected, 75% balanced.** F01-F14 reword public queries
  (F03 is identical to Q03 after cleaning), F15/F16 match synthetic
  calibration negatives, and only F17-F20 are new subjects (2/4
  rejected). It measures wording robustness -- Q08/Q15 pass but
  their rewordings F07/F10 are rejected -- not generalisation to
  unseen videos. That still needs new footage.
- Public Q01-Q24 (developed against): 20/20 present and 3/4 absent
  at ±2 s tolerance (23/24); strict scoring 19/20 + 3/4 (22/24),
  Q13 pick 1 s early. Q20 is a disclosed false `FOUND`.
- Repeated search: warm per-query median 1.984 s -> 0.487 s (~4.1x,
  prompts cached across repeated passes); cache-cold/new-query
  median 1.984 s -> 1.26 s (~1.6x). Both numbers, not just the first.

## Files

`REPORT.md` two-page Stage 4 report · `HISTORY.md` Stages 1-3 notes
(historical defaults/test counts) · `NOTES.md` design log ·
`UNSEEN.md` unseen-video readiness · `LIMITATIONS.md` failure taxonomy ·
`EVIDENCE_LEDGER.md` per-query auditable evidence (generated from
metrics) · `experiments/` baselines, ablations, benchmarks, rewording/impossible
query results · `tests/` synthetic tests, no footage needed:
`python -m pytest -q` (33/33).
