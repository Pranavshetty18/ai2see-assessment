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
Tests 10/10 via requirements-dev.txt + pytest.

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
  command verified 10/10.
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
