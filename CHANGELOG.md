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
