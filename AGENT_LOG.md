# Agent log

One instruction, one check, one decision (per the brief).

- **Instruction:** Build the Stage 1 baseline with the exact two-command
  interface, CLIP as the starting point, index saved to disk, contact sheet,
  and recorded metrics; keep footage/secrets out of the repo.
- **Check I ran:** Synthetic pytest suite (`python -m pytest -q`) covering
  query cleaning, temporal smoothing (sustained evidence beats a one-frame
  spike; smoothing never crosses videos), and an index→save→fresh-load→search
  round-trip with generated colour frames, including contact-sheet generation
  and the exact answer schema. Result recorded in README "Verification".
- **Decision from that check:** Keep 2 fps sampling + light temporal smoothing
  as the baseline and verify on the real clips via the contact sheet before
  tuning anything; if a pick looks wrong, inspect that frame first and only
  then change one variable (sampling rate, prompt templates, or smoothing).
  The colour-histogram fallback exists only so the CLI/tests run without
  weights; submitted answers must come from the CLIP backend.

- **Check I ran (real clips):** Indexed V1 (indoor benches) + V2 (parking
  lot) at 2 fps with real CLIP, searched Q01–Q05, and inspected the contact
  sheet frame by frame. Q01–Q04 visibly correct; Q05 picked the bus frame
  (t=20.5 s) instead of the later pedestrian (~t=49–56 s).
- **Decision from that check:** Ran a one-variable ablation on the saved
  index — removing Q05's temporal clause moved the pick to t=56.0 s, proving
  the clause (not sampling/index) causes the failure. Kept the baseline
  unchanged and documented it in README/NOTES rather than hard-coding a fix;
  temporal handling belongs to the later temporal stage.

- **Instruction (refinement):** Act on external review P0s: compare
  centre/letterbox/tiles and choose by measurement, redo Q05 ablation
  exactly, make fallbacks explicit, pin versions/revision/hashes, measure
  smoothing, fix contact sheet; temporal rule only as switchable mode.
- **Check I ran:** `experiments/compare_preprocess.py` — fresh index per
  mode, smoothing on/off, exact 4-row Q05 ablation per mode, temporal mode
  on tiles; inspected picked frames by eye; centre mode reproduced the
  original answers exactly; 10/10 synthetic tests.
- **Decision from that check:** Letterbox default (5/5, fastest, one
  embedding/frame); tiles kept switchable for small objects despite 4/5
  here; baseline stays temporal-off and honest about uncalibrated FOUND,
  tiny margins, and Q05's remaining luck. No hard-coded answers anywhere.

- **Instruction (second review):** Fix the Q05 crop story, bus wording,
  Q03 frame, install pins, pytest, model-load hang, latency drift, and
  grab()/letterbox timing claims; rerun and verify.
- **Check I ran:** Inspected V2 frames at 31/35/51 s directly; installed
  pytest from requirements-dev.txt (10/10); loaded CLIP from explicit
  local snapshot (clean exit; clean-cache re-download throttled at
  327 MB/5 min); median-of-3 indexing centre 50.324 s vs letterbox
  45.982 s; final index+search rerun, answers unchanged, median warm
  latency 0.3953 s.
- **Decision from that check:** Retract crop explanation rather than
  defend it, keep letterbox default on measured correctness (not a speed
  or crop story), document Q03 fragility, and generate README metrics
  from metrics.json so numbers cannot drift.

- **Instruction (Stage 2):** Frozen baseline on Q01-Q13 first, inspect a
  miss, predict, then build/evaluate a small-object improvement with
  before/after ranked evidence, regression + cost, and a test.
- **Check I ran:** Baseline 10/13 (Q11/Q12/Q13 wrong, eye-verified at
  full res). Zoom index (grid+motion, 5,261 views) + fusion sweep on
  saved embeddings: fixed weights fail either Q05 or Q11/Q13; MAD-z
  inflates on static scenes. Final query-adaptive z fusion: 11/13 +
  2 partial, Q01-Q05 intact, 14/14 tests, baseline rerun identical.
- **Decision from that check:** Ship zoom as default despite ~9x
  indexing cost, keep letterbox switchable, and report Q11/Q13 action
  timing + Q06/Q07 winning-box misses as known limits, not successes.

## Stage 2 refinement
- Instruction: apply review fixes (ablation fixed weight, erase test,
  empty-room subtraction, transition scoring, split if feasible, profile).
- Checks: ablation on reused zoom index; erase re-embed of winning crops;
  transition reversed control; split reuse verified with fallback backend
  (463 embedded / 1,315 logical views at 0.5 fps) then real CLIP split run;
  pytest 17/17.
- Decisions: letterbox default restored; transition/split/zoom switchable
  experiments, not defaults, until they win on untuned queries.

## Stage 3
- Instruction: Q14-Q20, total 20, V1-V4, save baseline, build NOT_FOUND
  rejection (erase residual, contrast, peak/margin/duration), calibrate
  on a labelled subset, evaluate held-out, report false rejected/genuine lost.
- Checks: baseline always-FOUND saved first; Q15/Q17/Q19 verified present
  and Q14/Q16/Q18/Q20 absent at full res; calibration on Q01-Q13 +
  synthetic detail-swaps only; OWL-ViT verifier tried and rejected
  (scores overlap); pytest 19/19.
- Decision: ship sign-constrained logistic rejection as switchable
  --rejection-mode auto (off by default). Held-out: 3/4 absent rejected,
  Q20 false FOUND, Q17/Q19 genuine lost -- reported, not tuned away.

- Stage 3 refinement instruction: apply external review (threshold,
  deletion, veto, neighbouring views, line-up, fresh queries).
  Check run: pytest 20/20; Q01-Q20 search 16/16 genuine + 3/4 absent;
  fresh20 single run 8/10 + 7/10. Decision: prioritise genuine
  recall (keep-genuine threshold) and publish LOO instability.

## Stage 4
- Instruction: Q21-Q24, total 24, temporal order + one measured
  bottleneck improvement, same two commands, two-page report with
  two failure analyses and AI-log suggestion evidence. No push.
- Checks: baseline all-24 saved first (Q23 wrong anchor moment
  V4 30.5 s); Q21-Q24 eye-verified full-res; anchor contrast curves
  measured (cyclist prominence 3.78, light-blue flat 0.32);
  direction methods measured (motion centroids jump, optical flow
  wrong sign, diff-centroid correct incl. Q03 control); thread
  profile (4->2 threads halves text embedding); benchmark identical
  protocol in subprocesses; pytest 24/24; Q01-Q20 regression check
  (picks unchanged).
- Decisions: accepted thread cap + exact-prompt cache; changed
  direction to diff-centroid diagnostic only; rejected stale-embedding
  split reuse and inventing Q24 anchor cutoff. Defaults set to the
  measured configuration so the two commands reproduce the system.

- Stage4 refinement: implemented Claude fixes 1-6 + event edges/first-last/impossible/reverse; impossible set 2/3 (cyclist-before-bus false FOUND disclosed).

- Post-submit Claude code review: reproduced crash (impossible order
  + bending), weak late cyclist run, four-pass search, bad-video
  abort, invalid JSON, contact-sheet/SVG marking, fresh-set
  mislabelling, wording-rule gaps. All fixed with regression tests;
  fresh20 relabelled rewording test in README/REPORT/comparison.
  Check run: pytest 33/33.
- Impossible-order set rerun after the 70% run fix: 1/3 (I02 bus-
  after-cyclist now false FOUND V2 57.5s; previously NOT_FOUND only
  via the weak late run). Q01-Q24 answers verified identical.
