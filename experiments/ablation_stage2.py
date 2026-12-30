#!/usr/bin/env python3
"""Stage 2 ablation reusing the saved zoom index (no re-embedding).

Variants: full only / +grid / +motion / +grid+motion, each fused with a
single FIXED weight (0.55 and 0.90) plus the query-adaptive colour rule,
so the colour rule's contribution is isolated instead of assumed.
Also reports transition-scoring curves for action queries (Q11 bending,
Q13 getting up) and raw cosines alongside fused z (z is query-relative
and shifts when videos are added; raw cosine does not).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as M  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Eye-verified acceptable (video, time window) from Stage 1/2 inspection.
# Post-hoc labels on the same queries used for tuning -- disclosed, not a
# generalisation estimate. Q11 bending ~28-34s, Q13 getting up ~10-12s.
ACCEPT = {
    "Q01": ("V1", 0, 60), "Q02": ("V2", 10, 30), "Q03": ("V2", 20, 45),
    "Q04": ("V1", 0, 60), "Q05": ("V2", 45, 60), "Q06": ("V1", 0, 60),
    "Q07": ("V2", 0, 60), "Q08": ("V3", 0, 60), "Q09": ("V4", 0, 60),
    "Q10": ("V3", 0, 20), "Q11": ("V4", 26, 36), "Q12": ("V3", 45, 60),
    "Q13": ("V4", 8, 15),
}


def pick(scores, frames):
    video_ids = [f["video_id"] for f in frames]
    ranked = M.smooth_scores(scores, video_ids)
    best = int(np.argmax(ranked))
    return frames[best]["video_id"], round(float(frames[best]["time_s"]), 1), float(ranked[best])


def verdict(qid, vid, t):
    v, lo, hi = ACCEPT[qid]
    if vid != v:
        return "wrong-video"
    return "correct" if lo <= t <= hi else "right-video-wrong-moment"


def main():
    embeddings, frames, config, views = M.load_index(ROOT / "index")
    queries = json.loads((ROOT / "queries_all.json").read_text())
    backend = M.make_backend("clip", config["model"], config["model_revision"])
    texts = [q["text"] for q in queries]
    text_emb = backend.embed_texts(texts)
    view_scores = text_emb @ embeddings.T  # raw cosines, saved below

    variants = {}
    for name, kinds, fixed in [
        ("full-only", {"full"}, None),
        ("full+grid w=0.55", {"full", "grid"}, 0.55),
        ("full+grid w=0.90", {"full", "grid"}, 0.90),
        ("full+motion w=0.55", {"full", "motion"}, 0.55),
        ("full+motion w=0.90", {"full", "motion"}, 0.90),
        ("full+grid+motion w=0.55", {"full", "grid", "motion"}, 0.55),
        ("full+grid+motion w=0.90", {"full", "grid", "motion"}, 0.90),
        ("full+grid+motion adaptive(colour rule)", {"full", "grid", "motion"}, None),
    ]:
        frame_scores, _ = M.fuse_view_scores(
            view_scores, views, len(frames), texts,
            fixed_weight=fixed, kinds_allowed=kinds)
        rows, counts = [], {"correct": 0, "right-video-wrong-moment": 0, "wrong-video": 0}
        for qi, q in enumerate(queries):
            vid, t, s = pick(frame_scores[qi], frames)
            v = verdict(q["id"], vid, t)
            counts[v] += 1
            rows.append({"id": q["id"], "video_id": vid, "time_s": t,
                         "score": round(s, 4), "verdict": v})
        variants[name] = {"counts": counts, "picks": rows}
        print(name, counts)

    # Transition scoring: search for the change, not the pose.
    transitions = {}
    for qid, before, after, mode in [
        ("Q13", "a person sitting on a chair", "a person standing up", "step"),
        ("Q11", "a person standing upright", "a person bending over", "dip"),
        # reverse control: sitting down should NOT peak at getting-up time
        ("Q13-reversed-control", "a person standing up",
         "a person sitting on a chair", "step"),
    ]:
        b = M._frame_scores(backend, [before], embeddings, views, len(frames))[0][0]
        a = M._frame_scores(backend, [after], embeddings, views, len(frames))[0][0]
        video_ids = [f["video_id"] for f in frames]
        curve = M.transition_curve(b, a, video_ids, delta=3, mode=mode)
        # identity scores from the original query, z-combined with curve
        qi = next(i for i, q in enumerate(queries) if q["id"] == qid[:3])
        identity, _ = M.fuse_view_scores(view_scores, views, len(frames), texts)
        combined = M._robust_z(identity[qi]) + M._robust_z(
            np.where(np.isfinite(curve), curve, np.nanmin(curve[np.isfinite(curve)])))
        transitions[qid] = {
            "before": before, "after": after, "mode": mode,
            "curve_only_pick": pick(np.where(np.isfinite(curve), curve, -9), frames),
            "identity+curve_pick": pick(combined, frames),
        }
        print(qid, transitions[qid])

    out = {"index_preprocess": config.get("preprocess"),
           "views_by_kind": config.get("views_by_kind"),
           "variants": variants, "transitions": transitions,
           "note": "Accept windows are post-hoc eye labels on tuning queries."}
    (ROOT / "experiments" / "ablation_stage2.json").write_text(
        json.dumps(out, indent=2, default=str))
    lines = ["# Stage 2 ablation (fixed weight, reused zoom index)", "",
             "| Variant | Correct | Right video, wrong moment | Wrong video |",
             "|---|---|---|---|"]
    for name, v in variants.items():
        c = v["counts"]
        lines.append(f"| {name} | {c['correct']} | "
                     f"{c['right-video-wrong-moment']} | {c['wrong-video']} |")
    lines += ["", "Picks per variant are in `ablation_stage2.json`. "
              "Accept windows are post-hoc eye labels on the tuning queries."]
    (ROOT / "experiments" / "ablation_stage2.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
