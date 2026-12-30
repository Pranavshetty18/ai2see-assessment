#!/usr/bin/env python3
"""Stage 2 before/after comparison: frozen letterbox baseline vs zoom.

Reads experiments/stage2_baseline/{answers,metrics}.json (frozen Stage 1
letterbox code, 4 videos, Q01-Q13) and the repo-root answers/metrics
(zoom). Manual verdicts below are from inspecting the picked frames at
full resolution -- evaluation labels only; nothing here feeds the model.
Writes experiments/stage2_comparison.{json,md}.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Manual eye verdicts on the picked frame (evidence visible?).
BASELINE_VERDICT = {
    "Q01": "correct", "Q02": "correct", "Q03": "correct (weak frame)",
    "Q04": "correct", "Q05": "correct",
    "Q06": "correct (camo backpack on black bench, right side)",
    "Q07": "correct (hydrant far left on grass, tiny)",
    "Q08": "correct (dispensers on table by bleachers)",
    "Q09": "correct (snack packets on table by lockers)",
    "Q10": "correct (red top left of chair block)",
    "Q11": "WRONG (V1 man walking; no bun/green shoes/bending over bag)",
    "Q12": "WRONG (light-blue person centre court, not at drink table)",
    "Q13": "WRONG (V1 waiting area; snack table is in V4)",
}
ZOOM_VERDICT = {
    "Q01": "correct", "Q02": "correct", "Q03": "correct (weak frame)",
    "Q04": "correct (person on pink bench)",
    "Q05": "correct (pedestrian, bus gone from foreground)",
    "Q06": "correct frame (backpack on bench; winning box is wrong region)",
    "Q07": "correct frame (hydrant far left; winning box is wrong region)",
    "Q08": "correct", "Q09": "correct",
    "Q10": "correct (red top left of chair block)",
    "Q11": "PARTIAL (right person/video V4, but standing at 57.5s; "
           "bending over bag happens ~28-34s)",
    "Q12": "correct (person at drink table reaching, V3 54s)",
    "Q13": "PARTIAL (right person/video V4, but already standing at 51s; "
           "getting up happens ~10-12s)",
}


def load(p):
    return json.loads(Path(p).read_text())


def main():
    base_a = {a["id"]: a for a in load(ROOT / "experiments/stage2_baseline/answers.json")}
    zoom_a = {a["id"]: a for a in load(ROOT / "answers.json")}
    base_m = load(ROOT / "experiments/stage2_baseline/metrics.json")
    zoom_m = load(ROOT / "metrics.json")
    base_p = {p["id"]: p for p in base_m["picks"]}
    zoom_p = {p["id"]: p for p in zoom_m["picks"]}
    rows = []
    for qid in sorted(base_a):
        rows.append({
            "id": qid,
            "baseline": base_a[qid], "baseline_verdict": BASELINE_VERDICT.get(qid),
            "baseline_top5": base_p[qid].get("top5"),
            "zoom": zoom_a[qid], "zoom_verdict": ZOOM_VERDICT.get(qid),
            "zoom_winning_view": zoom_p[qid].get("winning_view"),
            "zoom_top5": zoom_p[qid].get("top5"),
            "changed": (base_a[qid]["video_id"], base_a[qid]["time_s"])
                       != (zoom_a[qid]["video_id"], zoom_a[qid]["time_s"]),
        })
    cost = {
        "baseline_indexing_s": base_m["indexing_time_s"],
        "zoom_indexing_s": zoom_m["indexing_time_s"],
        "baseline_index_bytes": base_m["index_bytes"],
        "zoom_index_bytes": zoom_m["index_bytes"],
        "baseline_views": base_m.get("views_total") or base_m["frames_processed"],
        "zoom_views": zoom_m.get("views_total"),
        "zoom_views_by_kind": zoom_m.get("views_by_kind"),
        "baseline_warm_latency_s": base_m["warm_query_latency_s_for_all_queries"],
        "zoom_warm_latency_s": zoom_m["warm_query_latency_s_for_all_queries"],
    }
    out = {"rows": rows, "cost": cost}
    (ROOT / "experiments/stage2_comparison.json").write_text(
        json.dumps(out, indent=2))
    lines = ["# Stage 2 comparison: frozen letterbox baseline vs zoom", "",
             "| Q | Baseline | Verdict | Zoom | Verdict | Winning view |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        b, z = r["baseline"], r["zoom"]
        wv = r["zoom_winning_view"] or {}
        lines.append(
            f"| {r['id']} | {b['video_id']} {b['time_s']}s | "
            f"{r['baseline_verdict']} | {z['video_id']} {z['time_s']}s | "
            f"{r['zoom_verdict']} | {wv.get('kind')} {wv.get('box')} |")
    lines += ["", "## Cost", "", "```json", json.dumps(cost, indent=2), "```",
              "", "Top-5 separated evidence frames per query, before and "
              "after, are in stage2_comparison.json."]
    (ROOT / "experiments/stage2_comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
