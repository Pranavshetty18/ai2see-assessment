#!/usr/bin/env python3
"""Compare centre-crop vs letterbox vs tiles preprocessing (Stage 1 P0).

For each mode: build a fresh index from ../videos, search ../queries.json
with smoothing on and off, run the exact Q05 ablation rows, and (on the
tiles index) the switchable temporal-order mode. Writes
preprocess_comparison.json next to this script. Indexes go to /tmp.

Correctness labels are manual, from inspecting the contact sheet / clips:
Q01 V1 (benches scene), Q02 V2 t in [12,24] (bus foreground),
Q03 V2 t in [28,42] (cyclist), Q04 V1 (pink bench), Q05 V2 t in [47,58]
(pedestrian after bus/bicycle). Intervals are generous; the point is
comparing modes, not claiming a labelled benchmark.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ENV = {**os.environ, "TRANSFORMERS_OFFLINE": "1"}

EXPECTED = {
    "Q01": ("V1", 0, 60), "Q02": ("V2", 12, 24), "Q03": ("V2", 28, 42),
    "Q04": ("V1", 0, 60), "Q05": ("V2", 47, 58),
}

Q05_ABLATION = [
    {"id": "A_full_original",
     "text": "Show a pedestrian walking left across the foreground after the bus and bicycle are gone."},
    {"id": "B_exact_minus_clause",
     "text": "Show a pedestrian walking left across the foreground."},
    {"id": "C_B_plus_parking_lot",
     "text": "Show a pedestrian walking left across the foreground of a parking lot."},
    {"id": "D_pedestrian_parking_lot",
     "text": "Show a pedestrian walking in a parking lot."},
]


def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run([PY, "main.py", *args], cwd=ROOT, env=ENV, check=True,
                   stdout=subprocess.DEVNULL)


def correct(answer):
    vid, lo, hi = EXPECTED[answer["id"]]
    return answer["video_id"] == vid and lo <= answer["time_s"] <= hi


def main():
    results = {}
    for mode in ("centre", "letterbox", "tiles"):
        index_dir = Path(f"/tmp/ai2see-index-{mode}")
        out_dir = Path(f"/tmp/ai2see-out-{mode}")
        out_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        run("index", "--videos", "videos", "--out", str(index_dir),
            "--preprocess", mode)
        index_s = time.perf_counter() - started
        config = json.loads((index_dir / "config.json").read_text())

        entry = {"index_wall_s": round(index_s, 1),
                 "indexing_time_s": config["indexing_time_s"],
                 "decode_sample_time_s": config["decode_sample_time_s"],
                 "embed_time_s": config["embed_time_s"],
                 "index_bytes": config["index_bytes"],
                 "embeddings_file_bytes": config["embeddings_file_bytes"],
                 "thumbnails_bytes": config["thumbnails_bytes"]}
        for label, extra in (("smoothing_on", []),
                             ("smoothing_off", ["--no-smoothing"])):
            run("search", "--index", str(index_dir), "--queries", "queries.json",
                "--out", str(out_dir / f"answers_{label}.json"), *extra)
            answers = json.loads((out_dir / f"answers_{label}.json").read_text())
            metrics = json.loads((out_dir / "metrics.json").read_text())
            entry[label] = {
                "answers": answers,
                "correct": {a["id"]: correct(a) for a in answers},
                "n_correct": sum(correct(a) for a in answers),
                "margins": {p["id"]: p["margin_to_separated_runner_up"]
                            for p in metrics["picks"]},
                "warm_latency_s": metrics["warm_query_latency_s_for_all_queries"],
            }
        # Exact Q05 ablation on this mode's index.
        ablation_q = out_dir / "q05_ablation_queries.json"
        ablation_q.write_text(json.dumps(Q05_ABLATION))
        run("search", "--index", str(index_dir), "--queries", str(ablation_q),
            "--out", str(out_dir / "q05_ablation_answers.json"))
        entry["q05_ablation"] = json.loads(
            (out_dir / "q05_ablation_answers.json").read_text())
        results[mode] = entry
        print(mode, "correct(smoothing on):",
              entry["smoothing_on"]["n_correct"], "/5",
              [(a["id"], a["video_id"], a["time_s"], a["score"])
               for a in entry["smoothing_on"]["answers"]], flush=True)

    # Temporal-order mode on the tiles index (separate switchable experiment).
    out_dir = Path("/tmp/ai2see-out-tiles")
    run("search", "--index", "/tmp/ai2see-index-tiles", "--queries",
        "queries.json", "--out", str(out_dir / "answers_temporal.json"),
        "--temporal-mode", "order")
    temporal_answers = json.loads((out_dir / "answers_temporal.json").read_text())
    temporal_metrics = json.loads((out_dir / "metrics.json").read_text())
    results["temporal_order_on_tiles"] = {
        "answers": temporal_answers,
        "correct": {a["id"]: correct(a) for a in temporal_answers},
        "n_correct": sum(correct(a) for a in temporal_answers),
        "picks": temporal_metrics["picks"],
    }
    print("temporal:", [(a["id"], a["video_id"], a["time_s"], a["score"])
                        for a in temporal_answers])

    out = Path(__file__).with_name("preprocess_comparison.json")
    out.write_text(json.dumps(results, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()
