#!/usr/bin/env python3
"""Stage 4 repeated-search benchmark: baseline vs final, same protocol.

Bottleneck chosen: repeated search. Every query re-embeds its
verification sub-prompts (contrast swaps, decoys, transition poses,
anchors) and verification images with CLIP; on this CPU the default
4 torch threads oversubscribe (measured: 8 text prompts 0.87 s at
4 threads vs 0.43 s at 2). Final system caps threads at 2 and caches
exact prompt embeddings + the loaded index + median thumbnails
in-process (verification images are never cached).

Protocol, identical for both systems, each in a fresh subprocess:
same device, same zoom index, same 24 public queries, same
resolution policy. Cold start = import + backend load + index load
+ first query answer. Then one warm-up pass of the full list, then
three timed passes; queries are timed individually (one
search_index call per query, verification included, GPU synchronised
before timing reads). Final additionally reports a cache-cold pass
(caches cleared) so the non-cache part of the speedup is visible.
Baseline config = Stage 3 submitted (transition+rejection, temporal
off, default threads, no caches). Final config = Stage 4 defaults
(temporal order + transition + rejection, 2 threads, caches); the
final system does strictly more work per temporal query.
"""
import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(system):
    if system == "baseline":
        path = ROOT / "experiments/stage4_baseline/main_baseline.py"
    else:
        path = ROOT / "main.py"
    spec = importlib.util.spec_from_file_location(f"main_{system}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_system(system):
    t_start = time.perf_counter()
    mod = load_module(system)
    queries = json.loads((ROOT / "queries_all24.json").read_text())
    backend = mod.make_backend("clip")
    temporal = "order" if system == "final" else "off"

    def one_query(q):
        t0 = time.perf_counter()
        answers, _picks = mod.search_index(
            ROOT / "index", [q], backend, True, temporal, "auto",
            None, "auto")
        if hasattr(backend, "sync"):
            backend.sync()
        return time.perf_counter() - t0, answers[0]

    _lat, first = one_query(queries[0])
    cold_start_s = time.perf_counter() - t_start

    def full_pass():
        lat, ans = {}, []
        for q in queries:
            lat[q["id"]], a = one_query(q)
            ans.append(a)
        return lat, ans

    full_pass()  # warm-up
    passes, answers = [], None
    for _ in range(3):
        lat, answers = full_pass()
        passes.append(lat)
    all_lat = [t for p in passes for t in p.values()]
    result = {
        "system": system,
        "device": backend.device,
        "torch_threads": getattr(backend, "threads", "default (4)"),
        "temporal_mode": temporal,
        "cold_start_s": round(cold_start_s, 3),
        "warm_pass_totals_s": [round(sum(p.values()), 3) for p in passes],
        "per_query_median_s": round(statistics.median(all_lat), 4),
        "per_query_p95_s": round(
            sorted(all_lat)[int(0.95 * len(all_lat)) - 1], 4),
        "per_query_s": {q["id"]: [round(p[q["id"]], 4) for p in passes]
                        for q in queries},
        "answers": answers,
    }
    if system == "final":
        mod.clear_search_caches()
        lat, _ = full_pass()  # cache-cold: prompt/index/thumb caches empty
        result["cache_cold_pass_total_s"] = round(sum(lat.values()), 3)
        result["cache_cold_per_query_median_s"] = round(
            statistics.median(lat.values()), 4)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=("baseline", "final"))
    args = ap.parse_args()
    if args.system:
        print(json.dumps(run_system(args.system)))
        return
    results = {}
    for system in ("baseline", "final"):
        out = subprocess.run(
            [sys.executable, __file__, "--system", system],
            capture_output=True, text=True, cwd=ROOT, check=True)
        results[system] = json.loads(out.stdout.strip().splitlines()[-1])
    config = json.loads((ROOT / "index/config.json").read_text())
    index_bytes = sum(p.stat().st_size for p in (ROOT / "index").rglob("*")
                      if p.is_file())
    results["index"] = {
        "frames_processed": config["frames_processed"],
        "views_total": config["views_total"],
        "indexing_time_s": config["indexing_time_s"],
        "index_bytes_config": config["index_bytes"],
        "index_bytes_on_disk": index_bytes,
        "preprocess": config["preprocess"],
    }
    results["caching_disclosure"] = (
        "Final: in-process exact-prompt text-embedding cache, index-load "
        "cache, median-thumbnail cache persist across warm passes; "
        "verification images re-embedded every query every pass; "
        "nothing cached across processes. Baseline: median-thumbnail "
        "cache only (pre-existing). Cache-cold final pass reported "
        "separately.")
    (ROOT / "experiments/stage4_benchmark.json").write_text(
        json.dumps(results, indent=2))
    b, f = results["baseline"], results["final"]
    print(f"baseline median {b['per_query_median_s']}s p95 "
          f"{b['per_query_p95_s']}s cold {b['cold_start_s']}s passes "
          f"{b['warm_pass_totals_s']}")
    print(f"final    median {f['per_query_median_s']}s p95 "
          f"{f['per_query_p95_s']}s cold {f['cold_start_s']}s passes "
          f"{f['warm_pass_totals_s']} cache-cold pass "
          f"{f['cache_cold_pass_total_s']}s")


if __name__ == "__main__":
    main()
