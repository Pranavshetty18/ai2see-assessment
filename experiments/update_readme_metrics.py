#!/usr/bin/env python3
"""Regenerate the README metrics table from metrics.json (+ median indexing).

Run after a fresh index/search so README numbers can never drift from the
recorded JSON:  python experiments/update_readme_metrics.py
"""
import json, pathlib, re
root = pathlib.Path(__file__).resolve().parent.parent
m = json.loads((root / "metrics.json").read_text())
median = {}
mp = root / "experiments" / "indexing_median.json"
if mp.exists():
    median = json.loads(mp.read_text())
runs = m.get("warm_query_latency_runs_s", [])
lat = m["warm_query_latency_s_for_all_queries"]
rows = [
    ("Model / weights", f"`{m['model']}` @ `{m['model_revision'][:8]}…`, Transformers CLIP"),
    ("Device", m["device"].upper()),
    ("Frames processed", f"{m['frames_processed']} (120 per clip at 2 fps, 2 clips × 60 s, 1920×1080@30)"),
    ("Index size", f"{m['index_bytes']:,} bytes (embeddings {m['embeddings_file_bytes']:,}; thumbnails {m['thumbnails_bytes']:,})"),
    ("Indexing time (this run)", f"{m['indexing_time_s']:.1f} s (excludes weight download)"),
]
if median:
    rows.append(("Indexing time, median of 3 runs",
                 "; ".join(f"{k} {v['median_s']:.1f} s (runs {v['runs_s']})"
                           for k, v in median.items())))
rows.append(("Warm query latency (all 5 queries)",
             f"{lat:.4f} s median of 3 warm runs {runs} (~{lat/5*1000:.0f} ms/query)"))
table = "| Item | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)
readme = root / "README.md"
s = readme.read_text()
s2 = re.sub(r"<!-- METRICS_TABLE_START -->.*?<!-- METRICS_TABLE_END -->",
            f"<!-- METRICS_TABLE_START -->\n{table}\n<!-- METRICS_TABLE_END -->",
            s, flags=re.S)
assert s2 != s or table in s, "metrics markers not found in README"
readme.write_text(s2)
print(table)
