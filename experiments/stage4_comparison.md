# Stage 4 comparison (baseline = Stage 3 system, temporal off)

Baseline preserved in `experiments/stage4_baseline/` (answers, metrics,
contact sheet, `main_baseline.py`), run before any Stage 4 code change
on the same zoom index and all 24 queries. Final run: plain defaults
`python main.py search --index index --queries queries_all24.json
--out answers.json`.

| Query | Baseline | Final | Eye verdict |
|---|---|---|---|
| Q05 | V2 51.5 s | V2 51.5 s | Correct; fg anchor runs bus 14-21.5, bicycle 30.5-34.5 |
| Q21 | V2 51.5 s | V2 51.5 s | Correct, dark pedestrian left of red SUV |
| Q22 | V2 20.5 s | V2 20.5 s | Correct, bus before cyclist (anchor run 30.5-34) |
| Q23 | V4 30.5 s | V4 57.5 s | Baseline wrong (anchor moment); final upright at snack table |
| Q24 | V3 54.5 s | V3 54.5 s | Correct frame; anchor unresolved, logged |

Q01-Q20 picks identical to baseline. Q14/Q16/Q18 NOT_FOUND correct,
Q20 false FOUND unchanged. Benchmark: `stage4_benchmark.json`
(median 1.984 -> 0.487 s/query, p95 2.811 -> 0.590 s, cache-cold
final pass 30.2 s, cold start 11.09 vs 15.90 s).
