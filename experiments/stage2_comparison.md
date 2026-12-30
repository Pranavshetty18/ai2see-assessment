# Stage 2 comparison: frozen letterbox baseline vs zoom

| Q | Baseline | Verdict | Zoom | Verdict | Winning view |
|---|---|---|---|---|---|
| Q01 | V1 46.5s | correct | V1 25.0s | correct | motion [0.1182, 0.0741, 0.4646, 0.6898] |
| Q02 | V2 19.0s | correct | V2 19.0s | correct | grid [0.3255, 0.3796, 0.6745, 1.0] |
| Q03 | V2 31.0s | correct (weak frame) | V2 31.0s | correct (weak frame) | motion [0.0, 0.3556, 0.3026, 0.8935] |
| Q04 | V1 10.0s | correct | V1 25.0s | correct (person on pink bench) | motion [0.1182, 0.0741, 0.4646, 0.6898] |
| Q05 | V2 51.0s | correct | V2 51.5s | correct (pedestrian, bus gone from foreground) | grid [0.3255, 0.3796, 0.6745, 1.0] |
| Q06 | V1 28.5s | correct (camo backpack on black bench, right side) | V1 27.0s | correct frame (backpack on bench; winning box is wrong region) | grid [0.3255, 0.3796, 0.6745, 1.0] |
| Q07 | V2 51.0s | correct (hydrant far left on grass, tiny) | V2 24.5s | correct frame (hydrant far left; winning box is wrong region) | grid [0.651, 0.3796, 1.0, 1.0] |
| Q08 | V3 2.0s | correct (dispensers on table by bleachers) | V3 22.0s | correct | motion [0.1604, 0.4324, 0.4797, 1.0] |
| Q09 | V4 5.0s | correct (snack packets on table by lockers) | V4 58.5s | correct | motion [0.4458, 0.5998, 0.6021, 0.8797] |
| Q10 | V3 6.0s | correct (red top left of chair block) | V3 7.5s | correct (red top left of chair block) | motion [0.1766, 0.3843, 0.5229, 1.0] |
| Q11 | V1 4.5s | WRONG (V1 man walking; no bun/green shoes/bending over bag) | V4 57.5s | PARTIAL (right person/video V4, but standing at 57.5s; bending over bag happens ~28-34s) | motion [0.4458, 0.5998, 0.6021, 0.8797] |
| Q12 | V3 6.5s | WRONG (light-blue person centre court, not at drink table) | V3 54.0s | correct (person at drink table reaching, V3 54s) | grid [0.0, 0.3796, 0.349, 1.0] |
| Q13 | V1 36.5s | WRONG (V1 waiting area; snack table is in V4) | V4 51.0s | PARTIAL (right person/video V4, but already standing at 51s; getting up happens ~10-12s) | grid [0.3271, 0.3797, 0.6734, 1.0] |

## Cost

```json
{
  "baseline_indexing_s": 94.486,
  "zoom_indexing_s": 822.677,
  "baseline_index_bytes": 7348972,
  "zoom_index_bytes": 17095988,
  "baseline_views": 480,
  "zoom_views": 5261,
  "zoom_views_by_kind": {
    "full": 480,
    "grid": 2880,
    "motion": 1901
  },
  "baseline_warm_latency_s": 1.6211,
  "zoom_warm_latency_s": 1.5275
}
```

Top-5 separated evidence frames per query, before and after, are in stage2_comparison.json.