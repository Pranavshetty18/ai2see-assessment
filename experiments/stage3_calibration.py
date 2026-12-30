#!/usr/bin/env python3
"""Stage 3 calibration on Q01-Q13 only (+ synthetic detail-swapped absents).

Threshold rule (chosen without Q14-Q20): keep every genuine calibration
query -- threshold just below the lowest genuine calibration score.
Leave-one-source-query-out (LOO) scores are also computed and reported:
they are far lower for Q05/Q12/Q13, showing the small-sample fit is
unstable; a threshold keeping every LOO genuine score would reject
almost no synthetic absents, so that trade-off is published, not hidden.
Veto threshold likewise sits below the weakest genuine calibration fact.
Q14-Q20 and fresh queries are never used here.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as M
ROOT = Path(__file__).resolve().parent.parent

def fit(X, y, names):
    center, scale = X.mean(0), X.std(0); scale[scale == 0] = 1
    Z = (X - center) / scale
    w, b = np.zeros(len(names)), 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / len(y) + 1.0 * w / len(y); gb = np.mean(p - y)
        w -= 0.5 * gw; b -= 0.5 * gb
        for i, n in enumerate(names):
            if n not in ("margin", "peak_above_median", "duration_frac"):
                w[i] = max(w[i], 0.0)
    return w, b, center, scale

def main():
    _e, _f, config, _v = M.load_index(ROOT / "index")
    backend = M.make_backend("clip", config["model"], config["model_revision"])
    cal_q = json.loads((ROOT / "queries_all.json").read_text())
    synth_q = [{"id": q["id"] + "-swap", "text": M.contrast_swap(q["text"])}
               for q in cal_q]
    def picks(qs):
        return M.search_index(ROOT / "index", qs, backend,
                              transition_mode="auto",
                              rejection_mode="auto")[1]
    cal_picks, synth_picks = picks(cal_q), picks(synth_q)
    names = list(M.REJECTION_FEATURES)
    X = np.array([[p["rejection"]["features"][n] for n in names]
                  for p in cal_picks + synth_picks], float)
    y = np.array([1] * 13 + [0] * 13, float)
    w, b, center, scale = fit(X, y, names)
    scores = ((X - center) / scale) @ w
    loo = []
    for i in range(13):
        mask = np.ones(26, bool); mask[i] = mask[i + 13] = False
        w2, _b2, c2, s2 = fit(X[mask], y[mask], names)
        loo.append(float(((X[i] - c2) / s2) @ w2))
    threshold = float(np.min(scores[:13]) - 0.01)
    genuine_weakest = [p["rejection"]["weakest_fact"] for p in cal_picks]
    synth_weakest = [p["rejection"]["weakest_fact"] for p in synth_picks]
    veto = float(min(v for v in genuine_weakest if v is not None) - 0.005)
    veto = round(veto, 3)
    def decisions(thr, veto_thr):
        kept = sum(1 for s, wk in zip(scores[:13], genuine_weakest)
                   if s >= thr and (wk is None or wk > veto_thr))
        rej = sum(1 for s, wk in zip(scores[13:], synth_weakest)
                  if s < thr or (wk is not None and wk <= veto_thr))
        return int(kept), int(rej)
    curve = []
    for thr in [-0.10, -0.50, -0.75, threshold, min(loo)]:
        k, r = decisions(thr, veto)
        curve.append({"threshold": round(float(thr), 3),
                      "genuine_kept": f"{k}/13",
                      "synthetic_rejected": f"{r}/13",
                      "balanced_avg": round((k + r) / 26, 3)})
    print("present scores:", [round(float(s), 3) for s in scores[:13]])
    print("synthetic scores:", [round(float(s), 3) for s in scores[13:]])
    print("LOO genuine scores:", [round(s, 3) for s in loo])
    print("genuine weakest facts:", genuine_weakest)
    print("synthetic weakest facts:", synth_weakest)
    print(f"threshold (keep every genuine calibration) = {threshold:.4f}")
    print(f"veto threshold = {veto}")
    print("trade-off curve:", curve)
    for n, wi, c, s in zip(names, w, center, scale):
        print(f"{n}: weight={wi:.4f} center={c:.4f} scale={s:.4f}")
    out = {"features": names,
           "weights": {n: round(float(wi), 4) for n, wi in zip(names, w)},
           "center": {n: round(float(c), 4) for n, c in zip(names, center)},
           "scale": {n: round(float(s), 4) for n, s in zip(names, scale)},
           "threshold": round(threshold, 4), "veto_threshold": veto,
           "threshold_rule": "just below lowest genuine calibration score",
           "calibration_present_scores": [round(float(s), 3) for s in scores[:13]],
           "synthetic_absent_scores": [round(float(s), 3) for s in scores[13:]],
           "loo_genuine_scores": [round(s, 3) for s in loo],
           "genuine_weakest_facts": genuine_weakest,
           "synthetic_weakest_facts": synth_weakest,
           "tradeoff_curve": curve, "synthetic_queries": synth_q}
    (ROOT / "experiments" / "stage3_calibration.json").write_text(
        json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
