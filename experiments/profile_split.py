#!/usr/bin/env python3
"""Profile embed cost + estimate place/event split view counts.

- Embed throughput by batch size and torch thread count (real CLIP, CPU).
- Preprocess: PIL resize of 1080p crop vs cv2.INTER_AREA downscale first.
- Changed-tile estimate: fraction of 2x3 grid tiles whose mean abs diff
  vs the last *embedded* tile exceeds a threshold (video-compression
  style reuse). Motion-crop dedup estimate: crops with IoU>0.7 to a crop
  embedded in the previous sampled frame of the same video.
These counts estimate split-mode embedded views without re-embedding.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as M  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    _e, _f, config, _v = M.load_index(ROOT / "index")
    backend = M.make_backend("clip", config["model"], config["model_revision"])
    import torch
    frame = next(iter(M.sample_video(ROOT / "videos" / "V3.mp4", 2.0)))[1]
    views = [v["image"] for v in M.preprocess_views(frame, "zoom")]
    imgs = (views * 12)[:128]
    profile = {}
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        for batch in (16, 32, 64):
            backend.embed_images(imgs[:batch], batch=batch)  # warm
            t0 = time.perf_counter()
            backend.embed_images(imgs, batch=batch)
            dt = time.perf_counter() - t0
            profile[f"threads{threads}_batch{batch}"] = {
                "s_for_128_views": round(dt, 3),
                "ms_per_view": round(dt / 128 * 1000, 1)}
            print(threads, batch, profile[f"threads{threads}_batch{batch}"])
    torch.set_num_threads(4)

    crop = frame.crop(M.grid_tile_boxes(frame.width, frame.height)[0])
    for name, fn in [("pil_bicubic_670_to_224",
                      lambda: crop.resize((224, 224), Image.BICUBIC)),
                     ("cv2_inter_area_then_pil",
                      lambda: Image.fromarray(cv2.resize(
                          np.asarray(crop), (224, 224),
                          interpolation=cv2.INTER_AREA)))]:
        t0 = time.perf_counter()
        for _ in range(200):
            fn()
        profile[name] = {"ms_per_crop": round((time.perf_counter() - t0) / 200 * 1000, 2)}
        print(name, profile[name])

    # Changed-tile + motion dedup counts per video (decode only).
    split_counts = {}
    for vid in ("V1", "V2", "V3", "V4"):
        path = ROOT / "videos" / f"{vid}.mp4"
        stack, frames = [], []
        for _t, image in M.sample_video(path, 2.0):
            frames.append(image)
            stack.append(np.asarray(image.resize((480, 270))))
        background = np.median(np.stack(stack), axis=0).astype(np.uint8)
        last_tile = [None] * 6
        changed = {thr: 0 for thr in (2.0, 4.0, 8.0)}
        motion_total = motion_kept = 0
        prev_motion = []
        for image in frames:
            small = np.asarray(image.resize((480, 270))).astype(np.float32)
            for ti, box in enumerate(M.grid_tile_boxes(480, 270)):
                tile = small[box[1]:box[3], box[0]:box[2]]
                for thr in changed:
                    if last_tile[ti] is None or np.abs(tile - last_tile[ti]).mean() > thr:
                        changed[thr] += 1
                if last_tile[ti] is None or np.abs(tile - last_tile[ti]).mean() > 4.0:
                    last_tile[ti] = tile
            boxes = M.motion_crop_boxes(image, background)
            motion_total += len(boxes)
            kept = [b for b in boxes
                    if all(M._iou(b, p) <= 0.7 for p in prev_motion)]
            motion_kept += len(kept)
            prev_motion = boxes
        split_counts[vid] = {"frames": len(frames), "grid_tiles_total": len(frames) * 6,
                             "grid_changed": changed,
                             "motion_total": motion_total,
                             "motion_after_iou_dedup": motion_kept}
        print(vid, split_counts[vid])
    totals = {
        "full": sum(c["frames"] for c in split_counts.values()),
        "grid_changed_thr4": sum(c["grid_changed"][4.0] for c in split_counts.values()),
        "motion_dedup": sum(c["motion_after_iou_dedup"] for c in split_counts.values()),
        "place_grid_on_background": 6 * len(split_counts),
    }
    totals["split_embedded_estimate"] = (totals["full"] + totals["grid_changed_thr4"]
                                         + totals["motion_dedup"])
    totals["zoom_embedded"] = config["views_total"]
    print("totals", totals)
    (ROOT / "experiments" / "profile_split.json").write_text(json.dumps(
        {"profile": profile, "split_counts": split_counts, "totals": totals},
        indent=2, default=str))


if __name__ == "__main__":
    main()
