#!/usr/bin/env python3
"""Erase test + empty-room subtraction for the winning view of each query.

For each pick: re-embed (a) the winning crop, (b) the same crop with the
median-background ("empty room") pasted over it, (c) the same crop
blurred/flat-filled. If cos(query, crop) barely drops under (b)/(c), the
winning box was not the evidence (scene texture matched instead).
cos(query,crop) - cos(query,empty crop) is also the empty-room
subtraction score proposed for motion crops / Stage 3 rejection.
Static objects are part of the median background, so (b) cannot erase
them -- that is what the blur/flat fill (c) is for; both are reported.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as M  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def frame_at(video: Path, time_s: float) -> Image.Image:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"no frame {video} @{time_s}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def median_background(video: Path) -> Image.Image:
    stack = []
    for _t, image in M.sample_video(video, 2.0):
        stack.append(np.asarray(image.resize(
            (480, max(1, round(480 * image.height / image.width))))))
    bg = np.median(np.stack(stack), axis=0).astype(np.uint8)
    return Image.fromarray(bg)


def main():
    metrics = json.loads((ROOT / "metrics.json").read_text())
    queries = {q["id"]: q["text"]
               for q in json.loads((ROOT / "queries_all.json").read_text())}
    _e, _f, config, _v = M.load_index(ROOT / "index")
    backend = M.make_backend("clip", config["model"], config["model_revision"])
    backgrounds, rows = {}, []
    for pick in metrics["picks"]:
        vid, t = pick["video_id"], pick["time_s"]
        box = pick["winning_view"]["box"]
        if vid not in backgrounds:
            backgrounds[vid] = median_background(ROOT / "videos" / f"{vid}.mp4")
        frame = frame_at(ROOT / "videos" / f"{vid}.mp4", t)
        w, h = frame.size
        px = (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))
        crop = frame.crop(px).resize((224, 224), Image.BICUBIC)
        bg_full = backgrounds[vid].resize((w, h), Image.BICUBIC)
        empty = bg_full.crop(px).resize((224, 224), Image.BICUBIC)
        flat = Image.new("RGB", (224, 224),
                         tuple(int(c) for c in np.asarray(crop).reshape(-1, 3).mean(0)))
        blurred = crop.filter(ImageFilter.GaussianBlur(12))
        text_emb = backend.embed_texts([queries[pick["id"]]])
        img_emb = backend.embed_images([crop, empty, flat, blurred])
        cos = (text_emb @ img_emb.T)[0]
        row = {"id": pick["id"], "video_id": vid, "time_s": t,
               "winning_kind": pick["winning_view"]["kind"], "box": box,
               "cos_crop": round(float(cos[0]), 4),
               "cos_empty_room": round(float(cos[1]), 4),
               "cos_flat_fill": round(float(cos[2]), 4),
               "cos_blurred": round(float(cos[3]), 4),
               "erase_drop_empty": round(float(cos[0] - cos[1]), 4),
               "erase_drop_blur": round(float(cos[0] - cos[3]), 4),
               "empty_room_subtraction": round(float(cos[0] - cos[1]), 4)}
        rows.append(row)
        print(row)
    (ROOT / "experiments" / "erase_empty_test.json").write_text(
        json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
