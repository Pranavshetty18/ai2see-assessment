#!/usr/bin/env python3
"""Semantic video retrieval baseline (AI2See Stage 1, refined).

Index once, query many times:

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

Design in one paragraph
-----------------------
Frames are sampled at 2 fps and embedded with CLIP. Because the stock HF CLIP
processor resizes the short side to 224 then *centre-crops*, a 16:9 frame
loses ~44% of its width before embedding; ``--preprocess`` therefore offers
``centre`` (stock behaviour), ``letterbox`` (whole frame, padded to square)
and ``tiles`` (3 overlapping square tiles, max score across tiles).
Stage 2 adds ``zoom`` (full + 2x3 grid + motion crops, per-kind z fusion)
and ``split`` (same views, embeddings reused for unchanged tiles /
duplicate motion crops). Zoom is the Stage 4 default (see
DEFAULT_PREPROCESS below); letterbox remains switchable and much
cheaper to index. Embeddings are L2-normalised and saved
(``index.npz`` + ``metadata.json`` + thumbnails + ``config.json`` with model
revision, package versions, video SHA-256 and every preprocessing choice).
A query is cleaned (leading "Find/Show" removed), embedded under three prompt
templates whose embeddings are averaged, and scored by cosine similarity
(fused per-kind z in zoom/split modes; raw winning-view cosine is recorded
in metrics.json), lightly smoothed over neighbouring sampled frames of
the same video (0.25/0.5/0.25; ``--no-smoothing`` disables). The reported
``score`` is a ranking score, not a probability.
``--transition-mode auto`` (default) adds a before/after pose-change
curve for action verbs (getting up, bending). Stage 3 adds
``--rejection-mode auto`` (default): a candidate pick must survive
contrast/erase/joint-evidence checks (see rejection_features) or the
answer is ``{"id": ..., "status": "NOT_FOUND"}``. Stage 4 makes the
measured configuration the default (zoom index, temporal order,
transition, rejection) so the same two commands run the full system on
a new collection; every stage remains switchable off for ablation.

Backends are explicit, never silent: default is Transformers CLIP; the
open_clip LAION weights are a *different model* and are used only with
``--backend open-clip``; the colour-histogram smoke-test backend only with
``--backend fallback``. Search refuses to run if the requested backend/model
differs from the one recorded in the index config.

``--temporal-mode order`` (Stage 4, default): parses "X after/before Y",
"After Y, show X", gone/appears anchor events and foreground regions;
chooses the one video where target+anchor evidence jointly peak
(same-video constraint), finds the anchor interval from a contrast
score-vs-time curve in that video, and ranks the target only at times
satisfying the order. A weak anchor curve is reported unresolved and
no cutoff is invented. Direction words (walking left) get a
median-background diff-centroid track diagnostic in metrics.

Only Python + PyTorch + OpenCV + Transformers are used. No TensorRT, Jetson,
DeepStream or ROS.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import platform
import re
import sys
import textwrap
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
PROMPT_TEMPLATES = ("{}", "a video frame showing {}", "a surveillance camera view of {}")
DEFAULT_MODEL = "openai/clip-vit-base-patch32"
# Pinned HF revision of DEFAULT_MODEL used for the recorded Stage 1 run.
DEFAULT_MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SMOOTHING_KERNEL = (0.25, 0.5, 0.25)
PREPROCESS_MODES = ("centre", "letterbox", "tiles", "zoom", "split")
# Stage 4 default is zoom: rejection (Stage 3) and temporal order
# (Stage 4) were calibrated/measured on zoom views, and the submitted
# two commands must reproduce the full system on a new collection.
# Letterbox remains switchable (--preprocess letterbox) and is still
# the right choice when indexing time matters more than small objects:
# zoom gained only 1 strict query for ~8.7x indexing time in Stage 2.
DEFAULT_PREPROCESS = "zoom"
ZOOM_FULL_WEIGHT = 0.45   # scene/large/temporal queries
ZOOM_VIEW_WEIGHT = 0.55
DETAIL_ZOOM_WEIGHT = 0.90  # colour/attribute-detail queries: trust zoom
# Colour/pattern words signal detail that letterboxing shrinks below a
# CLIP patch (green shoes, orange packets); scene queries have none.
DETAIL_CUES = {"red", "pink", "orange", "yellow", "green", "blue",
               "purple", "brown", "black", "white", "silver", "gold",
               "grey", "gray", "navy", "beige", "cream", "tan", "maroon",
               "teal", "turquoise", "olive", "magenta", "cyan", "violet",
               "indigo", "khaki", "burgundy", "lavender", "mint", "peach",
               "coral", "amber", "bronze", "copper", "charcoal", "ivory",
               "camouflage", "striped", "spotted", "plaid"}
MAX_MOTION_CROPS = 4
BACKEND_ALIASES = {"clip": "transformers-clip", "open-clip": "open-clip",
                   "fallback": "fallback-colour-histogram"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def json_safe(obj):
    """Recursively make obj strict-JSON safe: non-finite floats -> None.

    ``json.dumps`` otherwise emits ``-Infinity``/``NaN``, which strict
    JSON parsers reject (found in experiments/impossible/metrics.json,
    where an unsatisfiable order left every score at -inf).
    """
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dumps_json(obj, **kw) -> str:
    return json.dumps(json_safe(obj), allow_nan=False, **kw)


def clean_query(text: str) -> str:
    """CLIP was trained on captions, not commands: drop leading imperatives."""
    t = " ".join(str(text).strip().split())
    t = re.sub(r"^(please\s+)?(find|show|locate|identify)\s+", "", t, flags=re.I)
    t = t.rstrip(".")
    return t[:1].lower() + t[1:] if t else t


def smooth_scores(scores: np.ndarray, video_ids: list[str]) -> np.ndarray:
    """0.25/0.5/0.25 smoothing within each video, in stored (time) order."""
    out = np.array(scores, dtype=np.float64, copy=True)
    n = len(scores)
    for i in range(n):
        total, weight = SMOOTHING_KERNEL[1] * scores[i], SMOOTHING_KERNEL[1]
        if i > 0 and video_ids[i - 1] == video_ids[i]:
            total += SMOOTHING_KERNEL[0] * scores[i - 1]
            weight += SMOOTHING_KERNEL[0]
        if i + 1 < n and video_ids[i + 1] == video_ids[i]:
            total += SMOOTHING_KERNEL[2] * scores[i + 1]
            weight += SMOOTHING_KERNEL[2]
        out[i] = total / weight
    return out


def grid_tile_boxes(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """2 rows x 3 cols of overlapping square tiles, side 62% of min(w, h).

    Unlike the Stage 1 ``tiles`` mode (full-height tiles, same scale as a
    centre crop), these are a real zoom: a 1920x1080 frame gives 670px
    tiles, so an object is ~2.9x larger in the 224px CLIP input than in
    the letterboxed full frame. Tiles overlap and cover every corner.
    """
    side = max(1, int(round(min(w, h) * 0.62)))
    xs = [round(v) for v in np.linspace(0, max(0, w - side), 3)]
    ys = [round(v) for v in np.linspace(0, max(0, h - side), 2)]
    return [(x, y, x + side, y + side) for y in ys for x in xs]


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union else 0.0


def motion_crop_boxes(image: Image.Image,
                      background_gray: np.ndarray | None,
                      max_crops: int = MAX_MOTION_CROPS
                      ) -> list[tuple[int, int, int, int]]:
    """Boxes around what changed vs the video's median background.

    Fixed surveillance cameras make this cheap and explainable: median
    frame = empty scene (anything present >half the clip is background),
    absdiff + threshold + morphology = moving/new blobs. Each blob gets
    a padded square crop (context included, min side 28% of frame height
    so a person is not cropped to a torso). Static small objects produce
    no motion box by design; the grid tiles cover those. Returns [] when
    no background is available.
    """
    if background_gray is None:
        return []
    import cv2

    w, h = image.size
    rgb = np.asarray(image)
    bg = background_gray
    if bg.ndim == 2:  # grey background: replicate channels
        bg = np.repeat(bg[:, :, None], 3, axis=2)
    if bg.shape[:2] != rgb.shape[:2]:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    # Colour diff, not grey: a red top / green shoes can match the
    # background in luminance while differing strongly in one channel.
    diff = cv2.absdiff(rgb, bg).max(axis=2)
    mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(w * h)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (0.0005 * frame_area <= area <= 0.15 * frame_area):
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        side = int(min(max(bw, bh) * 1.8, 0.28 * min(w, h) * 2.2))
        side = max(side, int(0.28 * min(w, h)))
        side = min(side, w, h)
        cx, cy = x + bw // 2, y + bh // 2
        x0 = min(max(0, cx - side // 2), w - side)
        y0 = min(max(0, cy - side // 2), h - side)
        candidates.append((area, (x0, y0, x0 + side, y0 + side)))
    candidates.sort(key=lambda c: -c[0])
    kept: list[tuple[int, int, int, int]] = []
    for _area, box in candidates:
        if all(_iou(box, k) <= 0.45 for k in kept):
            kept.append(box)
        if len(kept) >= max_crops:
            break
    return kept


def _letterbox(image: Image.Image) -> Image.Image:
    w, h = image.size
    scale = 224 / max(w, h)
    resized = image.resize((round(w * scale), round(h * scale)),
                           Image.BICUBIC)
    canvas = Image.new("RGB", (224, 224), (0, 0, 0))
    canvas.paste(resized, ((224 - resized.width) // 2,
                           (224 - resized.height) // 2))
    return canvas


def preprocess_views(image: Image.Image, mode: str,
                     background_gray: np.ndarray | None = None) -> list[dict]:
    """Views of one frame: [{image, box (normalised xyxy), kind}].

    centre:    frame unchanged; CLIP processor centre-crops (~44% width
               lost on 16:9). Kind ``full``.
    letterbox: whole frame padded to square; nothing cropped, objects
               shrink. Kind ``full``. (Frozen Stage 1 baseline.)
    tiles:     3 full-height square tiles, max score (Stage 1 mode).
    zoom:      Stage 2. Letterbox full frame (scene context) + 2x3 grid
               tiles (static small objects, real zoom) + up to 4 motion
               crops vs the median background (people/actions). Search
               fuses per-kind robust-z scores, so the extra views cannot
               win merely by being more numerous (max-of-many inflation).
    """
    w, h = image.size

    def view(img, box, kind):
        return {"image": img,
                "box": [round(box[0] / w, 4), round(box[1] / h, 4),
                        round(box[2] / w, 4), round(box[3] / h, 4)],
                "kind": kind}

    if mode == "centre":
        return [view(image, (0, 0, w, h), "full")]
    if mode == "letterbox":
        return [view(_letterbox(image), (0, 0, w, h), "full")]
    if mode == "tiles":
        if w <= h:
            return [view(image, (0, 0, w, h), "grid")]
        starts = [0, (w - h) // 2, w - h]
        return [view(image.crop((x, 0, x + h, h)), (x, 0, x + h, h), "grid")
                for x in starts]
    if mode in ("zoom", "split"):
        # split = same logical views as zoom; cmd_index reuses embeddings
        # for unchanged grid tiles / duplicate motion crops (place/event
        # split: index the empty room once, then only what changes).
        views = [view(_letterbox(image), (0, 0, w, h), "full")]
        for box in grid_tile_boxes(w, h):
            crop = image.crop(box).resize((224, 224), Image.BICUBIC)
            views.append(view(crop, box, "grid"))
        for box in motion_crop_boxes(image, background_gray):
            crop = image.crop(box).resize((224, 224), Image.BICUBIC)
            views.append(view(crop, box, "motion"))
        return views
    raise ValueError(f"Unknown preprocess mode: {mode}")


def preprocess_image(image: Image.Image, mode: str) -> list[Image.Image]:
    """Back-compat wrapper: just the view images (no background)."""
    return [v["image"] for v in preprocess_views(image, mode)]


def package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for pkg in ("numpy", "Pillow", "opencv-python", "torch", "transformers",
                "huggingface-hub"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Embedding backends (explicit; no silent fallback between models)
# --------------------------------------------------------------------------- #
class TransformersClipBackend:
    """CLIP via Hugging Face Transformers, pinned model revision."""

    name = "transformers-clip"

    def __init__(self, model_id: str = DEFAULT_MODEL,
                 revision: str | None = DEFAULT_MODEL_REVISION):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self.threads = _cap_torch_threads(torch)
        self.model_id = model_id
        self.model_revision = revision
        self.device = "cpu"
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        # Download the pinned snapshot explicitly, then load ONLY from that
        # local directory. Loading by repo id lets Transformers probe for
        # optional files (e.g. model.safetensors, absent at this revision)
        # and can start a safetensors auto-conversion thread that hung on
        # exit in the first online run. local_files_only + use_safetensors
        # =False makes the load deterministic and offline after download.
        # Plain HTTPS download: the Xet transfer path failed through a
        # proxy in testing; the classic path is slower but robust.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id=model_id, revision=revision,
            allow_patterns=[
                "config.json", "preprocessor_config.json",
                "pytorch_model.bin", "tokenizer.json",
                "tokenizer_config.json", "vocab.json", "merges.txt",
                "special_tokens_map.json",
            ])
        self._model = CLIPModel.from_pretrained(
            local_dir, local_files_only=True,
            use_safetensors=False).to(self.device).eval()
        self._processor = CLIPProcessor.from_pretrained(
            local_dir, local_files_only=True)

    @staticmethod
    def _as_tensor(out):
        if hasattr(out, "pooler_output"):
            return out.pooler_output
        if hasattr(out, "image_embeds"):
            return out.image_embeds
        if hasattr(out, "text_embeds"):
            return out.text_embeds
        return out

    def sync(self) -> None:
        if self.device == "cuda":
            self._torch.cuda.synchronize()

    def embed_images(self, images: list[Image.Image], batch: int = 32) -> np.ndarray:
        torch = self._torch
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                part = images[i:i + batch]
                inputs = self._processor(images=part, return_tensors="pt").to(self.device)
                feats = self._as_tensor(self._model.get_image_features(**inputs))
                chunks.append(feats.float().cpu().numpy())
        return l2_normalise(np.concatenate(chunks, axis=0))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Prompt ensembling: all templates x texts in batched forward passes."""
        torch = self._torch
        prompts = [template.format(clean_query(t))
                   for template in PROMPT_TEMPLATES for t in texts]
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(prompts), 32):
                inputs = self._processor(
                    text=prompts[i:i + 32], return_tensors="pt",
                    padding=True, truncation=True).to(self.device)
                feats = self._as_tensor(self._model.get_text_features(**inputs))
                chunks.append(l2_normalise(feats.float().cpu().numpy()))
        per_template = np.concatenate(chunks, axis=0).reshape(
            len(PROMPT_TEMPLATES), len(texts), -1)
        return l2_normalise(np.mean(per_template, axis=0))


class OpenClipBackend:
    """open_clip ViT-B-32 LAION weights. A different model from the default;
    used only when explicitly requested with --backend open-clip."""

    name = "open-clip"
    model_id = "open_clip:ViT-B-32/laion2b_s34b_b79k"
    model_revision = None

    def __init__(self):
        import open_clip
        import torch

        self._torch = torch
        self.threads = _cap_torch_threads(torch)
        self.device = "cpu"
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        self._model = model.to(self.device).eval()
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer("ViT-B-32")

    def embed_images(self, images: list[Image.Image], batch: int = 32) -> np.ndarray:
        torch = self._torch
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                tensor = torch.stack(
                    [self._preprocess(im) for im in images[i:i + batch]]).to(self.device)
                chunks.append(self._model.encode_image(tensor).float().cpu().numpy())
        return l2_normalise(np.concatenate(chunks, axis=0))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        prompts = [template.format(clean_query(t))
                   for template in PROMPT_TEMPLATES for t in texts]
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(prompts), 32):
                tokens = self._tokenizer(prompts[i:i + 32]).to(self.device)
                chunks.append(l2_normalise(
                    self._model.encode_text(tokens).float().cpu().numpy()))
        per_template = np.concatenate(chunks, axis=0).reshape(
            len(PROMPT_TEMPLATES), len(texts), -1)
        return l2_normalise(np.mean(per_template, axis=0))


class FallbackBackend:
    """Colour-histogram smoke-test backend. NOT semantic; never submit its
    output. Only reachable via explicit --backend fallback."""

    name = "fallback-colour-histogram"
    model_id = "fallback-colour-histogram (smoke test only)"
    model_revision = None
    device = "cpu"
    DIM = 36 + 8 + 8

    _COLOURS = {
        "red": 0.0, "pink": 0.95, "orange": 0.08, "yellow": 0.16,
        "green": 0.33, "blue": 0.62, "purple": 0.78, "brown": 0.07,
    }

    def embed_images(self, images: list[Image.Image], batch: int = 32) -> np.ndarray:
        rows = []
        for im in images:
            hsv = np.asarray(im.convert("HSV").resize((64, 64)), dtype=np.float32)
            hue = np.histogram(hsv[..., 0], bins=36, range=(0, 255))[0].astype(np.float32)
            sat = np.histogram(hsv[..., 1], bins=8, range=(0, 255))[0].astype(np.float32)
            val = np.histogram(hsv[..., 2], bins=8, range=(0, 255))[0].astype(np.float32)
            hue *= float(np.mean(hsv[..., 1]) / 255.0 + 0.05)
            rows.append(np.concatenate([hue, sat, val]))
        return l2_normalise(np.stack(rows))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vec = np.zeros(self.DIM, dtype=np.float32)
            low = text.lower()
            for word, hue in self._COLOURS.items():
                if word in low:
                    vec[int(hue * 36) % 36] += 1.0
                    vec[36 + 7] += 0.5
            if "white" in low:
                vec[36] += 0.5
                vec[44 + 7] += 1.0
            if "dark" in low or "black" in low:
                vec[44] += 1.0
            if not vec.any():
                digest = hashlib.sha256(low.encode()).digest()
                vec[digest[0] % self.DIM] = 1.0
            rows.append(vec)
        return l2_normalise(np.stack(rows))


def _cap_torch_threads(torch) -> int:
    """Cap intra-op threads at 2 unless AI2SEE_THREADS overrides.

    Measured bottleneck (Stage 4): on this CPU, CLIP text embedding of
    8 prompts took 0.87 s median at the default 4 threads vs 0.43 s at
    2 threads, and 12 images 1.60 s vs 1.18 s -- thread oversubscription
    on a shared/small CPU, not batch size. The same cap applies to
    indexing and search; set AI2SEE_THREADS on a many-core machine.
    """
    try:
        threads = int(os.environ.get("AI2SEE_THREADS", "2"))
    except ValueError:
        threads = 2
    threads = max(1, threads)
    torch.set_num_threads(threads)
    return threads


def make_backend(kind: str, model_id: str = DEFAULT_MODEL,
                 revision: str | None = DEFAULT_MODEL_REVISION):
    """Create exactly the backend asked for; raise rather than substitute."""
    canonical = BACKEND_ALIASES.get(kind, kind)
    if canonical == "transformers-clip":
        return TransformersClipBackend(model_id, revision)
    if canonical == "open-clip":
        return OpenClipBackend()
    if canonical == "fallback-colour-histogram":
        print("WARNING: colour-histogram smoke-test backend explicitly "
              "requested; results are NOT semantic and must not be submitted.",
              file=sys.stderr)
        return FallbackBackend()
    raise ValueError(f"Unknown backend: {kind!r} "
                     f"(choose clip, open-clip or fallback)")


# --------------------------------------------------------------------------- #
# Index build / save / load
# --------------------------------------------------------------------------- #
def sample_video(path: Path, target_fps: float, info: dict | None = None):
    """Yield (time_s, PIL image) at ~target_fps.

    Non-sampled frames are skipped with grab(): with OpenCV's FFmpeg
    backend grab() still decodes; it mainly skips colour conversion and
    copying the frame out, so it is cheaper than retrieve(), not free. Timestamps come
    from CAP_PROP_POS_MSEC when it agrees with frame_index/source_fps, else
    from frame_index/source_fps; the max disagreement is recorded in info.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if src_fps <= 0 or src_fps > 240:
        src_fps = 25.0
    step = max(1, round(src_fps / target_fps))
    if info is not None:
        info.update({
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "source_fps": src_fps,
            "frame_count_reported": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "sample_step_frames": step,
            "pos_msec_max_abs_diff_s": 0.0,
        })
    frame_idx = 0
    try:
        while cap.grab():
            if frame_idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                idx_time = frame_idx / src_fps
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                time_s = idx_time
                if pos_ms and pos_ms > 0:
                    pos_s = pos_ms / 1000.0
                    if info is not None:
                        info["pos_msec_max_abs_diff_s"] = max(
                            info["pos_msec_max_abs_diff_s"],
                            round(abs(pos_s - idx_time), 4))
                    if abs(pos_s - idx_time) <= 1.0 / src_fps + 0.05:
                        time_s = pos_s
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield time_s, Image.fromarray(rgb)
            frame_idx += 1
    finally:
        cap.release()
        if info is not None:
            info["frames_seen"] = frame_idx


def save_index(out_dir: Path, embeddings: np.ndarray, frames: list[dict],
               thumbs: list[Image.Image], config: dict,
               views: list[dict] | None = None) -> None:
    """embeddings: (n_frames, n_views, dim), or (n_views, dim) + views.

    With ``views`` (Stage 2 zoom: variable views per frame) each view is
    {frame_idx, kind, box} and is written to views.json; the winning
    view's box is what the contact sheet draws.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    thumb_dir = out_dir / "thumbs"
    thumb_dir.mkdir(exist_ok=True)
    for i, (frame, thumb) in enumerate(zip(frames, thumbs)):
        name = f"{frame['video_id']}_{i:05d}.jpg"
        thumb.convert("RGB").save(thumb_dir / name, quality=80)
        frame["thumb"] = f"thumbs/{name}"
    np.savez_compressed(
        out_dir / "index.npz",
        embeddings=np.asarray(embeddings, dtype=np.float32),
        video_ids=np.array([f["video_id"] for f in frames]),
        times=np.array([f["time_s"] for f in frames], dtype=np.float64),
    )
    (out_dir / "metadata.json").write_text(dumps_json(frames, indent=2))
    if views is not None:
        (out_dir / "views.json").write_text(dumps_json(views, indent=2))
    config = dict(config)
    config["embeddings_file_bytes"] = (out_dir / "index.npz").stat().st_size
    config["thumbnails_bytes"] = sum(
        p.stat().st_size for p in thumb_dir.iterdir() if p.is_file())
    config["index_bytes"] = sum(
        p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    # index_bytes excludes config.json itself (written next); add its size.
    config["index_bytes"] += len(dumps_json(config, indent=2))
    (out_dir / "config.json").write_text(dumps_json(config, indent=2))


_INDEX_CACHE: dict = {}
_MEDIAN_THUMB_CACHE: dict = {}
_TEXT_EMB_CACHE: dict = {}


def clear_search_caches() -> None:
    """Drop index/text/median-thumbnail caches (benchmarks, tests)."""
    _INDEX_CACHE.clear()
    _TEXT_EMB_CACHE.clear()
    _MEDIAN_THUMB_CACHE.clear()


def cached_embed_texts(backend, texts: list[str]) -> np.ndarray:
    """embed_texts with an in-process cache keyed by (backend, model, text).

    Repeated search re-embeds the same sub-prompts (contrast swaps,
    decoys, transition poses, anchors) for every query and every pass;
    caching exact prompt strings is the repeated-search optimisation,
    disclosed in metrics. Verification *images* are never cached.
    """
    keys = [(backend.name, getattr(backend, "model_id", ""), t) for t in texts]
    misses = [t for t, k in zip(texts, keys) if k not in _TEXT_EMB_CACHE]
    if misses:
        # dict.fromkeys dedups while preserving order
        uniq = list(dict.fromkeys(misses))
        emb = backend.embed_texts(uniq)
        for t, row in zip(uniq, emb):
            _TEXT_EMB_CACHE[(backend.name,
                             getattr(backend, "model_id", ""), t)] = row
    return np.stack([_TEXT_EMB_CACHE[k] for k in keys])


def load_index(index_dir: Path):
    """Return (embeddings (n_views, dim), frames, config, views).

    Cached in-process keyed by index path + file mtimes, so repeated
    searches in one process do not re-read/decompress the index.
    Returned arrays/dicts are read-only for callers.
    """
    index_dir = Path(index_dir)
    try:
        cache_key = (str(index_dir.resolve()),
                     (index_dir / "index.npz").stat().st_mtime_ns,
                     (index_dir / "config.json").stat().st_mtime_ns)
    except OSError:
        cache_key = None
    if cache_key is not None and cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]
    data = np.load(index_dir / "index.npz", allow_pickle=False)
    frames = json.loads((index_dir / "metadata.json").read_text())
    config = json.loads((index_dir / "config.json").read_text())
    embeddings = data["embeddings"]
    views_path = index_dir / "views.json"
    if views_path.exists():
        views = json.loads(views_path.read_text())
        assert embeddings.ndim == 2 and len(views) == len(embeddings)
    else:  # legacy fixed-views index: synthesise view metadata
        if embeddings.ndim == 2:
            embeddings = embeddings[:, None, :]
        kind = "grid" if config.get("preprocess") == "tiles" else "full"
        views = [{"frame_idx": i, "kind": kind, "box": [0, 0, 1, 1]}
                 for i in range(len(frames))
                 for _ in range(embeddings.shape[1])]
        embeddings = embeddings.reshape(-1, embeddings.shape[2])
    result = (l2_normalise(embeddings), frames, config, views)
    if cache_key is not None:
        _INDEX_CACHE[cache_key] = result
    return result


def cmd_index(args) -> int:
    videos_dir = Path(args.videos)
    paths = sorted(p for p in videos_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_EXTS) \
        if videos_dir.is_dir() else [videos_dir]
    if not paths:
        print(f"No videos found in {videos_dir}", file=sys.stderr)
        return 2

    revision = args.model_revision
    if revision is None and args.model == DEFAULT_MODEL:
        revision = DEFAULT_MODEL_REVISION
    backend = make_backend(args.backend, args.model, revision)

    started = time.perf_counter()
    frames, thumbs, video_info, views_meta = [], [], {}, []
    embed_chunks, pending = [], []
    view_job: list[int] = []  # view -> row in the actually-embedded jobs
    n_jobs = 0
    embed_s = 0.0

    def flush_pending():
        nonlocal embed_s
        if pending:
            t0 = time.perf_counter()
            embed_chunks.append(backend.embed_images(pending, batch=64))
            embed_s += time.perf_counter() - t0
            pending.clear()

    skipped_videos = []
    for path in paths:
        # One unreadable video must not lose the whole index: snapshot
        # lengths, and roll this video back out on any failure.
        _snap = (len(frames), len(thumbs), len(views_meta), len(view_job),
                 len(pending), len(embed_chunks), n_jobs)
        try:
            video_id = path.stem  # files are named by video ID, per the brief
            info: dict = {"sha256": sha256_file(path)}
            background = None
            if args.preprocess in ("zoom", "split"):
                # Pass 1: median background (downscaled grey) for motion crops.
                import cv2
                stack = []
                for _t, image in sample_video(path, args.fps, info):
                    small = image.resize((480, max(1, round(480 * image.height
                                                             / image.width))))
                    stack.append(np.asarray(small))
                if stack:
                    background = np.median(np.stack(stack), axis=0).astype(np.uint8)
                info["motion_background"] = "median of sampled frames (480px colour)"
            count = 0
            # Split-mode reuse state, reset per video.
            last_tile_sig: dict[tuple, np.ndarray] = {}
            last_tile_job: dict[tuple, int] = {}
            prev_motion: list[tuple[list, int]] = []  # (box, job) previous frame
            for time_s, image in sample_video(path, args.fps, info):
                frame_idx = len(frames)
                frame_motion: list[tuple[list, int]] = []
                for v in preprocess_views(image, args.preprocess, background):
                    views_meta.append({"frame_idx": frame_idx, "kind": v["kind"],
                                       "box": v["box"]})
                    reuse_job = None
                    if args.preprocess == "split" and v["kind"] == "grid":
                        sig = np.asarray(v["image"].resize((32, 32))).astype(np.float32)
                        key = tuple(v["box"])
                        if key in last_tile_sig and \
                                np.abs(sig - last_tile_sig[key]).mean() <= 4.0:
                            reuse_job = last_tile_job[key]
                        else:
                            last_tile_sig[key] = sig
                    elif args.preprocess == "split" and v["kind"] == "motion":
                        for prev_box, prev_job in prev_motion:
                            if _iou(v["box"], prev_box) > 0.7:
                                reuse_job = prev_job
                                break
                    if reuse_job is not None:
                        view_job.append(reuse_job)
                        job = reuse_job
                    else:
                        view_job.append(n_jobs)
                        job = n_jobs
                        n_jobs += 1
                        pending.append(v["image"])
                        if len(pending) >= 256:
                            flush_pending()
                    if args.preprocess == "split" and v["kind"] == "grid" \
                            and reuse_job is None:
                        last_tile_job[tuple(v["box"])] = job
                    if v["kind"] == "motion":
                        frame_motion.append((v["box"], job))
                prev_motion = frame_motion
                frames.append({"video_id": video_id,
                               "time_s": round(float(time_s), 3)})
                thumb = image.copy()
                thumb.thumbnail((320, 320))
                thumbs.append(thumb)
                count += 1
            if count == 0:
                raise RuntimeError("no frames could be sampled")
            info["frames_sampled"] = count
            video_info[video_id] = info
            print(f"{video_id}: sampled {count} frames at ~{args.fps} fps "
                  f"({args.preprocess})")
        except Exception as exc:  # unreadable/corrupt video: skip it
            del frames[_snap[0]:]; del thumbs[_snap[1]:]
            del views_meta[_snap[2]:]; del view_job[_snap[3]:]
            if len(embed_chunks) == _snap[5]:
                del pending[_snap[4]:]; n_jobs = _snap[6]
            # else: some views were already embedded; those job rows
            # simply go unreferenced (view_job no longer points at them).
            skipped_videos.append({"file": path.name, "error": str(exc)})
            print(f"WARNING: skipping unreadable video {path.name}: {exc}",
                  file=sys.stderr)
            continue
    if not frames:
        print(f"No frames sampled ({len(skipped_videos)} video(s) skipped).",
              file=sys.stderr)
        return 2
    flush_pending()
    job_embeddings = np.concatenate(embed_chunks, axis=0)
    embeddings = job_embeddings[np.array(view_job)]
    elapsed = time.perf_counter() - started
    kinds: dict[str, int] = {}
    for v in views_meta:
        kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
    config = {
        "model": backend.model_id,
        "model_revision": getattr(backend, "model_revision", None),
        "backend": backend.name,
        "device": backend.device,
        "torch_threads": getattr(backend, "threads", None),
        "preprocess": args.preprocess,
        "views_total": len(views_meta),
        "embedded_views": int(len(set(view_job))),
        "reused_views": int(len(views_meta) - len(set(view_job))),
        "views_by_kind": kinds,
        "views_per_frame": round(len(views_meta) / len(frames), 3),
        "sample_fps": args.fps,
        "prompt_templates": list(PROMPT_TEMPLATES),
        "smoothing_kernel": list(SMOOTHING_KERNEL),
        "fusion": (f"query-adaptive: (1-w)*z(full) + w*z(best grid/motion), "
                   f"w={ZOOM_VIEW_WEIGHT} scene/large, "
                   f"w={DETAIL_ZOOM_WEIGHT} colour/attribute-detail"
                   if args.preprocess in ("zoom", "split")
                   else "max cosine across views"),
        "frames_processed": len(frames),
        "videos": video_info,
        "skipped_videos": skipped_videos,
        "embedding_dim": int(embeddings.shape[1]),
        "indexing_time_s": round(elapsed, 3),
        "embed_time_s": round(embed_s, 3),
        "package_versions": package_versions(),
        "score": ("smoothed fused robust-z (full + best zoom view); ranking "
                  "score, not a probability"
                  if args.preprocess in ("zoom", "split")
                  else "smoothed cosine similarity (max across views); "
                       "ranking score, not a probability"),
    }
    save_index(Path(args.out), embeddings, frames, thumbs, config,
               views=views_meta)
    saved = json.loads((Path(args.out) / "config.json").read_text())
    print(dumps_json(saved, indent=2))
    print(f"Index written to {args.out} ({saved['index_bytes'] / 1e6:.2f} MB, "
          f"{len(frames)} frames, {elapsed:.1f}s)")
    return 0


# --------------------------------------------------------------------------- #
# Temporal-order handling (switchable; on by default in Stage 4)
# --------------------------------------------------------------------------- #
def _anchor_event(clause: str):
    """(anchor_phrase, event) from an anchor clause.

    event is "gone" (after X are gone / left / passed), "appears"
    (before X appears / after X has arrived) or "present" (a plain
    event interval, e.g. bending down over a bag).
    """
    c = clause.strip(" ,.")
    # "over" alone is a preposition ("bending over a bag"), not an
    # event: gone-verbs need an auxiliary, or be gone/disappeared.
    m = re.search(r"\b(?:are|is|were|was|have|has)\s+"
                  r"(?:gone|left|passed|finished|over|disappeared)\b.*$"
                  r"|\b(?:gone|disappeared)\s*$", c, flags=re.I)
    if m:
        return c[:m.start()].strip(" ,"), "gone"
    m = re.search(r"\b(has|have|had)?\s*"
                  r"(appears|appeared|arrives|arrived|enters|entered|"
                  r"shows up|showed up)\b.*$", c, flags=re.I)
    if m:
        return c[:m.start()].strip(" ,"), "appears"
    return c, "present"


def parse_temporal_query(text: str):
    """Parse an event-order query, or return None.

    Handles suffix form "X after/before Y ..." and prefix form
    "After Y, show X". Returns a dict: target, anchors (split on
    "and"), when ("after"/"before"), event ("gone"/"appears"/
    "present", from the anchor clause) and region ("foreground" if
    either side names it, else None). Region matters for "gone":
    a bus gone from the foreground may still be visible in the
    background, so anchor presence is measured on foreground views.
    """
    cleaned = clean_query(text)
    target = anchor_clause = when = None
    prefix = re.match(r"^(after|before|once)\s+(.+?),\s*"
                      r"(?:show|find|locate)?\s*(.+)$", cleaned, flags=re.I)
    if prefix:
        when = "before" if prefix.group(1).lower() == "before" else "after"
        anchor_clause, target = prefix.group(2), prefix.group(3)
    else:
        match = re.search(r"\b(after|before|once)\b\s+(.+)$", cleaned,
                          flags=re.I)
        if not match:
            return None
        # "a nurse looking after a child" / "taking care after..." --
        # "after" is a phrasal-verb particle here, not event order.
        if match.group(1).lower() == "after" and re.search(
                r"\b(look|looks|looking|looked|take|takes|taking|took)\s+"
                r"(care\s+)?$", cleaned[:match.start()], flags=re.I):
            return None
        when = "before" if match.group(1).lower() == "before" else "after"
        target = cleaned[:match.start()].strip(" ,")
        anchor_clause = match.group(2)
    anchor_phrase, event = _anchor_event(anchor_clause)
    anchors = [a.strip(" ,") for a in re.split(r"\band\b|,", anchor_phrase)
               if a.strip(" ,")]
    target = re.sub(r"^(show|find|locate)\s+", "", target.strip(" ,."),
                    flags=re.I)
    if not target or not anchors:
        return None
    region = "foreground" if re.search(r"\bforeground\b",
                                       target + " " + anchor_clause,
                                       flags=re.I) else None
    return {"target": target, "anchors": anchors, "when": when,
            "event": event, "region": region}


# Anchor prominence thresholds: peak-minus-median of the anchor curve
# in the chosen video. Fused-z contrast curves for a real anchor
# (cyclist-pedestrian) peak ~3.5 above median; a flat curve
# (light-blue in the gym, ~0.4) is scene texture, not an event, and
# must not invent a cutoff. Region curves are raw-cosine differences,
# hence the smaller scale. Generic constants, not per-query.
ANCHOR_PROMINENCE_MIN = 0.5
ANCHOR_REGION_PROMINENCE_MIN = 0.02


def _anchor_runs(scores: np.ndarray):
    """All hysteresis runs: peak above high, extended out to low.

    High = median+0.5*(peak-median) finds the event core; extending
    to low = median+0.25*(peak-median) recovers edges that land
    inside the event (bending detected 30-31s vs seen ~28-34s).
    Returns (runs, prominence); runs are (first,last) sample indices
    whose core exceeds high.
    """
    median, peak = float(np.median(scores)), float(np.max(scores))
    high = median + 0.5 * (peak - median)
    low = median + 0.25 * (peak - median)
    runs, i = [], 0
    while i < len(scores):
        if scores[i] > low:
            j = i
            while j + 1 < len(scores) and scores[j + 1] > low:
                j += 1
            if np.max(scores[i:j + 1]) > high:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs, peak - median


# A later/earlier run only counts as the same event reappearing if it
# peaks at >=70% of the strongest run's prominence. Without this, a
# weak late blip (cyclist curve at 55-58.5 s, long after the real
# 28-35.5 s crossing) became "the last cyclist" and made every
# "after the cyclist is gone" query unsatisfiable.
ANCHOR_RUN_MIN_PEAK_FRAC = 0.70


def _peak_run(scores: np.ndarray, select: str = "strongest"):
    """(first,last,prominence) of an anchor run, hysteresis edges.

    select: "first" (before X appears / after X arrives),
    "last" (after X is gone), or "strongest" (default). First/last
    are taken only among runs peaking at >=70% of the strongest
    run's prominence (see ANCHOR_RUN_MIN_PEAK_FRAC).
    """
    runs, prom = _anchor_runs(scores)
    if not runs:
        c = int(np.argmax(scores)); return c, c, prom
    if select in ("first", "last"):
        median = float(np.median(scores))
        strongest = max(float(np.max(scores[a:b + 1])) - median
                        for a, b in runs)
        credible = [(a, b) for a, b in runs
                    if float(np.max(scores[a:b + 1])) - median
                    >= ANCHOR_RUN_MIN_PEAK_FRAC * strongest]
        first, last = credible[0] if select == "first" else credible[-1]
    else:
        first, last = max(runs, key=lambda r: np.max(scores[r[0]:r[1]+1]))
    return first, last, prom


def temporal_allowed(full_scores, anchor_curves, video_ids, times,
                     when, event, prominence_min=ANCHOR_PROMINENCE_MIN):
    """Same-video order constraint from anchor score curves.

    Chooses the single video maximising full-query peak + anchor
    prominence (both events must be in the same video; a target peak
    in one video and an anchor peak in another satisfy nothing).
    In that video each anchor run gives a cutoff (first run for
    before-appears/after-arrives, last run for after-gone, hysteresis
    edges, plus a 1s guard so "after" cannot land inside the event):
      after+gone/present  -> target strictly after the run ends
      after+appears       -> target at/after the run starts
      before+appears/present -> target strictly before the run starts
      before+gone         -> target at/before the run ends
    An anchor whose prominence is below threshold is unresolved: it
    contributes no cutoff and is flagged, never guessed. If every
    anchor is unresolved, or no frame satisfies the order, the mask
    falls back to the chosen video with the reason recorded.
    Returns (allowed_mask, info_dict).
    """
    videos = list(dict.fromkeys(video_ids))
    per_video = {}
    for vid in videos:
        idx = [i for i, v in enumerate(video_ids) if v == vid]
        joint = float(np.max(full_scores[idx]))
        proms = []
        for curve in anchor_curves:
            _f, _l, prom = _peak_run(curve[idx])
            proms.append(prom)
            joint += prom
        per_video[vid] = {"idx": idx, "joint": joint, "prominences": proms}
    chosen = max(videos, key=lambda v: per_video[v]["joint"])
    idx = per_video[chosen]["idx"]
    allowed = np.zeros(len(video_ids), dtype=bool)
    cutoffs, unresolved = {}, []
    lo, hi = -np.inf, np.inf  # allowed time window in the chosen video
    for curve, prom in zip(anchor_curves, per_video[chosen]["prominences"]):
        select = ("last" if (when, event) == ("after", "gone") else
                  "first" if (when, event) in (("before", "appears"),
                                               ("after", "appears"))
                  else "strongest")
        first, last, _ = _peak_run(curve[idx], select=select)
        t_first, t_last = float(times[idx[first]]), float(times[idx[last]])
        if prom < prominence_min:
            unresolved.append({"prominence": round(float(prom), 4),
                               "peak_time_s": round(float(
                                   times[idx[int(np.argmax(curve[idx]))]]), 1)})
            continue
        cutoffs.setdefault("anchor_runs_s", []).append(
            [round(t_first, 1), round(t_last, 1)])
        if when == "after" and event in ("gone", "present"):
            lo = max(lo, t_last + 1.0)  # 1s guard past event edge
        elif when == "after" and event == "appears":
            lo = max(lo, t_first - 1e-9)
        elif when == "before" and event in ("appears", "present"):
            hi = min(hi, t_first - 1.0)  # 1s guard before event edge
        elif when == "before" and event == "gone":
            hi = min(hi, t_last + 1e-9)
    strict_lo = when == "after" and event in ("gone", "present")
    strict_hi = when == "before" and event in ("appears", "present")
    for i in idx:
        t = float(times[i])
        allowed[i] = (t > lo if strict_lo else t >= lo) and \
                     (t < hi if strict_hi else t <= hi)
    reason = None
    if unresolved and len(unresolved) == len(anchor_curves):
        reason = "anchor_unresolved"
    elif not allowed.any():
        # Resolved anchor, impossible order: NOT a fallback. Caller
        # must answer NOT_FOUND (e.g. cyclist before the bus arrives).
        reason = "no_frames_satisfy_order"
    if reason == "anchor_unresolved":
        allowed[:] = False
        for i in idx:
            allowed[i] = True
    info = {"chosen_video": chosen,
            "joint_scores": {v: round(per_video[v]["joint"], 4)
                             for v in videos},
            "anchor_prominences": [round(float(x), 4) for x in
                                   per_video[chosen]["prominences"]],
            "cutoffs": cutoffs, "unresolved_anchors": unresolved,
            "anchor_unresolved": reason == "anchor_unresolved",
            "order_unsatisfiable": reason == "no_frames_satisfy_order",
            "fallback_reason": reason}
    return allowed, info



# --------------------------------------------------------------------------- #
# Transition scoring: search for the change, not the pose
# --------------------------------------------------------------------------- #
# General verb table (not per-query): an action is a change between two
# pose descriptions along time. "step" = before -> after (getting up);
# "dip" = upright -> bent -> upright (bending). Direction verbs
# (walking left) are deliberately absent: pose prompts cannot tell left
# from right; that needs track centroids, not CLIP.
ACTION_TRANSITIONS = [
    (r"\b(getting up|gets up|standing up|stands up|rising|rise)\b",
     "a person sitting on a chair", "a person standing up", "step"),
    (r"\b(sitting down|sits down)\b",
     "a person standing up", "a person sitting on a chair", "step"),
    (r"\b(bending|bends|bent over|leaning over)\b",
     "a person standing upright", "a person bending over", "dip"),
    (r"\b(reaching|reaches)\b",
     "a person with arms at their sides", "a person reaching out an arm", "step"),
]


def parse_action_transition(text: str):
    """(before_prompt, after_prompt, mode) for a known action verb, else None."""
    cleaned = clean_query(text)
    for pattern, before, after, mode in ACTION_TRANSITIONS:
        if re.search(pattern, cleaned, flags=re.I):
            return before, after, mode
    return None


def transition_curve(before: np.ndarray, after: np.ndarray,
                     video_ids: list[str], delta: int = 3,
                     mode: str = "step") -> np.ndarray:
    """Per-frame transition score; -inf where the window crosses a video.

    step: after(t+d) + before(t-d) - before(t+d) - after(t-d). Reversing
    the clip (or swapping before/after) negates the peak, which is the
    free sanity test single-frame CLIP cannot pass.
    dip:  after(t) - max(after(t-d), after(t+d))
          + 0.5 * (before(t-d) + before(t+d)) - before(t), i.e. bent now,
          upright either side.
    delta is in sampled frames (3 = 1.5 s at 2 fps).
    """
    n = len(before)
    out = np.full(n, -np.inf)
    for i in range(n):
        lo, hi = i - delta, i + delta
        if lo < 0 or hi >= n:
            continue
        if not (video_ids[lo] == video_ids[i] == video_ids[hi]):
            continue
        if mode == "dip":
            out[i] = (after[i] - max(after[lo], after[hi])
                      + 0.5 * (before[lo] + before[hi]) - before[i])
        else:
            out[i] = after[hi] + before[lo] - before[hi] - after[lo]
    return out


# --------------------------------------------------------------------------- #
# Search + contact sheet
# --------------------------------------------------------------------------- #
def _robust_z(values: np.ndarray) -> np.ndarray:
    """Mean/std z-score: how unusual is this view for this query?

    (Median/MAD was tried first and rejected by measurement: on static
    scenes the MAD collapses and z inflates -- Q07 reached 6.4 -- letting
    one kind dominate fusion for a distributional, not visual, reason.)
    """
    scale = float(np.std(values)) or 1.0
    return np.clip((values - float(np.mean(values))) / scale, -2.0, 6.0)


def zoom_weight_for_query(text: str) -> float:
    """Detail queries trust zoom views; scene/large queries trust full.

    A colour/pattern attribute (``green shoes``, ``orange packets``) is
    exactly what a letterboxed 224px frame destroys, while a large or
    scene-level subject (``large white bus``, ``waiting area``) is what
    zoom crops destroy (context). ``large`` therefore overrides colour.
    """
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & DETAIL_CUES and "large" not in words:
        return DETAIL_ZOOM_WEIGHT
    return ZOOM_VIEW_WEIGHT


def fuse_view_scores(view_scores: np.ndarray, views: list[dict],
                     n_frames: int, query_texts: list[str] | None = None,
                     fixed_weight: float | None = None,
                     kinds_allowed: set[str] | None = None):
    """(n_texts, n_views) cosines -> (frame scores, winning view per frame).

    Legacy single-kind indexes keep the exact Stage 1 rule (max cosine).
    Zoom indexes fuse per-kind robust-z: raw cosines are not comparable
    across view kinds (a tight crop scores systematically higher, and
    max-of-11 views inflates), so each kind is normalised against its
    own distribution for this query first, then
    fused = (1-w)*z(full frame) + w*z(best grid/motion view), with w
    query-adaptive (see zoom_weight_for_query): 0.55 for scene/large
    queries, 0.90 for colour/attribute-detail queries. A single fixed
    weight was measured to fail either way -- 0.55 kept the wrong-video
    scene picks for Q11/Q13, 0.90 broke the temporal Q05 (cyclist frame).
    """
    if kinds_allowed is not None:
        keep = [i for i, v in enumerate(views) if v["kind"] in kinds_allowed]
        view_scores = view_scores[:, keep]
        views = [views[i] for i in keep]
    kinds = [v["kind"] for v in views]
    frame_idx = np.array([v["frame_idx"] for v in views])
    n_texts = view_scores.shape[0]
    frame_scores = np.full((n_texts, n_frames), -np.inf)
    winning = np.zeros((n_texts, n_frames), dtype=int)
    if not ({"full"} & set(kinds) and {"grid", "motion"} & set(kinds)):
        for qi in range(n_texts):
            for vi, fi in enumerate(frame_idx):
                if view_scores[qi, vi] > frame_scores[qi, fi]:
                    frame_scores[qi, fi] = view_scores[qi, vi]
                    winning[qi, fi] = vi
        return frame_scores, winning
    z = np.zeros_like(view_scores, dtype=np.float64)
    for kind in set(kinds):
        cols = [i for i, k in enumerate(kinds) if k == kind]
        for qi in range(n_texts):
            z[qi, cols] = _robust_z(view_scores[qi, cols])
    for qi in range(n_texts):
        best_full = np.full(n_frames, -np.inf)
        best_zoom = np.full(n_frames, -np.inf)
        arg_full = np.zeros(n_frames, dtype=int)
        arg_zoom = np.zeros(n_frames, dtype=int)
        for vi, fi in enumerate(frame_idx):
            if kinds[vi] == "full":
                if z[qi, vi] > best_full[fi]:
                    best_full[fi], arg_full[fi] = z[qi, vi], vi
            elif z[qi, vi] > best_zoom[fi]:
                best_zoom[fi], arg_zoom[fi] = z[qi, vi], vi
        has_zoom = np.isfinite(best_zoom)
        w = fixed_weight if fixed_weight is not None else (
            zoom_weight_for_query(query_texts[qi])
            if query_texts else ZOOM_VIEW_WEIGHT)
        frame_scores[qi] = np.where(
            has_zoom, (1 - w) * best_full + w * best_zoom, best_full)
        winning[qi] = np.where(has_zoom & (best_zoom >= best_full),
                               arg_zoom, arg_full)
    return frame_scores, winning


def _frame_scores(backend, texts, embeddings, views, n_frames):
    """Fused per-frame scores + winning view index, per text."""
    text_emb = cached_embed_texts(backend, texts)
    view_scores = text_emb @ embeddings.T
    return fuse_view_scores(view_scores, views, n_frames, texts)


# --------------------------------------------------------------------------- #
# Stage 3 rejection: when should search return nothing?
# --------------------------------------------------------------------------- #
# A fused-z peak always exists, even for absent events, so the peak alone
# cannot reject. Instead the winning candidate must pass independent
# checks that a scene-texture match typically fails:
#   contrast  -- swapping the query's colour/detail words for different
#                ones should make the winning crop score *worse*; if the
#                swapped (wrong-detail) query scores as well, the detail
#                was never evidenced (white bus answering "yellow bus").
#   erase     -- blurring the winning box, or pasting the video's median
#                ("empty room") thumbnail over it, should drop the score;
#                if it does not, the box was not the evidence.
#   joint     -- subject and context phrases split at a preposition must
#                be evidenced in the *same* frame (min of their z curves),
#                not in different videos (cyclist in V2 + gym in V3).
#   peak/margin/duration/raw cosine -- how much the pick stands out.
# Features are combined by a small logistic model whose weights/threshold
# were calibrated ONLY on Q01-Q13 (present) plus synthetic absent queries
# made by detail-swapping Q01-Q13; Q14-Q20 were held out for evaluation
# (experiments/stage3_calibration.py). No per-query thresholds.
CONTRAST_SWAPS = {
    "yellow": "white", "red": "blue", "pink": "green", "black": "white",
    "white": "black", "blue": "red", "green": "purple", "orange": "blue",
    "silver": "gold", "gold": "silver", "purple": "green",
    "light": "dark", "dark": "light", "bright": "dull",
    "grey": "brown", "gray": "brown", "navy": "teal", "beige": "grey",
    "maroon": "navy", "teal": "maroon",
    "indoor": "outdoor", "bicycle": "motorcycle", "cyclist": "driver",
    "pedestrian": "cyclist", "bus": "truck", "bench": "table",
}
REJECTION_FEATURES = ("raw_cosine", "contrast_diff", "empty_scene_diff",
                      "blur_drop", "empty_drop", "margin", "peak_above_median",
                      "duration_frac", "joint_z", "split_contrast_diff")
# Filled from experiments/stage3_calibration.py (calibration subset only).
REJECTION_CENTER = {
    "raw_cosine": 0.3423,
    "contrast_diff": 0.0086,
    "empty_scene_diff": 0.0297,
    "blur_drop": 0.0714,
    "empty_drop": -0.0006,
    "margin": 0.1712,
    "peak_above_median": 2.1741,
    "duration_frac": 0.1632,
    "joint_z": 1.3226,
    "split_contrast_diff": 0.0098,
}
REJECTION_SCALE = {
    "raw_cosine": 0.0258,
    "contrast_diff": 0.0152,
    "empty_scene_diff": 0.0333,
    "blur_drop": 0.0271,
    "empty_drop": 0.0322,
    "margin": 0.1923,
    "peak_above_median": 0.5809,
    "duration_frac": 0.0719,
    "joint_z": 0.522,
    "split_contrast_diff": 0.0179,
}
REJECTION_WEIGHTS = {
    "raw_cosine": 0.2404,
    "contrast_diff": 1.1334,
    "empty_scene_diff": 0.3749,
    "blur_drop": 0.5249,
    "empty_drop": 0.1812,
    "margin": -0.4358,
    "peak_above_median": -0.1717,
    "duration_frac": -0.7329,
    "joint_z": 0.1836,
    "split_contrast_diff": 0.0047,
}
REJECTION_THRESHOLD = -1.233  # keep every genuine calibration query
# Weakest-fact veto: subject must beat decoys/"nothing" and add evidence
# beyond context alone, on some view within +-1 s of the pick. Threshold
# chosen on calibration queries only (see stage3_calibration.py).
REJECTION_VETO_THRESHOLD = -0.019
DECOY_SUBJECTS = ("a suitcase", "a trolley", "a person", "nothing")


def contrast_swap(text: str) -> str:
    """Query with colour/detail words swapped for different ones.

    "traffic light" is a noun, not a lightness detail: swapping it to
    "traffic dark" would test a phrase nobody asked about, so the
    compound is protected.
    """
    protected = re.sub(r"\btraffic lights?\b", "\x00trafficlight\x00",
                       text, flags=re.I)
    swapped = re.sub(r"\b(" + "|".join(CONTRAST_SWAPS) + r")\b",
                     lambda m: CONTRAST_SWAPS[m.group(1).lower()],
                     protected, flags=re.I)
    return swapped.replace("\x00trafficlight\x00", "traffic light")


def split_subject_context(text: str):
    """('a cyclist riding', 'the wooden floor of the gym') or None."""
    parts = _split_with_prep(text)
    return (parts[0], parts[2]) if parts else None


def _split_with_prep(text: str):
    cleaned = clean_query(text)
    match = re.search(
        r"\b(in|on|at|beside|near|across|past|behind|between|through|with|next to|"
        r"to the left of|to the right of)\b\s+(.+)$", cleaned, flags=re.I)
    if not match:
        return None
    subject = cleaned[:match.start()].strip()
    context = match.group(2).strip()
    return (subject, match.group(1), context) if subject and context else None


def rejection_score(features: dict) -> float:
    return float(sum(
        REJECTION_WEIGHTS[name]
        * (features[name] - REJECTION_CENTER[name]) / REJECTION_SCALE[name]
        for name in REJECTION_FEATURES))


def rejection_features(index_dir, backend, embeddings, frames, views,
                       query_text, pick_idx, ranked, margin,
                       raw_cosine, winning_box) -> dict:
    """Evidence features for one candidate pick (see block comment)."""
    frame = frames[pick_idx]
    thumb = Image.open(index_dir / frame["thumb"]).convert("RGB")
    w, h = thumb.size
    box = winning_box or [0, 0, 1, 1]
    px = (int(box[0] * w), int(box[1] * h),
          max(int(box[2] * w), int(box[0] * w) + 1),
          max(int(box[3] * h), int(box[1] * h) + 1))
    crop = thumb.crop(px).resize((224, 224))
    # Median thumbnail of this video = "empty room" reference, from the
    # index alone (no original footage needed at search time).
    cache_key = (str(index_dir), frame["video_id"], w, h)
    if cache_key not in _MEDIAN_THUMB_CACHE:
        same = [f for f in frames if f["video_id"] == frame["video_id"]]
        stack = np.stack([np.asarray(
            Image.open(index_dir / f["thumb"]).convert("RGB").resize((w, h)))
            for f in same])
        _MEDIAN_THUMB_CACHE[cache_key] = Image.fromarray(
            np.median(stack, axis=0).astype(np.uint8))
    empty_room = _MEDIAN_THUMB_CACHE[cache_key].crop(px).resize((224, 224))
    blurred = crop.filter(ImageFilter.GaussianBlur(10))
    swapped = contrast_swap(query_text)
    split3 = _split_with_prep(query_text)
    split = (split3[0], split3[2]) if split3 else None
    # Decoy line-up: same context, believable wrong subjects + "nothing".
    # General list by category, never per query; skip a decoy already
    # named in the subject (e.g. "a person" for a person query).
    decoys = []
    if split3 is not None:
        subj_words = set(re.findall(r"[a-z]+", split3[0].lower()))
        for d in DECOY_SUBJECTS:
            if d.split()[-1] not in subj_words:
                decoys.append(f"{d} {split3[1]} {split3[2]}")
    # One batched text-embedding call for every contrast/joint prompt.
    texts = [query_text, swapped, "an empty scene with nothing happening"]
    if split is not None:
        texts += [split[0], contrast_swap(split[0]),
                  split[1], contrast_swap(split[1])]
    texts += decoys
    text_emb = cached_embed_texts(backend, texts)
    img_emb = backend.embed_images([crop, empty_room, blurred])
    cos = text_emb @ img_emb.T  # [orig/swap/empty] x [crop/empty/blur]
    finite = ranked[np.isfinite(ranked)]
    median, peak = float(np.median(finite)), float(np.max(finite))
    duration = float(np.mean(finite > median + 0.5 * (peak - median)))
    joint_z = 0.0
    split_contrast = 0.0
    if split is not None:
        # Detail must hold for subject AND context separately: swapping
        # either part's colour/detail words should hurt. min() means one
        # unevidenced part (red bicycle / pink bench) cannot hide behind
        # the other part matching the scene.
        part_cos = text_emb[3:7] @ img_emb[0]
        diffs = [part_cos[i] - part_cos[i + 1] for i in (0, 2)
                 if contrast_swap(split[i // 2]).lower()
                 != split[i // 2].lower()]
        split_contrast = float(min(diffs)) if diffs else 0.0
        # Subject/context frame curves from the same batched embeddings.
        pair_scores, _win = fuse_view_scores(
            text_emb[[3, 5]] @ embeddings.T, views, len(frames),
            [split[0], split[1]])
        subj, ctx = pair_scores[0], pair_scores[1]
        joint_z = float(np.max(np.minimum(_robust_z(subj), _robust_z(ctx))))
    # Neighbouring-view evidence: the winning box often cuts off the
    # evidence (handbag, face), so fact checks search every view within
    # +-1 s of the pick in the same video, using saved embeddings only
    # (text-only, cheap). Each fact is a same-view difference, maximised
    # over those views: the fact needs one view where it holds.
    subject_lineup_margin = None
    deletion_diff = None
    context_margin = None
    if split is not None:
        neigh = [i for i, v in enumerate(views)
                 if abs(v["frame_idx"] - pick_idx) <= 2
                 and frames[v["frame_idx"]]["video_id"] == frame["video_id"]]
        if neigh:
            # rows: 0 full, 2 empty, 3 subject, 5 context, 7.. decoys
            vc = text_emb @ embeddings[neigh].T
            if decoys:
                subject_lineup_margin = float(np.max(
                    vc[0] - np.max(vc[7:7 + len(decoys)], axis=0)))
            # Subject deletion: full query vs context alone. If deleting
            # the subject costs nothing, the match is only scenery.
            deletion_diff = float(np.max(vc[0] - vc[5]))
            context_margin = float(np.max(vc[5] - vc[2]))
    facts = [f for f in (subject_lineup_margin, deletion_diff)
             if f is not None]
    weakest_fact = float(min(facts)) if facts else None
    # Action/direction/order cannot be verified from still views: mark
    # UNVERIFIED in metrics, never veto on them.
    unverified = []
    if parse_action_transition(query_text) is not None or re.search(
            r"\b(walking|running|riding|reaching|getting up|bending|"
            r"left|right|after|before|gone)\b", query_text, re.I):
        unverified.append("action/order")
    return {
        "raw_cosine": float(raw_cosine),
        "contrast_diff": float(cos[0, 0] - cos[1, 0])
        if swapped.lower() != query_text.lower() else 0.0,
        "empty_scene_diff": float(cos[0, 0] - cos[2, 0]),
        "blur_drop": float(cos[0, 0] - cos[0, 2]),
        "empty_drop": float(cos[0, 0] - cos[0, 1]),
        "margin": float(margin),
        "peak_above_median": float(peak - median),
        "duration_frac": duration,
        "joint_z": joint_z,
        "split_contrast_diff": split_contrast,
        "_swapped_query": swapped,
        "_split": list(split) if split else None,
        "_decoys": decoys,
        "_subject_lineup_margin": subject_lineup_margin,
        "_deletion_diff": deletion_diff,
        "_context_margin": context_margin,
        "_weakest_fact": weakest_fact,
        "_unverified": unverified,
    }



def direction_diagnostic(index_dir, frames, pick_idx, box, query_text):
    """Centroid track of what changed vs the median background.

    For "walking left/right" queries a still frame cannot verify
    direction. Motion-crop centres jump (padded crops, parked
    objects) and optical flow on thumbnails followed background
    texture in testing, so instead: threshold |frame - median
    thumbnail| inside the winning box at pick-2s..pick+2s and track
    the centroid x. A leftward walker moves that centroid left
    (measured: Q05 0.73->0.22 of box width, Q24 0.74->0.40, cyclist
    control Q03 0.10->0.75 rightward). Logged in metrics and never
    used to rank, because other movers in the box can drag the
    centroid; search_index only lets a *clear* opposite track
    (|dx| > 0.15) veto the pick.
    """
    m = re.search(r"\b(?:walk|walks|walking|run|runs|running|move|moves|"
                  r"moving|ride|rides|riding|cross|crosses|crossing|head|"
                  r"heads|heading)\s+(?:to\s+the\s+|toward(?:s)?\s+"
                  r"(?:the\s+)?)?(left|right)\b"
                  r"|\b(leftward|rightward)s?\b", query_text, flags=re.I)
    if not m:
        return None
    wanted = (m.group(1) or m.group(2)).lower().replace("ward", "")
    frame = frames[pick_idx]
    thumb = Image.open(index_dir / frame["thumb"]).convert("RGB")
    w, h = thumb.size
    cache_key = (str(index_dir), frame["video_id"], w, h)
    if cache_key not in _MEDIAN_THUMB_CACHE:
        same = [f for f in frames if f["video_id"] == frame["video_id"]]
        stack = np.stack([np.asarray(
            Image.open(index_dir / f["thumb"]).convert("RGB").resize((w, h)))
            for f in same])
        _MEDIAN_THUMB_CACHE[cache_key] = Image.fromarray(
            np.median(stack, axis=0).astype(np.uint8))
    median = np.asarray(_MEDIAN_THUMB_CACHE[cache_key]).astype(np.float32)
    box = box or [0, 0, 1, 1]
    x0, y0 = int(box[0] * w), int(box[1] * h)
    x1, y1 = max(int(box[2] * w), x0 + 1), max(int(box[3] * h), y0 + 1)
    track = []
    for j in range(max(0, pick_idx - 4), min(len(frames), pick_idx + 5)):
        if frames[j]["video_id"] != frame["video_id"]:
            continue
        img = np.asarray(Image.open(index_dir / frames[j]["thumb"])
                         .convert("RGB").resize((w, h))).astype(np.float32)
        diff = np.abs(img - median).max(axis=2)[y0:y1, x0:x1]
        diff = np.where(diff > 25, diff, 0.0)
        if diff.sum() <= 0:
            continue
        xs = np.arange(diff.shape[1], dtype=np.float32)
        cx = float((diff.sum(axis=0) * xs).sum() / diff.sum())
        track.append({"time_s": round(float(frames[j]["time_s"]), 1),
                      "centroid_x_frac": round(cx / max(diff.shape[1], 1), 3)})
    if len(track) < 3:
        return {"wanted": wanted, "track": track, "dx_frac": None,
                "observed": "unresolved", "consistent": None}
    dx = track[-1]["centroid_x_frac"] - track[0]["centroid_x_frac"]
    observed = "left" if dx < -0.05 else "right" if dx > 0.05 else "still"
    return {"wanted": wanted, "track": track, "dx_frac": round(dx, 3),
            "observed": observed, "consistent": observed == wanted}


def _anchor_curve(backend, anchor, region, embeddings, views, n_frames,
                  video_ids, fusion_weight):
    """Score-vs-time curve for one anchor event + prominence scale.

    Plain identity curves are scene-dominated (a light-blue curve is
    flat-high across the whole gym clip), so anchors are contrasted:
    anchor minus its detail-swapped twin (cyclist-pedestrian,
    bus-truck), or, for action anchors (bending), identity z plus
    transition-curve z. With a foreground region, presence is the
    max raw cosine over foreground views only (region-aware "gone":
    background sightings do not count), contrasted the same way.
    Returns (curve, prominence_min).
    """
    action = parse_action_transition(anchor)
    if region == "foreground":
        fg = np.array([v["kind"] != "full"
                       and (v["box"][1] + v["box"][3]) / 2 >= 0.4
                       and v["box"][3] >= 0.6 for v in views])
        if fg.any():
            swapped = contrast_swap(anchor)
            other = swapped if swapped.lower() != anchor.lower() \
                else "an empty scene with nothing happening"
            emb = cached_embed_texts(backend, [anchor, other])
            cos = emb @ embeddings.T
            curve = np.full(n_frames, -np.inf)
            diff = np.where(fg, cos[0] - cos[1], -np.inf)
            for vi, v in enumerate(views):
                fi = v["frame_idx"]
                if diff[vi] > curve[fi]:
                    curve[fi] = diff[vi]
            return curve, ANCHOR_REGION_PROMINENCE_MIN
    if action is not None:
        before_p, after_p, mode = action
        ident = _frame_scores(backend, [anchor], embeddings, views,
                              n_frames)[0][0]
        b = _frame_scores(backend, [before_p], embeddings, views,
                          n_frames)[0][0]
        a = _frame_scores(backend, [after_p], embeddings, views,
                          n_frames)[0][0]
        curve = transition_curve(b, a, video_ids, delta=3, mode=mode)
        finite = np.isfinite(curve)
        if not finite.any():
            return _robust_z(ident), ANCHOR_PROMINENCE_MIN
        filled = np.where(finite, curve, np.min(curve[finite]))
        return _robust_z(ident) + _robust_z(filled), ANCHOR_PROMINENCE_MIN
    swapped = contrast_swap(anchor)
    other = swapped if swapped.lower() != anchor.lower() \
        else "an empty scene with nothing happening"
    pair = _frame_scores(backend, [anchor, other], embeddings, views,
                         n_frames)[0]
    return pair[0] - pair[1], ANCHOR_PROMINENCE_MIN


def _search_index_impl(index_dir: Path, queries: list[dict], backend,
                 smoothing: bool = True, temporal_mode: str = "off",
                 transition_mode: str = "off",
                 fusion_weight: float | None = None,
                 rejection_mode: str = "off"
                 ) -> tuple[list[dict], list[dict]]:
    embeddings, frames, _config, views = load_index(index_dir)
    video_ids = [f["video_id"] for f in frames]
    times = np.array([f["time_s"] for f in frames], dtype=np.float64)
    answers, picks = [], []
    for qi, query in enumerate(queries):
        q_started = time.perf_counter()
        # Per-query processing (not one batched pass) so individual
        # query latency is measurable; exact-prompt caching makes the
        # repeated sub-prompts cheap after the first pass.
        text_emb = cached_embed_texts(backend, [query["text"]])
        view_cosines = text_emb @ embeddings.T
        raw, winning = fuse_view_scores(view_cosines, views, len(frames),
                                        [query["text"]],
                                        fixed_weight=fusion_weight)
        scores = raw[0]
        temporal_info = None
        target_text = query["text"]
        target_raw = None
        if temporal_mode == "order":
            parsed = parse_temporal_query(query["text"])
            if parsed is not None:
                target_text = parsed["target"]
                target_raw = _frame_scores(
                    backend, [target_text], embeddings, views,
                    len(frames))[0][0]
                curves, prom_min = [], ANCHOR_PROMINENCE_MIN
                for anchor in parsed["anchors"]:
                    curve, prom_min = _anchor_curve(
                        backend, anchor, parsed["region"], embeddings,
                        views, len(frames), video_ids, fusion_weight)
                    curves.append(curve)
                allowed, info = temporal_allowed(
                    scores, curves, video_ids, times, parsed["when"],
                    parsed["event"], prominence_min=prom_min)
                temporal_info = {**parsed, **info}
                scores = np.where(allowed, target_raw, -np.inf)
        transition_info = None
        if transition_mode == "auto":
            # Transition verbs are read from the *target* only: in
            # "After bending down..., show the customer upright" the
            # bending is the anchor, and boosting it picks the anchor
            # moment itself (baseline Q23 failure, V4 30.5 s).
            parsed_action = parse_action_transition(target_text)
            # No frame satisfies the order -> scores is all -inf and
            # np.min(scores[finite]) below would crash the whole run.
            # The answer is NOT_FOUND; skip transition scoring.
            if parsed_action is not None and np.isfinite(scores).any():
                before_p, after_p, mode = parsed_action
                b = _frame_scores(backend, [before_p], embeddings, views,
                                  len(frames))[0][0]
                a = _frame_scores(backend, [after_p], embeddings, views,
                                  len(frames))[0][0]
                curve = transition_curve(b, a, video_ids, delta=3, mode=mode)
                finite = np.isfinite(curve)
                if finite.any():
                    filled = np.where(finite, curve, np.min(curve[finite]))
                    base = np.where(np.isfinite(scores), scores,
                                    np.min(scores[np.isfinite(scores)]))
                    combined = _robust_z(base) + _robust_z(filled)
                    scores = np.where(np.isfinite(scores), combined, -np.inf)
                    transition_info = {"before": before_p, "after": after_p,
                                       "mode": mode, "delta_samples": 3}
        ranked = smooth_scores(np.where(np.isfinite(scores), scores, -1.0),
                               video_ids) if smoothing else scores
        ranked = np.where(np.isfinite(scores), ranked, -np.inf)
        # Verify the requested event, not the mask and not the anchor:
        # the order-masked curve (mostly -inf) distorts margin/peak/
        # duration (false Q05 rejection), while the full query still
        # contains the anchor words ("bending down...") that are
        # absent at the correct upright moment (false Q23 rejection).
        # Temporal picks are therefore verified against the unmasked
        # target curve and target text; others as calibrated.
        if temporal_info is not None and target_raw is not None:
            ranked_verify = smooth_scores(target_raw, video_ids) \
                if smoothing else target_raw
            verify_text = target_text
        else:
            ranked_verify = ranked
            verify_text = query["text"]
        impossible_order = bool(temporal_info
                                and temporal_info.get("order_unsatisfiable"))
        # Candidate shown on the contact sheet even when the answer is
        # NOT_FOUND: the full-query peak if no frame satisfies the order.
        best = int(np.argmax(ranked)) if np.isfinite(ranked).any() \
            else int(np.argmax(raw[0]))
        frame = frames[best]
        # Margin to the best *separated* runner-up (>2 s away or other video).
        separated = [i for i in range(len(frames))
                     if video_ids[i] != frame["video_id"]
                     or abs(times[i] - frame["time_s"]) > 2.0]
        runner_up = max((ranked[i] for i in separated), default=float("nan"))
        runner_up_verify = max((ranked_verify[i] for i in separated),
                               default=float("nan"))
        wv_best = views[int(winning[0][best])]
        rejection = None
        if rejection_mode == "auto" and not impossible_order:
            feats = rejection_features(
                index_dir, backend, embeddings, frames, views, verify_text,
                best, ranked_verify,
                (float(ranked_verify[best] - runner_up_verify)
                 if np.isfinite(ranked_verify[best])
                 and np.isfinite(runner_up_verify) else float('nan')),
                float(view_cosines[0][int(winning[0][best])]),
                wv_best["box"])
            score_r = rejection_score(feats)
            weakest = feats.get("_weakest_fact")
            vetoed = (weakest is not None
                      and weakest <= REJECTION_VETO_THRESHOLD)
            rejection = {"features": {k: round(v, 4) for k, v in feats.items()
                                      if not k.startswith("_")},
                         "swapped_query": feats["_swapped_query"],
                         "split": feats["_split"],
                         "decoys": feats.get("_decoys"),
                         "subject_lineup_margin":
                             feats.get("_subject_lineup_margin"),
                         "deletion_diff": feats.get("_deletion_diff"),
                         "context_margin": feats.get("_context_margin"),
                         "weakest_fact": weakest,
                         "veto_threshold": REJECTION_VETO_THRESHOLD,
                         "vetoed": bool(vetoed),
                         "unverified": feats.get("_unverified") or [],
                         "rejection_score": round(score_r, 4),
                         "threshold": REJECTION_THRESHOLD,
                         "accepted": bool(score_r >= REJECTION_THRESHOLD
                                          and not vetoed)}
        direction = None if impossible_order else direction_diagnostic(
            index_dir, frames, best, wv_best["box"], query["text"])
        # Clear opposite track vetoes direction; still/unresolved do not.
        direction_veto = bool(direction and direction.get("consistent") is False
                              and direction.get("dx_frac") is not None
                              and abs(direction["dx_frac"]) > 0.15)
        impossible = impossible_order
        if impossible or direction_veto or \
                (rejection is not None and not rejection["accepted"]):
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
        else:
            answers.append({
                "id": query["id"],
                "status": "FOUND",
                "video_id": frame["video_id"],
                "time_s": round(float(frame["time_s"]), 1),
                "score": round(float(ranked[best]), 4),
            })
        order = np.argsort(-ranked)
        top5, chosen = [], []
        for i in order:  # separated top-5 evidence frames
            if all(video_ids[i] != video_ids[j]
                   or abs(times[i] - times[j]) > 2.0 for j in chosen):
                chosen.append(int(i))
                wv = views[int(winning[0][i])]
                top5.append({"video_id": video_ids[i],
                             "time_s": round(float(times[i]), 1),
                             "score": round(float(ranked[i]), 4),
                             "winning_kind": wv["kind"], "box": wv["box"]})
            if len(top5) >= 5:
                break
        wv = views[int(winning[0][best])]
        picks.append({"query": query, "frame": frame,
                      "status": answers[-1]["status"],
                      "raw_score": float(raw[0][best]),
                      "score": float(ranked[best]),
                      "margin_to_separated_runner_up":
                          (float(ranked[best] - runner_up)
                           if np.isfinite(ranked[best])
                           and np.isfinite(runner_up) else float('nan')),
                      "winning_view": {"kind": wv["kind"], "box": wv["box"]},
                      "raw_cosine_winning_view":
                          float(view_cosines[0][int(winning[0][best])]),
                      "top5": top5,
                      "direction": direction,
                      "direction_veto": direction_veto,
                      "order_unsatisfiable": impossible,
                      "latency_s": None,  # filled below, after sync
                      "temporal": temporal_info,
                      "transition": transition_info,
                      "rejection": rejection})
        if hasattr(backend, "sync"):
            backend.sync()
        picks[-1]["latency_s"] = time.perf_counter() - q_started
    return answers, picks


def search_index(index_dir: Path, queries: list[dict], backend,
                 smoothing: bool = True, temporal_mode: str = "off",
                 transition_mode: str = "off",
                 fusion_weight: float | None = None,
                 rejection_mode: str = "off"
                 ) -> tuple[list[dict], list[dict]]:
    """Search, isolating failures per query.

    One bad query (e.g. an order no frame satisfies, combined with an
    action verb) must return NOT_FOUND for that query, not crash the
    run and lose every other answer. Index-load errors still raise:
    those affect all queries equally.
    """
    _emb, frames, _config, _views = load_index(index_dir)
    answers, picks = [], []
    for query in queries:
        try:
            a, p = _search_index_impl(index_dir, [query], backend, smoothing,
                                      temporal_mode, transition_mode,
                                      fusion_weight, rejection_mode)
            answers += a; picks += p
        except Exception as exc:
            answers.append({"id": query["id"], "status": "NOT_FOUND"})
            picks.append({"query": query, "frame": frames[0],
                          "status": "NOT_FOUND", "error": str(exc),
                          "raw_score": float("nan"), "score": float("nan"),
                          "margin_to_separated_runner_up": float("nan"),
                          "winning_view": {"kind": "full",
                                           "box": [0, 0, 1, 1]},
                          "raw_cosine_winning_view": float("nan"),
                          "top5": [], "direction": None,
                          "direction_veto": False,
                          "order_unsatisfiable": False, "latency_s": 0.0,
                          "temporal": None, "transition": None,
                          "rejection": None})
    return answers, picks


def write_contact_sheet_svg(jpg_path: Path, svg_path: Path | None = None) -> Path:
    """SVG wrapper embedding the contact-sheet JPEG at its true size.

    The committed contact_sheet.svg once declared height=1744 for a
    2336px-tall image, so it displayed shrunken; dimensions here come
    from the image itself.
    """
    jpg_path = Path(jpg_path)
    svg_path = Path(svg_path) if svg_path else jpg_path.with_suffix(".svg")
    with Image.open(jpg_path) as img:
        w, h = img.size
    b64 = base64.b64encode(jpg_path.read_bytes()).decode()
    svg_path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" '
        f'href="data:image/jpeg;base64,{b64}"/></svg>')
    return svg_path


def make_contact_sheet(index_dir: Path, picks: list[dict], out_path: Path,
                       known_misses: set[str] | None = None,
                       rejected: set[str] | None = None) -> None:
    known_misses = known_misses or set()
    # Any NOT_FOUND answer (rejection, impossible order, direction
    # veto, per-query error) is marked, not only rejection failures.
    rejected = set(rejected or set()) | {
        pick["query"]["id"] for pick in picks
        if pick.get("status") == "NOT_FOUND"
        or pick.get("order_unsatisfiable") or pick.get("direction_veto")
        or (pick.get("rejection") and not pick["rejection"]["accepted"])}
    cols = min(3, max(1, len(picks)))
    rows = (len(picks) + cols - 1) // cols
    cell_w, img_h, label_h = 340, 200, 92
    sheet = Image.new("RGB", (cols * cell_w, rows * (img_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, pick in enumerate(picks):
        x, y = (i % cols) * cell_w, (i // cols) * (img_h + label_h)
        thumb_path = index_dir / pick["frame"]["thumb"]
        if thumb_path.exists():
            thumb = Image.open(thumb_path).convert("RGB")
            thumb.thumbnail((cell_w - 8, img_h - 8))
            sheet.paste(thumb, (x + 4, y + 4))
            wv = pick.get("winning_view") or {}
            box = wv.get("box")
            if box and box != [0, 0, 1, 1]:  # draw the winning zoom box
                draw.rectangle(
                    [x + 4 + box[0] * thumb.width, y + 4 + box[1] * thumb.height,
                     x + 4 + box[2] * thumb.width, y + 4 + box[3] * thumb.height],
                    outline=(0, 160, 0), width=3)
        q = pick["query"]
        miss = q["id"] in known_misses or q["id"] in rejected
        if miss:  # red frame so a known miss never looks like a hit
            draw.rectangle([x + 1, y + 1, x + cell_w - 2, y + img_h + label_h - 2],
                           outline=(200, 0, 0), width=4)
        lines = [f"{q['id']}  {pick['frame']['video_id']}  "
                 f"t={pick['frame']['time_s']:.1f}s  score={pick['score']:.4f}"]
        if q["id"] in rejected:
            lines.append("NOT_FOUND (candidate shown)")
        elif miss:
            lines.append("KNOWN MISS (manual check)")
        lines += textwrap.wrap(q["text"], width=40)[:3]
        for j, line in enumerate(lines):
            colour = (200, 0, 0) if (miss and j == 1) else "black"
            draw.text((x + 6, y + img_h + 4 + j * 17), line, fill=colour)
    sheet.save(out_path, quality=88)


def cmd_search(args) -> int:
    index_dir = Path(args.index)
    queries = json.loads(Path(args.queries).read_text())
    if not isinstance(queries, list) or not all(
            isinstance(q, dict) and "id" in q and "text" in q for q in queries):
        print("Queries file must be a JSON array of {id, text} objects.",
              file=sys.stderr)
        return 2
    _emb, _frames, config, _views = load_index(index_dir)

    # Backend/model must match the index exactly; never silently substitute.
    index_backend = config.get("backend")
    if args.backend is not None:
        requested = BACKEND_ALIASES.get(args.backend, args.backend)
        if requested != index_backend:
            print(f"ERROR: index was built with backend {index_backend!r} "
                  f"(model {config.get('model')!r}); refusing to search with "
                  f"{requested!r}. Re-index or pass the matching --backend.",
                  file=sys.stderr)
            return 2
    if args.model is not None and args.model != config.get("model"):
        print(f"ERROR: index model is {config.get('model')!r}; refusing to "
              f"search with {args.model!r}.", file=sys.stderr)
        return 2
    backend_kind = {v: k for k, v in BACKEND_ALIASES.items()}.get(
        index_backend, index_backend)
    backend = make_backend(backend_kind, config.get("model"),
                           config.get("model_revision"))

    smoothing = not args.no_smoothing
    # Default: ONE pass. The 1 warm-up + 3 timed passes protocol is
    # benchmarking, not searching, and lives behind --benchmark (it
    # made every normal search run four times).
    benchmark = getattr(args, "benchmark", False)
    cold_started = time.perf_counter()
    answers, picks = search_index(index_dir, queries, backend, smoothing,
                                  args.temporal_mode, args.transition_mode,
                                  args.fusion_weight,
                                  args.rejection_mode)  # cold / only pass
    if hasattr(backend, "sync"):
        backend.sync()
    cold_pass_s = time.perf_counter() - cold_started
    warm_runs, per_query_s = [], {q["id"]: [] for q in queries}
    if benchmark:
        for _ in range(3):
            started = time.perf_counter()
            answers, picks = search_index(index_dir, queries, backend,
                                          smoothing, args.temporal_mode,
                                          args.transition_mode,
                                          args.fusion_weight,
                                          args.rejection_mode)
            if hasattr(backend, "sync"):
                backend.sync()
            warm_runs.append(time.perf_counter() - started)
            for pick in picks:
                per_query_s[pick["query"]["id"]].append(pick["latency_s"])
    else:
        for pick in picks:
            per_query_s[pick["query"]["id"]].append(pick["latency_s"])
    warm_s = float(np.median(warm_runs)) if warm_runs else cold_pass_s
    all_lat = [t for ts in per_query_s.values() for t in ts] or [0.0]
    latency = {
        "benchmark": bool(benchmark),
        "cold_first_pass_s": round(cold_pass_s, 4),
        "warm_pass_runs_s": [round(t, 4) for t in warm_runs],
        "warm_pass_median_s": round(warm_s, 4) if warm_runs else None,
        "per_query_median_s": round(float(np.median(all_lat)), 4),
        "per_query_p95_s": round(float(np.percentile(all_lat, 95)), 4),
        "per_query_s": {k: [round(t, 4) for t in v]
                        for k, v in per_query_s.items()},
        "protocol": ("1 warm-up pass + 3 timed passes of the full query "
                     "list; individual queries timed incl. feature "
                     "extraction and verification; GPU synchronised "
                     "before timing reads" if benchmark else
                     "single pass (pass --benchmark for the 1 warm-up + "
                     "3 timed passes protocol); individual queries timed "
                     "incl. feature extraction and verification"),
        "caching": ("in-process exact-prompt text-embedding cache, "
                    "index-load cache and median-thumbnail cache persist "
                    "across passes; verification images are re-embedded "
                    "every pass; nothing is cached across processes"),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps_json(answers, indent=2))
    sheet_path = out_path.parent / "contact_sheet.jpg"
    rejected = {a["id"] for a in answers if a["status"] == "NOT_FOUND"}
    make_contact_sheet(index_dir, picks, sheet_path,
                       set(args.known_miss or []), rejected)
    write_contact_sheet_svg(sheet_path)
    metrics = {
        "model": config.get("model"),
        "model_revision": config.get("model_revision"),
        "backend": config.get("backend"),
        "device": getattr(backend, "device", config.get("device")),
        "torch_threads": getattr(backend, "threads", None),
        "preprocess": config.get("preprocess"),
        "views_per_frame": config.get("views_per_frame"),
        "views_total": config.get("views_total"),
        "views_by_kind": config.get("views_by_kind"),
        "smoothing": smoothing,
        "temporal_mode": args.temporal_mode,
        "transition_mode": args.transition_mode,
        "rejection_mode": args.rejection_mode,
        "fusion_weight": args.fusion_weight,
        "frames_processed": config.get("frames_processed"),
        "index_bytes": config.get("index_bytes"),
        "embeddings_file_bytes": config.get("embeddings_file_bytes"),
        "thumbnails_bytes": config.get("thumbnails_bytes"),
        "indexing_time_s": config.get("indexing_time_s"),
        "warm_query_latency_s_for_all_queries": round(warm_s, 4),
        "warm_query_latency_runs_s": [round(t, 4) for t in warm_runs],
        "warm_query_latency_statistic": ("median of 3 warm passes"
                                         if benchmark else
                                         "single pass (no --benchmark)"),
        "latency": latency,
        "queries": len(queries),
        "picks": [{"id": p["query"]["id"], "status": p.get("status"),
                   "error": p.get("error"),
                   "video_id": p["frame"]["video_id"],
                   "time_s": p["frame"]["time_s"],
                   "score": round(p["score"], 4),
                   "score_raw_full_query": round(p["raw_score"], 4),
                   "margin_to_separated_runner_up":
                       round(p["margin_to_separated_runner_up"], 4),
                   "winning_view": p.get("winning_view"),
                   "raw_cosine_winning_view":
                       round(p.get("raw_cosine_winning_view", float("nan")), 4),
                   "transition": p.get("transition"),
                   "rejection": p.get("rejection"),
                   "top5": p.get("top5"),
                   "direction": p.get("direction"),
                   "temporal": p["temporal"]} for p in picks],
    }
    (out_path.parent / "metrics.json").write_text(dumps_json(metrics, indent=2))
    print(dumps_json(answers, indent=2))
    print(f"Wrote {out_path}, {sheet_path}, metrics.json "
          f"({'median warm' if benchmark else 'single-pass'} query "
          f"latency {warm_s * 1000:.0f} ms for {len(queries)} queries"
          f"{', runs ' + str([round(t, 3) for t in warm_runs]) + ' s' if benchmark else ''})")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Sample + embed videos, save index to disk")
    p_index.add_argument("--videos", required=True, help="Directory of videos (named by ID)")
    p_index.add_argument("--out", required=True, help="Index output directory")
    p_index.add_argument("--fps", type=float, default=2.0, help="Sampling rate (default 2)")
    p_index.add_argument("--preprocess", choices=PREPROCESS_MODES,
                         default=DEFAULT_PREPROCESS,
                         help=f"Frame preprocessing (default {DEFAULT_PREPROCESS})")
    p_index.add_argument("--model", default=DEFAULT_MODEL)
    p_index.add_argument("--model-revision", default=None,
                         help="HF revision (default: pinned revision of the "
                              "default model)")
    p_index.add_argument("--backend", choices=tuple(BACKEND_ALIASES), default="clip",
                         help="Embedding backend, explicit (default clip = "
                              "Transformers CLIP; open-clip and fallback are "
                              "different models, never auto-selected)")
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="Query a saved index")
    p_search.add_argument("--index", required=True)
    p_search.add_argument("--queries", required=True)
    p_search.add_argument("--out", required=True)
    p_search.add_argument("--model", default=None,
                          help="Must match the index model if given")
    p_search.add_argument("--backend", choices=tuple(BACKEND_ALIASES), default=None,
                          help="Must match the index backend if given")
    p_search.add_argument("--no-smoothing", action="store_true",
                          help="Rank by raw cosine, no temporal smoothing")
    p_search.add_argument("--temporal-mode", choices=("off", "order"),
                          default="order",
                          help="order: after/before event-order handling "
                               "(default order; off = Stage 3 baseline)")
    p_search.add_argument("--transition-mode", choices=("off", "auto"),
                          default="auto",
                          help="auto: for action verbs (getting up, bending) "
                               "add transition-curve score (default auto)")
    p_search.add_argument("--fusion-weight", type=float, default=None,
                          help="Fixed zoom fusion weight for every query "
                               "(default: query-adaptive colour rule, which "
                               "is tuned on Q01-Q13; use this to ablate it)")
    p_search.add_argument("--rejection-mode", choices=("off", "auto"),
                          default="auto",
                          help="auto: Stage 3 contrast/erase/joint-evidence "
                               "rejection; weak candidates return NOT_FOUND "
                               "(default auto; off = always FOUND)")
    p_search.add_argument("--benchmark", action="store_true",
                          help="Run 1 warm-up + 3 timed passes and report "
                               "warm median/p95 latency (default: a "
                               "single search pass)")
    p_search.add_argument("--known-miss", action="append", default=None,
                          metavar="QUERY_ID",
                          help="Mark this query as a known miss on the "
                               "contact sheet (manual verification)")
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
