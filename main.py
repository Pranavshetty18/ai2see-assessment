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
duplicate motion crops). Letterbox remains the default: zoom gained one
strict query for ~8.7x indexing time on its tuning queries. Embeddings are L2-normalised and saved
(``index.npz`` + ``metadata.json`` + thumbnails + ``config.json`` with model
revision, package versions, video SHA-256 and every preprocessing choice).
A query is cleaned (leading "Find/Show" removed), embedded under three prompt
templates whose embeddings are averaged, and scored by cosine similarity
(fused per-kind z in zoom/split modes; raw winning-view cosine is recorded
in metrics.json), lightly smoothed over neighbouring sampled frames of
the same video (0.25/0.5/0.25; ``--no-smoothing`` disables). The reported
``score`` is a ranking score, not a probability.
``--transition-mode auto`` adds a before/after pose-change curve for
action verbs (getting up, bending); off by default. ``status`` is always
``FOUND`` in this baseline: no calibrated rejection threshold exists yet
(a wrong pick can outscore a correct one), so Stage 3 must add one.

Backends are explicit, never silent: default is Transformers CLIP; the
open_clip LAION weights are a *different model* and are used only with
``--backend open-clip``; the colour-histogram smoke-test backend only with
``--backend fallback``. Search refuses to run if the requested backend/model
differs from the one recorded in the index config.

``--temporal-mode order`` is a separate, switchable experiment (off by
default, so the baseline stays honest): for "X after Y are gone" / "X before
Y" queries it finds the anchor event's sustained interval from its
score-vs-time curve and ranks the target only after/before it.

Only Python + PyTorch + OpenCV + Transformers are used. No TensorRT, Jetson,
DeepStream or ROS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import textwrap
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
PROMPT_TEMPLATES = ("{}", "a video frame showing {}", "a surveillance camera view of {}")
DEFAULT_MODEL = "openai/clip-vit-base-patch32"
# Pinned HF revision of DEFAULT_MODEL used for the recorded Stage 1 run.
DEFAULT_MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SMOOTHING_KERNEL = (0.25, 0.5, 0.25)
PREPROCESS_MODES = ("centre", "letterbox", "tiles", "zoom", "split")
# Default stays letterbox: zoom gained 1 strict query (Q12) for ~8.7x
# indexing time on the tuning queries, which does not prove it on unseen
# video. Zoom/split are switchable experiments until a cheaper split
# index beats letterbox on queries it was not tuned on.
DEFAULT_PREPROCESS = "letterbox"
ZOOM_FULL_WEIGHT = 0.45   # scene/large/temporal queries
ZOOM_VIEW_WEIGHT = 0.55
DETAIL_ZOOM_WEIGHT = 0.90  # colour/attribute-detail queries: trust zoom
# Colour/pattern words signal detail that letterboxing shrinks below a
# CLIP patch (green shoes, orange packets); scene queries have none.
DETAIL_CUES = {"red", "pink", "orange", "yellow", "green", "blue",
               "purple", "brown", "black", "white", "silver", "gold",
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
    (out_dir / "metadata.json").write_text(json.dumps(frames, indent=2))
    if views is not None:
        (out_dir / "views.json").write_text(json.dumps(views, indent=2))
    config = dict(config)
    config["embeddings_file_bytes"] = (out_dir / "index.npz").stat().st_size
    config["thumbnails_bytes"] = sum(
        p.stat().st_size for p in thumb_dir.iterdir() if p.is_file())
    config["index_bytes"] = sum(
        p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    # index_bytes excludes config.json itself (written next); add its size.
    config["index_bytes"] += len(json.dumps(config, indent=2))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))


def load_index(index_dir: Path):
    """Return (embeddings (n_views, dim), frames, config, views)."""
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
    return l2_normalise(embeddings), frames, config, views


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

    for path in paths:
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
        info["frames_sampled"] = count
        video_info[video_id] = info
        print(f"{video_id}: sampled {count} frames at ~{args.fps} fps "
              f"({args.preprocess})")
    if not frames:
        print("No frames sampled.", file=sys.stderr)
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
        "preprocess": args.preprocess,
        "views_total": len(views_meta),
        "embedded_views": int(n_jobs),
        "reused_views": int(len(views_meta) - n_jobs),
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
    print(json.dumps(saved, indent=2))
    print(f"Index written to {args.out} ({saved['index_bytes'] / 1e6:.2f} MB, "
          f"{len(frames)} frames, {elapsed:.1f}s)")
    return 0


# --------------------------------------------------------------------------- #
# Temporal-order experiment (switchable, off by default)
# --------------------------------------------------------------------------- #
def parse_temporal_query(text: str):
    """Split 'X after Y are gone' / 'X before Y' into (target, anchors, when).

    Returns None if no temporal clause is present. Anchors are split on
    'and' so 'the bus and bicycle' gives two anchor phrases.
    """
    cleaned = clean_query(text)
    match = re.search(r"\b(after|before|once)\b\s+(.+)$", cleaned, flags=re.I)
    if not match:
        return None
    when = "before" if match.group(1).lower() == "before" else "after"
    target = cleaned[:match.start()].strip()
    anchor_clause = match.group(2).strip()
    anchor_clause = re.sub(
        r"\b(are|is|were|was|have|has)?\s*(gone|left|passed|finished|over)\b.*$",
        "", anchor_clause, flags=re.I).strip()
    anchors = [a.strip(" ,") for a in re.split(r"\band\b|,", anchor_clause)
               if a.strip(" ,")]
    if not target or not anchors:
        return None
    return target, anchors, when


def sustained_interval(scores: np.ndarray):
    """First/last sustained above-threshold run (hysteresis), or None.

    High threshold = median + 0.5*(max-median); low = median + 0.25*(...).
    A run must span >=2 samples above low and peak above high, so a single
    spike does not count as the event.
    """
    if len(scores) == 0:
        return None
    median, peak = float(np.median(scores)), float(np.max(scores))
    if peak <= median:
        return None
    high = median + 0.5 * (peak - median)
    low = median + 0.25 * (peak - median)
    runs, start = [], None
    for i, s in enumerate(scores):
        if s > low and start is None:
            start = i
        elif s <= low and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(scores) - 1))
    runs = [(a, b) for a, b in runs
            if b - a + 1 >= 2 and float(np.max(scores[a:b + 1])) > high]
    if not runs:
        return None
    return runs[0][0], runs[-1][1]  # first start, last end (sample indices)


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
    text_emb = backend.embed_texts(texts)
    view_scores = text_emb @ embeddings.T
    return fuse_view_scores(view_scores, views, n_frames, texts)


def search_index(index_dir: Path, queries: list[dict], backend,
                 smoothing: bool = True, temporal_mode: str = "off",
                 transition_mode: str = "off",
                 fusion_weight: float | None = None
                 ) -> tuple[list[dict], list[dict]]:
    embeddings, frames, _config, views = load_index(index_dir)
    video_ids = [f["video_id"] for f in frames]
    times = np.array([f["time_s"] for f in frames], dtype=np.float64)
    _text_emb = backend.embed_texts([q["text"] for q in queries])
    view_cosines = _text_emb @ embeddings.T  # raw, query-independent scale
    raw, winning = fuse_view_scores(view_cosines, views, len(frames),
                                    [q["text"] for q in queries],
                                    fixed_weight=fusion_weight)
    answers, picks = [], []
    for qi, query in enumerate(queries):
        scores = raw[qi]
        temporal_info = None
        if temporal_mode == "order":
            parsed = parse_temporal_query(query["text"])
            if parsed is not None:
                target, anchors, when = parsed
                target_raw = _frame_scores(backend, [target], embeddings,
                                           views, len(frames))[0][0]
                anchor_raw = _frame_scores(backend, anchors, embeddings,
                                           views, len(frames))[0]
                allowed = np.zeros(len(frames), dtype=bool)
                cutoffs = {}
                for vid in dict.fromkeys(video_ids):
                    idx = [i for i, v in enumerate(video_ids) if v == vid]
                    anchor_score = anchor_raw[:, idx].max(axis=0)
                    if smoothing:
                        anchor_score = smooth_scores(anchor_score, [vid] * len(idx))
                    interval = sustained_interval(anchor_score)
                    if interval is None:
                        continue
                    first, last = interval
                    if when == "after":
                        cutoff = times[idx[last]]
                        cutoffs[vid] = {"anchor_last_seen_s": float(cutoff)}
                        for i in idx:
                            allowed[i] = times[i] > cutoff
                    else:
                        cutoff = times[idx[first]]
                        cutoffs[vid] = {"anchor_first_seen_s": float(cutoff)}
                        for i in idx:
                            allowed[i] = times[i] < cutoff
                temporal_info = {"target": target, "anchors": anchors,
                                 "when": when, "cutoffs": cutoffs,
                                 "anchor_found": bool(cutoffs)}
                if cutoffs:
                    scores = np.where(allowed, target_raw, -np.inf)
                else:  # no anchor evidence: fall back to target-only ranking
                    scores = target_raw
        transition_info = None
        if transition_mode == "auto":
            parsed_action = parse_action_transition(query["text"])
            if parsed_action is not None:
                before_p, after_p, mode = parsed_action
                b = _frame_scores(backend, [before_p], embeddings, views,
                                  len(frames))[0][0]
                a = _frame_scores(backend, [after_p], embeddings, views,
                                  len(frames))[0][0]
                curve = transition_curve(b, a, video_ids, delta=3, mode=mode)
                finite = np.isfinite(curve)
                if finite.any():
                    filled = np.where(finite, curve, np.min(curve[finite]))
                    # Identity (who/where) + change (when): z of each, so
                    # neither scale dominates. Off by default; measured in
                    # experiments/ablation_stage2.json.
                    scores = _robust_z(np.where(np.isfinite(scores), scores,
                                                np.min(scores[np.isfinite(scores)]))) \
                        + _robust_z(filled)
                    transition_info = {"before": before_p, "after": after_p,
                                       "mode": mode, "delta_samples": 3}
        ranked = smooth_scores(np.where(np.isfinite(scores), scores, -1.0),
                               video_ids) if smoothing else scores
        ranked = np.where(np.isfinite(scores), ranked, -np.inf)
        best = int(np.argmax(ranked))
        frame = frames[best]
        # Margin to the best *separated* runner-up (>2 s away or other video).
        separated = [i for i in range(len(frames))
                     if video_ids[i] != frame["video_id"]
                     or abs(times[i] - frame["time_s"]) > 2.0]
        runner_up = max((ranked[i] for i in separated), default=float("nan"))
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
                wv = views[int(winning[qi][i])]
                top5.append({"video_id": video_ids[i],
                             "time_s": round(float(times[i]), 1),
                             "score": round(float(ranked[i]), 4),
                             "winning_kind": wv["kind"], "box": wv["box"]})
            if len(top5) >= 5:
                break
        wv = views[int(winning[qi][best])]
        picks.append({"query": query, "frame": frame,
                      "raw_score": float(raw[qi][best]),
                      "score": float(ranked[best]),
                      "margin_to_separated_runner_up":
                          float(ranked[best] - runner_up),
                      "winning_view": {"kind": wv["kind"], "box": wv["box"]},
                      "raw_cosine_winning_view":
                          float(view_cosines[qi][int(winning[qi][best])]),
                      "top5": top5,
                      "temporal": temporal_info,
                      "transition": transition_info})
    return answers, picks


def make_contact_sheet(index_dir: Path, picks: list[dict], out_path: Path,
                       known_misses: set[str] | None = None) -> None:
    known_misses = known_misses or set()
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
        miss = q["id"] in known_misses
        if miss:  # red frame so a known miss never looks like a hit
            draw.rectangle([x + 1, y + 1, x + cell_w - 2, y + img_h + label_h - 2],
                           outline=(200, 0, 0), width=4)
        lines = [f"{q['id']}  {pick['frame']['video_id']}  "
                 f"t={pick['frame']['time_s']:.1f}s  score={pick['score']:.4f}"]
        if miss:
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
    answers, picks = search_index(index_dir, queries, backend, smoothing,
                                  args.temporal_mode, args.transition_mode,
                                  args.fusion_weight)  # warm-up pass
    # Median of 3 warm runs: a single timing is noise at this scale.
    warm_runs = []
    for _ in range(3):
        started = time.perf_counter()
        answers, picks = search_index(index_dir, queries, backend, smoothing,
                                      args.temporal_mode, args.transition_mode,
                                      args.fusion_weight)
        warm_runs.append(time.perf_counter() - started)
    warm_runs_sorted = sorted(warm_runs)
    warm_s = warm_runs_sorted[len(warm_runs_sorted) // 2]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(answers, indent=2))
    sheet_path = out_path.parent / "contact_sheet.jpg"
    make_contact_sheet(index_dir, picks, sheet_path, set(args.known_miss or []))
    metrics = {
        "model": config.get("model"),
        "model_revision": config.get("model_revision"),
        "backend": config.get("backend"),
        "device": config.get("device"),
        "preprocess": config.get("preprocess"),
        "views_per_frame": config.get("views_per_frame"),
        "views_total": config.get("views_total"),
        "views_by_kind": config.get("views_by_kind"),
        "smoothing": smoothing,
        "temporal_mode": args.temporal_mode,
        "transition_mode": args.transition_mode,
        "fusion_weight": args.fusion_weight,
        "frames_processed": config.get("frames_processed"),
        "index_bytes": config.get("index_bytes"),
        "embeddings_file_bytes": config.get("embeddings_file_bytes"),
        "thumbnails_bytes": config.get("thumbnails_bytes"),
        "indexing_time_s": config.get("indexing_time_s"),
        "warm_query_latency_s_for_all_queries": round(warm_s, 4),
        "warm_query_latency_runs_s": [round(t, 4) for t in warm_runs],
        "warm_query_latency_statistic": "median of 3 warm runs",
        "queries": len(queries),
        "picks": [{"id": p["query"]["id"], "video_id": p["frame"]["video_id"],
                   "time_s": p["frame"]["time_s"],
                   "score": round(p["score"], 4),
                   "score_raw_full_query": round(p["raw_score"], 4),
                   "margin_to_separated_runner_up":
                       round(p["margin_to_separated_runner_up"], 4),
                   "winning_view": p.get("winning_view"),
                   "raw_cosine_winning_view":
                       round(p.get("raw_cosine_winning_view", float("nan")), 4),
                   "transition": p.get("transition"),
                   "top5": p.get("top5"),
                   "temporal": p["temporal"]} for p in picks],
    }
    (out_path.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(answers, indent=2))
    print(f"Wrote {out_path}, {sheet_path}, metrics.json "
          f"(median warm query latency {warm_s * 1000:.0f} ms for "
          f"{len(queries)} queries, runs "
          f"{[round(t, 3) for t in warm_runs]} s)")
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
    p_search.add_argument("--temporal-mode", choices=("off", "order"), default="off",
                          help="order: experimental after/before handling "
                               "(default off = honest baseline)")
    p_search.add_argument("--transition-mode", choices=("off", "auto"),
                          default="off",
                          help="auto: for action verbs (getting up, bending) "
                               "add transition-curve score (default off)")
    p_search.add_argument("--fusion-weight", type=float, default=None,
                          help="Fixed zoom fusion weight for every query "
                               "(default: query-adaptive colour rule, which "
                               "is tuned on Q01-Q13; use this to ablate it)")
    p_search.add_argument("--known-miss", action="append", default=None,
                          metavar="QUERY_ID",
                          help="Mark this query as a known miss on the "
                               "contact sheet (manual verification)")
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
