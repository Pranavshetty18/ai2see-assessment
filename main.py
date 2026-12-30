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
and ``tiles`` (3 overlapping square tiles, max score across tiles). The
default was chosen by measuring all three on the Stage 1 queries (see
README "Preprocessing comparison"). Embeddings are L2-normalised and saved
(``index.npz`` + ``metadata.json`` + thumbnails + ``config.json`` with model
revision, package versions, video SHA-256 and every preprocessing choice).
A query is cleaned (leading "Find/Show" removed), embedded under three prompt
templates whose embeddings are averaged, and scored by cosine similarity,
lightly smoothed over neighbouring sampled frames of the same video
(0.25/0.5/0.25; ``--no-smoothing`` disables). The reported ``score`` is that
smoothed cosine (a ranking score, not a probability). ``status`` is always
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
PREPROCESS_MODES = ("centre", "letterbox", "tiles")
DEFAULT_PREPROCESS = "letterbox"  # chosen by measurement; see README comparison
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


def preprocess_image(image: Image.Image, mode: str) -> list[Image.Image]:
    """Return the view(s) of one frame to embed, per preprocessing mode.

    centre:    the frame unchanged; the CLIP processor centre-crops it
               (on 16:9 this discards ~44% of the width).
    letterbox: whole frame scaled to fit 224x224, padded top/bottom with
               black, so nothing is cropped but objects shrink.
    tiles:     3 overlapping square tiles (left / centre / right, each
               height x height) covering the full width; search takes the
               max score across tiles, so small/off-centre objects get a
               full-resolution view. Costs 3x the embedding work.
    """
    if mode == "centre":
        return [image]
    if mode == "letterbox":
        w, h = image.size
        scale = 224 / max(w, h)
        resized = image.resize((round(w * scale), round(h * scale)),
                               Image.BICUBIC)
        canvas = Image.new("RGB", (224, 224), (0, 0, 0))
        canvas.paste(resized, ((224 - resized.width) // 2,
                               (224 - resized.height) // 2))
        return [canvas]
    if mode == "tiles":
        w, h = image.size
        if w <= h:  # portrait/square: one tile is the whole frame
            return [image]
        starts = [0, (w - h) // 2, w - h]
        return [image.crop((x, 0, x + h, h)) for x in starts]
    raise ValueError(f"Unknown preprocess mode: {mode}")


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
               thumbs: list[Image.Image], config: dict) -> None:
    """embeddings: (n_frames, n_views, dim)."""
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
    data = np.load(index_dir / "index.npz", allow_pickle=False)
    frames = json.loads((index_dir / "metadata.json").read_text())
    config = json.loads((index_dir / "config.json").read_text())
    embeddings = data["embeddings"]
    if embeddings.ndim == 2:  # legacy single-view index
        embeddings = embeddings[:, None, :]
    return l2_normalise(embeddings), frames, config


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
    frames, view_images, thumbs, video_info = [], [], [], {}
    views_per_frame = None
    for path in paths:
        video_id = path.stem  # files are named by video ID, per the brief
        info: dict = {"sha256": sha256_file(path)}
        count = 0
        for time_s, image in sample_video(path, args.fps, info):
            views = preprocess_image(image, args.preprocess)
            if views_per_frame is None:
                views_per_frame = len(views)
            elif len(views) != views_per_frame:
                raise RuntimeError("Inconsistent view count across frames; "
                                   "mixed aspect ratios need per-frame views.")
            frames.append({"video_id": video_id, "time_s": round(float(time_s), 3)})
            view_images.extend(views)
            thumb = image.copy()
            thumb.thumbnail((320, 320))
            thumbs.append(thumb)
            count += 1
        info["frames_sampled"] = count
        video_info[video_id] = info
        print(f"{video_id}: sampled {count} frames at ~{args.fps} fps "
              f"({args.preprocess}, {views_per_frame} view(s)/frame)")
    if not frames:
        print("No frames sampled.", file=sys.stderr)
        return 2

    decode_s = time.perf_counter() - started
    embed_started = time.perf_counter()
    flat = backend.embed_images(view_images)
    embed_s = time.perf_counter() - embed_started
    embeddings = flat.reshape(len(frames), views_per_frame, -1)
    elapsed = time.perf_counter() - started
    config = {
        "model": backend.model_id,
        "model_revision": getattr(backend, "model_revision", None),
        "backend": backend.name,
        "device": backend.device,
        "preprocess": args.preprocess,
        "views_per_frame": views_per_frame,
        "sample_fps": args.fps,
        "prompt_templates": list(PROMPT_TEMPLATES),
        "smoothing_kernel": list(SMOOTHING_KERNEL),
        "frames_processed": len(frames),
        "videos": video_info,
        "embedding_dim": int(embeddings.shape[2]),
        "indexing_time_s": round(elapsed, 3),
        "decode_sample_time_s": round(decode_s, 3),
        "embed_time_s": round(embed_s, 3),
        "package_versions": package_versions(),
        "score": "smoothed cosine similarity (max across views); ranking "
                 "score, not a probability",
    }
    save_index(Path(args.out), embeddings, frames, thumbs, config)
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
# Search + contact sheet
# --------------------------------------------------------------------------- #
def _raw_scores(backend, texts, embeddings):
    """Cosine of each text vs each frame, max across views: (n_texts, n_frames)."""
    text_emb = backend.embed_texts(texts)
    return np.einsum("qd,fvd->qfv", text_emb, embeddings).max(axis=2)


def search_index(index_dir: Path, queries: list[dict], backend,
                 smoothing: bool = True, temporal_mode: str = "off"
                 ) -> tuple[list[dict], list[dict]]:
    embeddings, frames, _config = load_index(index_dir)
    video_ids = [f["video_id"] for f in frames]
    times = np.array([f["time_s"] for f in frames], dtype=np.float64)
    raw = _raw_scores(backend, [q["text"] for q in queries], embeddings)
    answers, picks = [], []
    for qi, query in enumerate(queries):
        scores = raw[qi]
        temporal_info = None
        if temporal_mode == "order":
            parsed = parse_temporal_query(query["text"])
            if parsed is not None:
                target, anchors, when = parsed
                target_raw = _raw_scores(backend, [target], embeddings)[0]
                anchor_raw = _raw_scores(backend, anchors, embeddings)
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
        picks.append({"query": query, "frame": frame,
                      "raw_score": float(raw[qi][best]),
                      "score": float(ranked[best]),
                      "margin_to_separated_runner_up":
                          float(ranked[best] - runner_up),
                      "temporal": temporal_info})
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
    _emb, _frames, config = load_index(index_dir)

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
                                  args.temporal_mode)  # warm-up pass
    # Median of 3 warm runs: a single timing is noise at this scale.
    warm_runs = []
    for _ in range(3):
        started = time.perf_counter()
        answers, picks = search_index(index_dir, queries, backend, smoothing,
                                      args.temporal_mode)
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
        "smoothing": smoothing,
        "temporal_mode": args.temporal_mode,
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
    p_search.add_argument("--known-miss", action="append", default=None,
                          metavar="QUERY_ID",
                          help="Mark this query as a known miss on the "
                               "contact sheet (manual verification)")
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
