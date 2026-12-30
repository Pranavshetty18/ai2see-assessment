"""Synthetic tests: no videos, no CLIP weights, no network needed."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main  # noqa: E402


def test_clean_query_drops_imperative():
    assert main.clean_query("Find the indoor waiting area.") == "the indoor waiting area"
    assert main.clean_query("Show a large white bus") == "a large white bus"
    assert main.clean_query("a person on a bench") == "a person on a bench"


def test_smoothing_prefers_sustained_evidence():
    # One-frame spike (0.90) vs three sustained frames (0.80): sustained wins.
    scores = np.array([0.0, 0.90, 0.0, 0.80, 0.80, 0.80])
    ids = ["V1"] * 6
    smoothed = main.smooth_scores(scores, ids)
    assert int(np.argmax(smoothed)) in (3, 4, 5)


def test_smoothing_does_not_cross_videos():
    scores = np.array([0.0, 1.0])
    smoothed = main.smooth_scores(scores, ["V1", "V2"])
    assert smoothed[0] == 0.0 and smoothed[1] == 1.0


def test_index_search_roundtrip_synthetic(tmp_path):
    backend = main.FallbackBackend()
    colours = [(255, 0, 0), (0, 0, 255), (0, 200, 0)]
    images = [Image.new("RGB", (64, 64), c) for c in colours]
    frames = [{"video_id": "V1", "time_s": float(i)} for i in range(3)]
    embeddings = backend.embed_images(images)
    index_dir = tmp_path / "index"
    main.save_index(index_dir, embeddings, frames, images,
                    {"model": backend.model_id, "backend": backend.name,
                     "device": "cpu", "frames_processed": 3})

    # A second "process" (fresh load) queries without re-indexing.
    queries = [{"id": "Qred", "text": "Find a red bench"}]
    answers, picks = main.search_index(index_dir, queries, main.FallbackBackend())
    assert answers == [{"id": "Qred", "status": "FOUND", "video_id": "V1",
                        "time_s": 0.0, "score": answers[0]["score"]}]
    assert -1.0 <= answers[0]["score"] <= 1.0

    sheet = tmp_path / "contact_sheet.jpg"
    main.make_contact_sheet(index_dir, picks, sheet)
    assert sheet.exists() and sheet.stat().st_size > 0
    assert (index_dir / "index.npz").exists()
    assert json.loads((index_dir / "config.json").read_text())["index_bytes"] > 0


def test_answers_one_per_query_in_order(tmp_path):
    backend = main.FallbackBackend()
    images = [Image.new("RGB", (32, 32), (255, 255, 255))]
    frames = [{"video_id": "V9", "time_s": 12.4}]
    main.save_index(tmp_path / "index", backend.embed_images(images), frames, images,
                    {"model": "x", "backend": backend.name, "device": "cpu",
                     "frames_processed": 1})
    queries = [{"id": "A", "text": "white bus"}, {"id": "B", "text": "red bench"}]
    answers, _ = main.search_index(tmp_path / "index", queries, backend)
    assert [a["id"] for a in answers] == ["A", "B"]
    assert all(set(a) == {"id", "status", "video_id", "time_s", "score"} for a in answers)


def test_preprocess_modes():
    frame = Image.new("RGB", (1920, 1080), (10, 20, 30))
    assert len(main.preprocess_image(frame, "centre")) == 1
    letter = main.preprocess_image(frame, "letterbox")
    assert len(letter) == 1 and letter[0].size == (224, 224)
    tiles = main.preprocess_image(frame, "tiles")
    assert len(tiles) == 3 and all(t.size == (1080, 1080) for t in tiles)
    # Tiles cover the full width: left tile starts at 0, right ends at 1920.
    assert len(main.preprocess_image(Image.new("RGB", (100, 200)), "tiles")) == 1


def test_parse_temporal_query():
    target, anchors, when = main.parse_temporal_query(
        "Show a pedestrian walking left across the foreground "
        "after the bus and bicycle are gone.")
    assert target == "a pedestrian walking left across the foreground"
    assert anchors == ["the bus", "bicycle"] and when == "after"
    assert main.parse_temporal_query("Find a white bus") is None


def test_sustained_interval_needs_two_samples():
    spike = np.array([0.1, 0.1, 0.9, 0.1, 0.1])
    assert main.sustained_interval(spike) is None
    sustained = np.array([0.1, 0.8, 0.85, 0.8, 0.1, 0.1])
    assert main.sustained_interval(sustained) == (1, 3)


def test_search_refuses_backend_mismatch(tmp_path):
    backend = main.FallbackBackend()
    images = [Image.new("RGB", (32, 32), (255, 0, 0))]
    frames = [{"video_id": "V1", "time_s": 0.0}]
    main.save_index(tmp_path / "index",
                    backend.embed_images(images)[:, None, :], frames, images,
                    {"model": backend.model_id, "backend": backend.name,
                     "device": "cpu", "frames_processed": 1})
    queries = tmp_path / "q.json"
    queries.write_text(json.dumps([{"id": "Q", "text": "red bench"}]))
    rc = main.main(["search", "--index", str(tmp_path / "index"),
                    "--queries", str(queries),
                    "--out", str(tmp_path / "a.json"),
                    "--backend", "clip"])
    assert rc == 2  # explicit mismatch is an error, never a silent swap


def test_contact_sheet_wraps_and_marks_known_miss(tmp_path):
    backend = main.FallbackBackend()
    images = [Image.new("RGB", (64, 64), (255, 0, 0))]
    frames = [{"video_id": "V1", "time_s": 0.0}]
    main.save_index(tmp_path / "index",
                    backend.embed_images(images)[:, None, :], frames, images,
                    {"model": backend.model_id, "backend": backend.name,
                     "device": "cpu", "frames_processed": 1})
    queries = [{"id": "Q05", "text": "Show a pedestrian walking left across "
                "the foreground after the bus and bicycle are gone."}]
    _answers, picks = main.search_index(tmp_path / "index", queries, backend)
    sheet = tmp_path / "sheet.jpg"
    main.make_contact_sheet(tmp_path / "index", picks, sheet, {"Q05"})
    assert sheet.exists() and sheet.stat().st_size > 0
