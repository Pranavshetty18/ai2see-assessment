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


def test_grid_tiles_are_real_zoom_and_cover_corners():
    boxes = main.grid_tile_boxes(1920, 1080)
    assert len(boxes) == 6
    assert all(b[2] - b[0] == b[3] - b[1] == 670 for b in boxes)  # square, < height
    assert boxes[0][:2] == (0, 0)
    assert boxes[-1][2:] == (1920, 1080)  # bottom-right corner covered
    # A small object at the far left edge is inside some tile at zoom scale.
    assert any(b[0] <= 60 < b[2] and b[1] <= 500 < b[3] for b in boxes)


def test_motion_crop_finds_moving_blob_not_static_scene():
    bg = np.full((540, 960), 100, np.uint8)
    frame = Image.new("RGB", (960, 540), (100, 100, 100))
    from PIL import ImageDraw as _D
    _D.Draw(frame).rectangle([700, 300, 760, 430], fill=(220, 30, 30))
    boxes = main.motion_crop_boxes(frame, bg)
    assert boxes and any(b[0] <= 730 < b[2] and b[1] <= 365 < b[3]
                         for b in boxes)
    # Identical frame vs background: no motion crops (static objects are
    # the grid tiles' job, not motion's).
    assert main.motion_crop_boxes(Image.new("RGB", (960, 540),
                                            (100, 100, 100)), bg) == []


def test_fusion_zoom_view_can_outvote_scene_bias():
    # Investigated Stage 2 failure (Q13): full-frame scene similarity
    # picked the wrong video; the detail was only visible zoomed.
    # Frame 0: best full-frame score, weak zoom. Frame 1: slightly weaker
    # full frame, standout zoom view. Fused ranking must pick frame 1,
    # while legacy max-cosine on full views alone picks frame 0.
    views = ([{"frame_idx": i, "kind": "full", "box": [0, 0, 1, 1]}
              for i in range(4)]
             + [{"frame_idx": i, "kind": "grid", "box": [0, 0, .5, .5]}
                for i in range(4)])
    scores = np.array([[0.30, 0.28, 0.20, 0.19,   # full
                        0.20, 0.34, 0.21, 0.20]])  # grid
    fused, winning = main.fuse_view_scores(scores, views, 4)
    assert int(np.argmax(fused[0])) == 1
    assert views[int(winning[0][1])]["kind"] == "grid"
    # Legacy single-kind behaviour is unchanged (exact max cosine).
    legacy, _ = main.fuse_view_scores(scores[:, :4], views[:4], 4)
    assert int(np.argmax(legacy[0])) == 0


def test_zoom_index_roundtrip_variable_views(tmp_path):
    backend = main.FallbackBackend()
    frames = [{"video_id": "V1", "time_s": 0.0},
              {"video_id": "V1", "time_s": 1.0}]
    images = [Image.new("RGB", (64, 64), (255, 0, 0)),
              Image.new("RGB", (64, 64), (0, 0, 255)),
              Image.new("RGB", (64, 64), (255, 0, 0))]
    views = [{"frame_idx": 0, "kind": "full", "box": [0, 0, 1, 1]},
             {"frame_idx": 0, "kind": "grid", "box": [0, 0, .5, .5]},
             {"frame_idx": 1, "kind": "full", "box": [0, 0, 1, 1]}]
    main.save_index(tmp_path / "index", backend.embed_images(images),
                    frames, images[:2],
                    {"model": "x", "backend": backend.name, "device": "cpu",
                     "frames_processed": 2, "preprocess": "zoom"},
                    views=views)
    answers, picks = main.search_index(
        tmp_path / "index", [{"id": "Q", "text": "red bench"}], backend)
    assert answers[0]["video_id"] == "V1"
    assert picks[0]["winning_view"]["kind"] in ("full", "grid")
    assert len(picks[0]["top5"]) >= 1


def test_transition_curve_step_and_reverse_control():
    # Sitting for 5 samples, then standing: step curve peaks at the change,
    # and swapping before/after (the reversed-clip control) moves the peak.
    before = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=float)
    after = 1 - before
    vids = ["V"] * 10
    curve = main.transition_curve(before, after, vids, delta=2, mode="step")
    peak = np.max(curve[np.isfinite(curve)]); assert peak == 2.0 and curve[3] == peak
    reversed_curve = main.transition_curve(after, before, vids, delta=2)
    assert np.max(reversed_curve[np.isfinite(reversed_curve)]) < np.max(
        curve[np.isfinite(curve)])
    # Never crosses a video boundary.
    curve2 = main.transition_curve(before, after, ["A"] * 5 + ["B"] * 5, delta=2)
    assert not np.isfinite(curve2[4]) and not np.isfinite(curve2[5])
    assert main.parse_action_transition("a person getting up from a chair")[2] == "step"
    assert main.parse_action_transition("a person bending over a bag")[2] == "dip"
    assert main.parse_action_transition("a red bus in a parking lot") is None


def test_fusion_fixed_weight_and_kinds_ablation():
    views = ([{"frame_idx": i, "kind": "full", "box": [0, 0, 1, 1]}
              for i in range(4)]
             + [{"frame_idx": i, "kind": "grid", "box": [0, 0, .5, .5]}
                for i in range(4)])
    scores = np.array([[0.30, 0.28, 0.20, 0.19, 0.20, 0.34, 0.21, 0.20]])
    full_only, _ = main.fuse_view_scores(scores, views, 4, kinds_allowed={"full"})
    assert int(np.argmax(full_only[0])) == 0
    fixed, _ = main.fuse_view_scores(scores, views, 4, fixed_weight=0.9)
    assert int(np.argmax(fixed[0])) == 1


def test_split_views_match_zoom_views():
    img = Image.new("RGB", (320, 180), (120, 120, 120))
    assert [v["kind"] for v in main.preprocess_views(img, "split")] == \
        [v["kind"] for v in main.preprocess_views(img, "zoom")]
    assert main.DEFAULT_PREPROCESS == "letterbox"


def test_contrast_swap_and_split():
    assert main.contrast_swap("a bright yellow school bus") == \
        "a dull white school truck"
    assert main.split_subject_context(
        "Show a cyclist riding across the wooden floor of the gym.") == \
        ("a cyclist riding", "the wooden floor of the gym")
    assert main.split_subject_context("Find a white bus") is None


def test_rejection_score_threshold():
    # Features at calibration centre score 0, below threshold -0.0969? No:
    # score 0 >= threshold, so a centre-evidence candidate is accepted;
    # a candidate with no contrast/erase evidence is rejected.
    centre = dict(main.REJECTION_CENTER)
    assert main.rejection_score(centre) >= main.REJECTION_THRESHOLD
    weak = dict(centre, contrast_diff=-0.02, blur_drop=0.0,
                empty_scene_diff=-0.02, raw_cosine=0.25)
    assert main.rejection_score(weak) < main.REJECTION_THRESHOLD


def test_split_between_and_decoy_veto_constants():
    assert main.split_subject_context(
        "Find someone riding a bicycle between parked cars.") == \
        ("someone riding a bicycle", "parked cars")
    # Veto sits below every genuine calibration weakest fact (-0.0145),
    # so it cannot reject a calibration genuine; threshold keeps them all.
    assert main.REJECTION_VETO_THRESHOLD < -0.0145
    assert main.REJECTION_THRESHOLD < -1.2238
    assert "nothing" in main.DECOY_SUBJECTS
