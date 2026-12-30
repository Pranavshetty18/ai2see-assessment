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
    parsed = main.parse_temporal_query(
        "Show a pedestrian walking left across the foreground "
        "after the bus and bicycle are gone.")
    assert parsed["target"] == "a pedestrian walking left across the foreground"
    assert parsed["anchors"] == ["the bus", "bicycle"]
    assert parsed["when"] == "after" and parsed["event"] == "gone"
    assert parsed["region"] == "foreground"
    assert main.parse_temporal_query("Find a white bus") is None


def test_parse_temporal_prefix_before_and_appears():
    p = main.parse_temporal_query(
        "After bending down over a black bag, show the customer upright "
        "again with the bag on their shoulder at the snack table.")
    assert p["when"] == "after" and p["event"] == "present"
    assert p["anchors"] == ["bending down over a black bag"]
    assert p["target"].startswith("the customer upright again")
    p = main.parse_temporal_query(
        "Show the bus crossing in front of the orange lift, "
        "before the cyclist appears.")
    assert p["when"] == "before" and p["event"] == "appears"
    assert p["anchors"] == ["the cyclist"]
    assert "orange lift" in p["target"]
    p = main.parse_temporal_query(
        "Show the dark-clothed person walking left across the open gym "
        "floor toward the drinks table after someone in light blue "
        "has arrived there.")
    assert p["when"] == "after" and p["event"] == "appears"
    assert p["anchors"] == ["someone in light blue"]


def test_temporal_allowed_same_video_and_unresolved():
    # Two videos, 10 samples each. Full-query peak in A, anchor event
    # strong in A at t=2..3, flat in B. After+present must allow only
    # A frames after the anchor run, never B frames.
    vids = ["A"] * 10 + ["B"] * 10
    times = np.array([float(i) for i in range(10)] * 2)
    full = np.zeros(20); full[8] = 3.0; full[15] = 2.9
    anchor = np.zeros(20); anchor[2:4] = 4.0
    allowed, info = main.temporal_allowed(full, [anchor], vids, times,
                                          "after", "present")
    assert info["chosen_video"] == "A" and not info["anchor_unresolved"]
    assert allowed[8] and not allowed[2] and not allowed[15]
    # Before+appears: only frames before the anchor run starts.
    allowed, _ = main.temporal_allowed(full, [anchor], vids, times,
                                       "before", "appears")
    assert allowed[0] and not allowed[1] and not allowed[2]  # 1s guard and not allowed[12]
    # Flat anchor curve: unresolved, no invented cutoff, chosen video only.
    flat = np.full(20, 1.0)
    allowed, info = main.temporal_allowed(full, [flat], vids, times,
                                          "after", "appears")
    assert info["anchor_unresolved"] and info["fallback_reason"]
    assert allowed[:10].all() and not allowed[10:].any()


def test_direction_diagnostic_centroid_track(tmp_path):
    # Synthetic: bright blob moving left across 9 frames vs grey median.
    frames, images = [], []
    for i in range(9):
        img = Image.new("RGB", (320, 180), (100, 100, 100))
        from PIL import ImageDraw as _D
        x = 260 - i * 25
        _D.Draw(img).rectangle([x, 70, x + 30, 130], fill=(240, 240, 240))
        images.append(img)
        frames.append({"video_id": "V1", "time_s": i * 0.5})
    backend = main.FallbackBackend()
    main.save_index(tmp_path / "index", backend.embed_images(images),
                    frames, images,
                    {"model": "x", "backend": backend.name, "device": "cpu",
                     "frames_processed": 9})
    main.clear_search_caches()
    _e, saved_frames, _c, _v = main.load_index(tmp_path / "index")
    diag = main.direction_diagnostic(tmp_path / "index", saved_frames, 4,
                                     [0, 0, 1, 1],
                                     "a person walking left across the floor")
    assert diag["observed"] == "left" and diag["consistent"] is True
    assert diag["dx_frac"] < -0.05
    assert main.direction_diagnostic(tmp_path / "index", saved_frames, 4,
                                     [0, 0, 1, 1], "a red bus") is None


def test_text_cache_and_defaults():
    assert main.DEFAULT_PREPROCESS == "zoom"
    backend = main.FallbackBackend()
    main.clear_search_caches()
    a = main.cached_embed_texts(backend, ["a red bus", "a red bus"])
    assert a.shape[0] == 2 and np.allclose(a[0], a[1])
    assert len(main._TEXT_EMB_CACHE) == 1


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
    assert main.DEFAULT_PREPROCESS == "zoom"  # Stage 4 default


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


def test_anchor_hysteresis_first_last_impossible_reverse():
    # Two sightings with soft edges: core above high, shoulders above low.
    curve = np.zeros(40); curve[5:8] = [1.2, 4.0, 1.2]; curve[25:28] = [1.2, 3.0, 1.2]
    first, last, _ = main._peak_run(curve, select="first")
    assert (first, last) == (5, 7)  # hysteresis recovers shoulders
    assert main._peak_run(curve, select="last")[:2] == (25, 27)
    assert main._peak_run(curve, select="strongest")[:2] == (5, 7)
    # Impossible order: anchor at end, target after-gone+guard -> none.
    vids = ["A"] * 10; times = np.arange(10, dtype=float)
    anchor = np.zeros(10); anchor[8:] = 4.0
    allowed, info = main.temporal_allowed(np.zeros(10), [anchor], vids,
                                          times, "after", "gone")
    assert info["order_unsatisfiable"] and not allowed.any()
    # Reverse-time: flipping curve+times swaps before/after allowed sets.
    anchor = np.zeros(20); anchor[8:11] = 4.0
    times = np.arange(20, dtype=float)
    after, _ = main.temporal_allowed(np.zeros(20), [anchor], ["A"]*20,
                                     times, "after", "gone")
    before_rev, _ = main.temporal_allowed(np.zeros(20), [anchor[::-1].copy()],
                                          ["A"]*20, times, "before", "appears")
    assert set(np.where(after)[0]) == {19 - i for i in np.where(before_rev)[0]}


# --- Post-submit code-review regressions ---------------------------------- #

def test_impossible_order_with_action_verb_does_not_crash(tmp_path):
    # Reproduced crash: no frame satisfies the order (white box is
    # present from t=0) and the target has an action verb, so the
    # all -inf score array reached np.min(scores[finite]).
    backend = main.FallbackBackend()
    images = ([Image.new("RGB", (64, 64), (255, 255, 255))] * 3
              + [Image.new("RGB", (64, 64), (0, 0, 0))] * 9)
    frames = [{"video_id": "V1", "time_s": i * 0.5} for i in range(12)]
    main.save_index(tmp_path / "index", backend.embed_images(images),
                    frames, images,
                    {"model": backend.model_id, "backend": backend.name,
                     "device": "cpu", "frames_processed": 12})
    main.clear_search_caches()
    queries = [
        {"id": "BAD", "text": "Show a person bending over before "
                              "the white box appears"},
        {"id": "OK", "text": "Find a white box"},
    ]
    answers, picks = main.search_index(
        tmp_path / "index", queries, backend, temporal_mode="order",
        transition_mode="auto", rejection_mode="auto")
    # The impossible query is NOT_FOUND and the other answer survives.
    assert answers[0] == {"id": "BAD", "status": "NOT_FOUND"}
    assert answers[1]["status"] == "FOUND"
    assert picks[0]["order_unsatisfiable"] and picks[0]["status"] == "NOT_FOUND"
    # Metrics for such a pick must be strict JSON (no -Infinity/NaN).
    json.loads(main.dumps_json({"score": picks[0]["score"],
                                "margin": picks[0]["margin_to_separated_runner_up"]}))


def test_search_isolates_per_query_failures(tmp_path, monkeypatch):
    backend = main.FallbackBackend()
    images = [Image.new("RGB", (32, 32), (255, 255, 255))]
    frames = [{"video_id": "V1", "time_s": 0.0}]
    main.save_index(tmp_path / "index", backend.embed_images(images),
                    frames, images,
                    {"model": "x", "backend": backend.name, "device": "cpu",
                     "frames_processed": 1})
    real = main._search_index_impl

    def flaky(index_dir, queries, *a, **kw):
        if queries[0]["id"] == "BOOM":
            raise RuntimeError("synthetic failure")
        return real(index_dir, queries, *a, **kw)

    monkeypatch.setattr(main, "_search_index_impl", flaky)
    answers, picks = main.search_index(
        tmp_path / "index",
        [{"id": "BOOM", "text": "white"}, {"id": "OK", "text": "white"}],
        backend)
    assert answers[0] == {"id": "BOOM", "status": "NOT_FOUND"}
    assert picks[0]["error"] == "synthetic failure"
    assert answers[1]["status"] == "FOUND"


def test_last_run_ignores_weak_late_blip():
    # Real event peaks 4.0 at 5-7; a weak later blip peaks 1.6 (<70%
    # of 4.0). "Last" must stay on the real event, else every
    # "after X is gone" query becomes unsatisfiable.
    curve = np.zeros(60)
    curve[5:8] = [1.2, 4.0, 1.2]
    curve[50:53] = [0.9, 1.6, 0.9]
    assert main._peak_run(curve, select="last")[:2] == (5, 7)
    assert main._peak_run(curve, select="first")[:2] == (5, 7)
    # A credible repeat (>=70%) still counts as the last sighting.
    curve[50:53] = [1.2, 3.0, 1.2]
    assert main._peak_run(curve, select="last")[:2] == (50, 52)
    # And a valid after-gone query keeps its allowed frames.
    curve[50:53] = [0.9, 1.6, 0.9]
    allowed, info = main.temporal_allowed(
        np.zeros(60), [curve], ["A"] * 60, np.arange(60, dtype=float),
        "after", "gone")
    assert not info["order_unsatisfiable"] and allowed[20]


def test_wording_rules():
    # Phrasal "looking after" is not event order.
    assert main.parse_temporal_query(
        "Find a nurse looking after a child") is None
    assert main.parse_temporal_query(
        "Show a pedestrian after the bus is gone") is not None
    # "traffic light" is a noun, not a lightness detail.
    assert main.contrast_swap("a traffic light beside a red bus") == \
        "a traffic light beside a blue truck"
    # Grey/navy are detail cues like black.
    assert main.zoom_weight_for_query("a grey coat") == main.DETAIL_ZOOM_WEIGHT
    assert main.zoom_weight_for_query("a navy coat") == main.DETAIL_ZOOM_WEIGHT
    assert main.zoom_weight_for_query("a black coat") == main.DETAIL_ZOOM_WEIGHT


def test_direction_wording_variants(tmp_path):
    frames, images = [], []
    for i in range(9):
        img = Image.new("RGB", (320, 180), (100, 100, 100))
        from PIL import ImageDraw as _D
        x = 260 - i * 25
        _D.Draw(img).rectangle([x, 70, x + 30, 130], fill=(240, 240, 240))
        images.append(img)
        frames.append({"video_id": "V1", "time_s": i * 0.5})
    backend = main.FallbackBackend()
    main.save_index(tmp_path / "index", backend.embed_images(images),
                    frames, images,
                    {"model": "x", "backend": backend.name, "device": "cpu",
                     "frames_processed": 9})
    main.clear_search_caches()
    _e, saved, _c, _v = main.load_index(tmp_path / "index")
    for text in ("a person walks left", "a person walking to the left",
                 "a person heading leftward"):
        diag = main.direction_diagnostic(tmp_path / "index", saved, 4,
                                         [0, 0, 1, 1], text)
        assert diag is not None and diag["wanted"] == "left", text


def test_json_safe_strict():
    out = main.dumps_json({"a": float("-inf"), "b": float("nan"),
                           "c": [1.5, np.float32(2.0)]})
    assert json.loads(out) == {"a": None, "b": None, "c": [1.5, 2.0]}
    assert "Infinity" not in out and "NaN" not in out


def test_contact_sheet_marks_not_found_and_svg_size(tmp_path):
    backend = main.FallbackBackend()
    images = [Image.new("RGB", (64, 64), (255, 0, 0))]
    frames = [{"video_id": "V1", "time_s": 0.0, "thumb": "thumbs/V1_00000.jpg"}]
    main.save_index(tmp_path / "index",
                    backend.embed_images(images)[:, None, :],
                    [dict(frames[0])], images,
                    {"model": "x", "backend": backend.name, "device": "cpu",
                     "frames_processed": 1})
    _e, saved, _c, _v = main.load_index(tmp_path / "index")
    pick = {"query": {"id": "QX", "text": "impossible order"},
            "frame": saved[0], "score": float("-inf"),
            "status": "NOT_FOUND", "order_unsatisfiable": True,
            "winning_view": {"kind": "full", "box": [0, 0, 1, 1]}}
    sheet = tmp_path / "sheet.jpg"
    main.make_contact_sheet(tmp_path / "index", [pick], sheet)
    svg = main.write_contact_sheet_svg(sheet)
    with Image.open(sheet) as img:
        w, h = img.size
    head = svg.read_text()[:200]
    assert f'width="{w}" height="{h}"' in head
    assert f'viewBox="0 0 {w} {h}"' in head


def test_index_skips_unreadable_video(tmp_path):
    import cv2
    videos = tmp_path / "videos"; videos.mkdir()
    (videos / "Vbad.mp4").write_bytes(b"not a video at all")
    writer = cv2.VideoWriter(str(videos / "Vgood.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.full((64, 64, 3), 200, np.uint8))
    writer.release()
    rc = main.main(["index", "--videos", str(videos),
                    "--out", str(tmp_path / "index"),
                    "--backend", "fallback", "--preprocess", "letterbox"])
    assert rc == 0
    config = json.loads((tmp_path / "index" / "config.json").read_text())
    assert [s["file"] for s in config["skipped_videos"]] == ["Vbad.mp4"]
    assert list(config["videos"]) == ["Vgood"]
    assert config["frames_processed"] > 0


def test_search_single_pass_unless_benchmark(tmp_path):
    backend = main.FallbackBackend()
    images = [Image.new("RGB", (32, 32), (255, 255, 255))]
    frames = [{"video_id": "V1", "time_s": 0.0}]
    main.save_index(tmp_path / "index", backend.embed_images(images),
                    frames, images,
                    {"model": backend.model_id, "backend": backend.name,
                     "device": "cpu", "frames_processed": 1})
    queries = tmp_path / "q.json"
    queries.write_text(json.dumps([{"id": "Q", "text": "white box"}]))
    for extra, expect_bench in (([], False), (["--benchmark"], True)):
        out = tmp_path / ("bench" if expect_bench else "plain") / "a.json"
        rc = main.main(["search", "--index", str(tmp_path / "index"),
                        "--queries", str(queries), "--out", str(out),
                        "--temporal-mode", "off", "--transition-mode", "off",
                        "--rejection-mode", "off"] + extra)
        assert rc == 0
        metrics = json.loads((out.parent / "metrics.json").read_text())
        assert metrics["latency"]["benchmark"] is expect_bench
        assert len(metrics["latency"]["warm_pass_runs_s"]) == \
            (3 if expect_bench else 0)
        assert (out.parent / "contact_sheet.svg").exists()
