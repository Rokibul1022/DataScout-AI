"""The YouTube-GDD evaluator, checked on boxes whose correct scores can be worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from video_agent import gdd
from video_agent.gdd import (
    Item, average_precision, benchmark, evaluate_detections, iou_one_to_many, leaked_stems, load_split,
    map_detections, nms, video_of,
)


def item(gt, stem="vid_30_60_000001"):
    return Item(stem, __import__("pathlib").Path(stem + ".jpg"), 640, 480, gt)


def test_iou():
    box = (0, 0, 10, 10)
    got = iou_one_to_many(box, np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float))
    assert got.tolist() == pytest.approx([1.0, 5 * 10 / (200 - 50), 0.0])
    assert iou_one_to_many(box, np.zeros((0, 4))).size == 0


def test_average_precision_known_curves():
    assert average_precision(np.array([1.0]), np.array([1.0])) == pytest.approx(1.0)
    assert average_precision(np.array([]), np.array([])) == 0.0
    # Half of the ground truth found at precision 1, the rest never found: AP is about 0.5.
    assert average_precision(np.array([0.5]), np.array([1.0])) == pytest.approx(0.5, abs=0.02)


def test_perfect_detections_score_one():
    items = [item([(1, (10, 10, 60, 60))]), item([(0, (100, 100, 200, 300)), (1, (300, 300, 340, 340))], "b_30_60_2")]
    preds = [[(1, 0.9, (10, 10, 60, 60))], [(0, 0.8, (100, 100, 200, 300)), (1, 0.7, (300, 300, 340, 340))]]
    r = evaluate_detections(items, preds)
    assert r["classes"]["gun"]["ap50"] == pytest.approx(1.0) and r["classes"]["person"]["ap50"] == pytest.approx(1.0)
    assert r["classes"]["gun"]["at_operating_confidence"]["precision"] == 1.0
    assert r["classes"]["gun"]["at_operating_confidence"]["recall"] == 1.0
    assert r["gun_image_level"]["recall"] == 1.0 and r["gun_image_level"]["false_alarm_images"] == 0


def test_misses_false_alarms_and_duplicates_are_counted():
    items = [item([(1, (10, 10, 60, 60)), (1, (200, 200, 260, 260))]),
             item([], "empty_30_60_2")]
    preds = [
        [(1, 0.9, (10, 10, 60, 60)),            # hit
         (1, 0.8, (12, 12, 62, 62)),            # duplicate of the same box: a false positive, not a second hit
         (1, 0.3, (400, 50, 440, 90))],         # wrong place
        [(1, 0.6, (50, 50, 90, 90))],           # false alarm on an image with no gun
    ]
    g = evaluate_detections(items, preds, operating_conf=0.25)["classes"]["gun"]
    op = g["at_operating_confidence"]
    assert (op["true_positive"], op["false_positive"], op["false_negative"]) == (1, 3, 1)
    assert op["precision"] == pytest.approx(0.25) and op["recall"] == pytest.approx(0.5)
    assert g["ap50"] == pytest.approx(51 / 101)           # half the guns found at precision 1: 51 of 101 recall points
    # Raising the threshold above the weak boxes leaves one correct box and one duplicate.
    hi = evaluate_detections(items, preds, operating_conf=0.7)["classes"]["gun"]["at_operating_confidence"]
    assert (hi["true_positive"], hi["false_positive"]) == (1, 1)
    il = evaluate_detections(items, preds)["gun_image_level"]
    assert il["false_alarm_images"] == 1 and il["false_alarm_rate"] == 1.0 and il["recall"] == 1.0


def test_iou_threshold_matters():
    items = [item([(1, (0, 0, 100, 100))])]
    preds = [[(1, 0.9, (0, 0, 100, 60))]]                 # IoU 0.6
    r = evaluate_detections(items, preds)["classes"]["gun"]
    assert r["ap50"] == pytest.approx(1.0) and r["ap50_95"] < 0.5


def test_recall_by_size():
    small, large = (0, 0, 20, 20), (100, 100, 300, 300)
    items = [item([(1, small), (1, large)])]
    preds = [[(1, 0.9, large)]]
    by = evaluate_detections(items, preds)["classes"]["gun"]["recall_by_size"]
    assert by["small"] == {"ground_truth": 1, "recall": 0.0}
    assert by["large"] == {"ground_truth": 1, "recall": 1.0} and by["medium"]["recall"] is None


def test_class_mapping_merges_the_same_figure_boxed_twice():
    raw = [("Person", 0.9, (0, 0, 50, 100)), ("Man", 0.7, (1, 1, 51, 101)),       # one figure, two names
           ("Handgun", 0.6, (60, 60, 80, 70)), ("Rifle", 0.4, (62, 61, 82, 71)),  # one gun, two names
           ("Umbrella", 0.9, (0, 0, 5, 5)), ("Car", 0.9, (0, 0, 5, 5))]            # not in the benchmark
    got = map_detections(raw)
    assert sorted(c for c, _, _ in got) == [0, 1]
    assert [s for c, s, _ in got if c == 0] == [0.9] and [s for c, s, _ in got if c == 1] == [0.6]
    assert map_detections([("gun", 0.5, (0, 0, 1, 1))], {"gun": 1}) == [(1, 0.5, (0.0, 0.0, 1.0, 1.0))]
    assert nms([(0.9, (0, 0, 10, 10)), (0.8, (0, 0, 10, 10)), (0.7, (50, 50, 60, 60))]) == [
        (0.9, (0, 0, 10, 10)), (0.7, (50, 50, 60, 60))]


def test_video_id_parsing_and_leakage(tmp_path):
    assert video_of("-CoIhl3puuI_30_60_000115") == "-CoIhl3puuI"
    assert video_of("ab_cd_30_60_000115") == "ab_cd"                 # an id containing an underscore
    for split, stems in {"train": ["v1_30_60_000001", "v2_30_60_000001"], "test": ["v2_30_60_000009", "v3_30_60_000001"]}.items():
        d = tmp_path / "images" / split
        d.mkdir(parents=True)
        for s in stems:
            Image.new("RGB", (64, 48)).save(d / f"{s}.jpg")
    assert leaked_stems(tmp_path, "test", ["train"]) == {"v2_30_60_000009"}


def test_load_split_converts_yolo_boxes_to_pixels(tmp_path):
    (tmp_path / "images" / "test").mkdir(parents=True)
    (tmp_path / "labels" / "test").mkdir(parents=True)
    Image.new("RGB", (200, 100)).save(tmp_path / "images" / "test" / "a_30_60_000001.jpg")
    (tmp_path / "labels" / "test" / "a_30_60_000001.txt").write_text("1 0.5 0.5 0.2 0.4\n0 0.25 0.5 0.1 0.2\n")
    (it,) = load_split(tmp_path, "test")
    assert it.width == 200 and it.height == 100
    assert it.gt[0] == (1, pytest.approx((80, 30, 120, 70)))
    assert it.gt[1][0] == 0


def test_training_stops_when_the_score_stops_improving(tmp_path):
    from video_agent.gdd import fitness_history, should_stop

    csv_path = tmp_path / "results.csv"
    header = "   epoch,                  time,  metrics/mAP50(B),  metrics/mAP50-95(B)\n"
    rows = [(0.60, 0.40), (0.70, 0.50), (0.75, 0.55), (0.74, 0.54), (0.74, 0.55), (0.73, 0.54)]
    csv_path.write_text(header + "".join(f"{i + 1}, {i * 100}, {a}, {b}\n" for i, (a, b) in enumerate(rows)))
    hist = fitness_history(csv_path)
    assert hist == pytest.approx([0.1 * a + 0.9 * b for a, b in rows])
    assert should_stop(hist, patience=6, max_epochs=40) == (False, "")           # best was epoch 3, only 3 since
    stop, why = should_stop(hist, patience=3, max_epochs=40)
    assert stop and "epoch 3 of 6" in why
    stop, why = should_stop(hist[:4], patience=6, max_epochs=4)
    assert stop and "4-epoch cap" in why
    assert should_stop([], patience=3, max_epochs=10) == (False, "")
    assert should_stop([0.5, 0.6, 0.7], patience=2, max_epochs=40) == (False, "")   # still improving


def test_benchmark_runs_end_to_end_with_a_stub_detector(tmp_path):
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            (tmp_path / sub / split).mkdir(parents=True)
    for split, stem in (("train", "t_30_60_000001"), ("val", "v_30_60_000001"),
                        ("test", "x_30_60_000001"), ("test", "t_30_60_000009")):    # the last shares a video
        Image.new("RGB", (100, 100)).save(tmp_path / "images" / split / f"{stem}.jpg")
        (tmp_path / "labels" / split / f"{stem}.txt").write_text("1 0.5 0.5 0.4 0.4\n")

    def stub(model_path, paths, **kw):
        return [[("Handgun", 0.9, (30.0, 30.0, 70.0, 70.0))] for _ in paths], {"file": "stub.pt", "sha256_12": "0", "classes": 1}

    rep = benchmark(tmp_path / "stub.pt", tmp_path, split="test", predictor=stub)
    assert rep["images"] == 1 and rep["excluded_for_shared_video"] == 1
    assert rep["classes"]["gun"]["ap50"] == pytest.approx(1.0) and rep["model"]["file"] == "stub.pt"
    assert "CCTV" in rep["note"] and rep["benchmark"] == "YouTube-GDD"
    assert gdd.CLASS_NAMES == {0: "person", 1: "gun"}
