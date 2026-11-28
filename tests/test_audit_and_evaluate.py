"""The final-version audit and the web Evaluate action."""

import json

import pytest

from video_agent import pipeline
from video_agent.dedup.engine import run_dedup

from conftest import textured
from test_dedup import build_dataset

PERSON_AND_GUN = [
    {"class": "person", "confidence": 0.9, "box": [10, 10, 200, 300]},
    {"class": "gun", "confidence": 0.8, "box": [50, 50, 90, 80]},
]


def selected_dataset(ctx, n=3):
    ids = build_dataset(ctx.repo, ctx.layout, {i * 10_000: textured(900 + i) for i in range(n)})
    for fid in ids:
        ctx.repo.add_screening(fid, "yolo", "v1", PERSON_AND_GUN)
    run_dedup(ctx.repo, ctx.layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    return ids


def test_audit_passes_good_frames_and_writes_a_report(ctx_factory):
    ctx = ctx_factory()
    ids = selected_dataset(ctx)
    result = pipeline.audit_frames(ctx)
    assert result["kept"] == len(ids) and result["failed"] == 0 and result["box_issues"] == 0
    report = json.loads((ctx.layout.reports / "frame_audit.json").read_text(encoding="utf-8"))
    cat = report["categories"]["cctv_weapon_positive"]
    assert cat["frames"] == len(ids) and cat["frames_with_gun_box"] == len(ids)
    assert "not an accuracy figure" in report["basis"]


def test_audit_sets_aside_a_changed_or_missing_frame_but_keeps_the_file(ctx_factory):
    ctx = ctx_factory()
    ids = selected_dataset(ctx)
    row = ctx.repo.fetchall("SELECT image_path FROM frames WHERE frame_id = ?", (ids[0],))[0]
    ctx.layout.abs(row["image_path"]).write_bytes(b"not an image")        # the file changed on disk
    row = ctx.repo.fetchall("SELECT image_path FROM frames WHERE frame_id = ?", (ids[1],))[0]
    ctx.layout.abs(row["image_path"]).unlink()                              # and one went missing
    result = pipeline.audit_frames(ctx)
    assert result["failed"] == 2 and result["passed"] == 1
    states = {r["frame_id"]: (r["in_primary_selection"], r["relevance_status"])
              for r in ctx.repo.fetchall("SELECT frame_id, in_primary_selection, relevance_status FROM frames")}
    assert states[ids[0]] == (0, "not_relevant") and states[ids[1]] == (0, "not_relevant")
    assert states[ids[2]][0] == 1
    assert ctx.layout.abs(ctx.repo.fetchall("SELECT image_path FROM frames WHERE frame_id = ?",
                                            (ids[0],))[0]["image_path"]).exists()   # never deleted


def test_box_outside_the_image_is_counted(ctx_factory):
    ctx = ctx_factory()
    ids = build_dataset(ctx.repo, ctx.layout, {0: textured(950)})
    ctx.repo.add_screening(ids[0], "yolo", "v1", [{"class": "gun", "confidence": 0.9, "box": [600, 300, 9000, 9000]}])
    run_dedup(ctx.repo, ctx.layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    assert pipeline.audit_frames(ctx)["box_issues"] == 1


def test_benchmark_is_not_evaluated_without_a_model_or_the_data(ctx_factory):
    ctx = ctx_factory()
    assert pipeline.benchmark_detector(ctx)["status"] == "not_evaluated"


def test_web_evaluate_refuses_a_dataset_without_a_saved_config(tmp_path):
    from video_agent.webapp import App

    app = App(tmp_path, tmp_path / "default.yaml", None)
    with pytest.raises(ValueError, match="no saved configuration"):
        app.start_evaluate("nothing_here")


def test_zip_has_an_eval_folder_with_everything_about_quality(ctx_factory, tmp_path):
    import csv
    import io
    import zipfile

    from video_agent.dataset.package import build_zip

    ctx = ctx_factory()
    ids = selected_dataset(ctx)
    pipeline.audit_frames(ctx)
    pipeline.evaluate(ctx)
    out = tmp_path / "x.zip"
    build_zip(ctx.repo, ctx.layout, out, "demo")
    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
        assert {"eval/README_EVAL.txt", "eval/frame_audit.json", "eval/frames_eval.csv"} <= names
        assert "eval/dataset_evaluation.json" in names and "eval/summary.md" in names
        rows = list(csv.DictReader(io.StringIO(zf.read("eval/frames_eval.csv").decode("utf-8"))))
        assert len(rows) == len(ids) and rows[0]["gun_boxes"] == "1" and rows[0]["person_boxes"] == "1"
        assert "not accuracy" in zf.read("eval/README_EVAL.txt").decode("utf-8").lower() \
            or "no ground-truth" in zf.read("eval/README_EVAL.txt").decode("utf-8").lower()
        assert "eval/" in zf.read("DATASET_README.txt").decode("utf-8")
