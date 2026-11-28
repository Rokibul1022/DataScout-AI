"""The folder of usable frames with predicted boxes beside them."""

from __future__ import annotations

import csv

from video_agent import models as m
from video_agent import pipeline
from video_agent.dataset import exporter
from video_agent.dedup.engine import run_dedup

from conftest import textured
from test_dedup import build_dataset


def test_final_folder_has_images_predictions_manifest_and_evaluation(repo, layout):
    ids = build_dataset(repo, layout, {i * 10_000: textured(1900 + i) for i in range(3)},
                        category="cctv_weapon_positive")
    repo.conn.execute("UPDATE frames SET width = 640, height = 360")
    repo.add_screening(ids[0], "gdd", "v", [{"class": "gun", "confidence": 0.88, "box": [64, 36, 192, 108]},
                                            {"class": "person", "confidence": 0.7, "box": [0, 0, 320, 360]}])
    repo.add_screening(ids[1], "gdd", "v", [])
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    summary = exporter.export_all(repo, layout)
    final = layout.root / "final_dataset"
    assert summary["final_dataset"]["frames_by_category"] == {"cctv_weapon_positive": 3}
    images = sorted(p.name for p in (final / "cctv_weapon_positive" / "images").iterdir())
    preds = sorted(p.stem for p in (final / "cctv_weapon_positive" / "predictions").iterdir())
    assert len(images) == 3 and preds == sorted(x.rsplit(".", 1)[0] for x in images)
    assert (final / "classes.txt").read_text().split() == ["person", "gun"]
    first = (final / "cctv_weapon_positive" / "predictions" / f"{ids[0]}.txt").read_text().splitlines()
    assert any(line.startswith("1 0.200000 0.200000 0.200000 0.200000 0.8800") for line in first)
    assert (final / "cctv_weapon_positive" / "predictions" / f"{ids[2]}.txt").read_text() == ""
    rows = list(csv.DictReader(open(final / "manifest.csv", encoding="utf-8")))
    top = next(r for r in rows if r["frame_id"] == ids[0])
    assert top["gun_boxes"] == "1" and top["person_boxes"] == "1" and top["verification_status"] == m.UNREVIEWED
    assert "not annotations" in (final / "README.txt").read_text()
    # The original frames are untouched, and the folder is a rebuilt copy.
    assert all(layout.abs(r["image_path"]).is_file() for r in repo.fetchall("SELECT image_path FROM frames"))


def test_evaluation_is_copied_into_the_final_folder_and_survives_a_rebuild(ctx_factory, tmp_path):
    ctx = ctx_factory()
    ids = build_dataset(ctx.repo, ctx.layout, {i * 10_000: textured(1950 + i) for i in range(2)})
    run_dedup(ctx.repo, ctx.layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    pipeline.organize(ctx)
    pipeline.evaluate(ctx)
    ev = ctx.layout.root / "final_dataset" / "evaluation"
    assert (ev / "summary.md").is_file() and (ev / "dataset_evaluation.json").is_file() and len(ids) == 2
    pipeline.organize(ctx)                       # rebuilt: the evaluation is not lost
    assert (ev / "summary.md").is_file()
