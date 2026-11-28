"""Quarantine and review states, verified/unverified separation, exports, splits, manifest consistency."""

from __future__ import annotations

import csv
import json
import sqlite3

import pytest

from video_agent import models as m
from video_agent.dataset import exporter
from video_agent.dataset.splits import assign_split, recommend_splits
from video_agent.dedup.engine import run_dedup
from video_agent.review.queue import QUEUE_COLUMNS, export_queue, import_reviews
from video_agent.screening.base import automated_hint, review_priority, summarize

from conftest import textured
from test_dedup import build_dataset


@pytest.fixture
def dataset(repo, layout):
    ids = build_dataset(repo, layout, {i * 10_000: textured(100 + i) for i in range(6)})
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    return ids


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --- review states --------------------------------------------------------


def test_new_frames_are_unreviewed(repo, dataset):
    assert {r[0] for r in repo.fetchall("SELECT verification_status FROM frames")} == {m.UNREVIEWED}


@pytest.mark.parametrize("status", sorted(m.REVIEW_ONLY_STATES))
def test_review_only_states_need_a_review_row(repo, dataset, status):
    with pytest.raises(sqlite3.DatabaseError):
        repo.conn.execute("UPDATE frames SET verification_status = ? WHERE frame_id = ?", (status, dataset[0]))
    assert repo.fetchone("SELECT verification_status FROM frames WHERE frame_id = ?", (dataset[0],))[0] == m.UNREVIEWED


def test_automated_stages_can_only_write_candidate_states(repo, dataset):
    assert repo.set_automated_verification(dataset[0], m.CANDIDATE_POSITIVE)
    for status in m.REVIEW_ONLY_STATES | {m.UNREVIEWED}:
        with pytest.raises(ValueError):
            repo.set_automated_verification(dataset[0], status)


def test_review_sets_verified_state_and_automation_cannot_overwrite_it(repo, dataset):
    repo.add_review(dataset[0], reviewer="alice", decision=m.VERIFIED_POSITIVE, person_holding_weapon=True)
    assert repo.fetchone("SELECT verification_status FROM frames WHERE frame_id = ?", (dataset[0],))[0] == m.VERIFIED_POSITIVE
    assert repo.set_automated_verification(dataset[0], m.CANDIDATE_NEGATIVE) is False
    assert repo.fetchone("SELECT verification_status FROM frames WHERE frame_id = ?", (dataset[0],))[0] == m.VERIFIED_POSITIVE


def test_verified_negative_requires_attestation(repo, dataset):
    with pytest.raises(sqlite3.DatabaseError):
        repo.add_review(dataset[1], reviewer="alice", decision=m.VERIFIED_NEGATIVE)
    assert repo.scalar("SELECT COUNT(*) FROM reviews") == 0
    assert repo.fetchone("SELECT verification_status FROM frames WHERE frame_id = ?", (dataset[1],))[0] == m.UNREVIEWED
    repo.add_review(dataset[1], reviewer="alice", decision=m.VERIFIED_NEGATIVE, target_absent_attested=True)
    assert repo.fetchone("SELECT verification_status FROM frames WHERE frame_id = ?", (dataset[1],))[0] == m.VERIFIED_NEGATIVE


def test_reviews_are_append_only_and_a_second_review_supersedes(repo, dataset):
    first = repo.add_review(dataset[0], reviewer="alice", decision=m.VERIFIED_POSITIVE)
    repo.add_review(dataset[0], reviewer="bob", decision=m.AMBIGUOUS, notes="object unclear")
    assert repo.fetchone("SELECT verification_status FROM frames WHERE frame_id = ?", (dataset[0],))[0] == m.AMBIGUOUS
    assert repo.scalar("SELECT COUNT(*) FROM reviews") == 2
    for sql in ("UPDATE reviews SET decision = 'rejected' WHERE review_id = ?", "DELETE FROM reviews WHERE review_id = ?"):
        with pytest.raises(sqlite3.DatabaseError):
            repo.conn.execute(sql, (first,))


def test_review_validation(repo, dataset):
    with pytest.raises(ValueError):
        repo.add_review(dataset[0], reviewer="  ", decision=m.VERIFIED_POSITIVE)
    with pytest.raises(ValueError):
        repo.add_review(dataset[0], reviewer="alice", decision=m.CANDIDATE_POSITIVE)
    with pytest.raises(KeyError):
        repo.add_review("no_such_frame", reviewer="alice", decision=m.VERIFIED_POSITIVE)


# --- screening is evidence only -------------------------------------------


def test_screening_never_produces_negative_or_verified_or_holding():
    none: list = []
    person_only = [{"class": "person", "confidence": 0.9, "box": [0, 0, 1, 1]}]
    person_knife = person_only + [{"class": "knife", "confidence": 0.5, "box": [0, 0, 1, 1]}]
    person_umbrella = person_only + [{"class": "umbrella", "confidence": 0.5, "box": [0, 0, 1, 1]}]
    assert automated_hint(none) is None             # a missed detection is not a negative
    assert automated_hint(person_only) is None
    assert automated_hint(person_umbrella) is None
    assert automated_hint(person_knife) == m.CANDIDATE_POSITIVE
    for dets in (none, person_only, person_knife, person_umbrella):
        assert automated_hint(dets) not in m.REVIEW_ONLY_STATES | {m.CANDIDATE_NEGATIVE}
        assert "holding" not in json.dumps(summarize(dets))
    assert review_priority(person_knife) > review_priority(person_umbrella) > review_priority(person_only) \
        > review_priority(none) == review_priority(None)


def test_missed_detection_in_weapon_positive_category_stays_unreviewed(repo, layout, dataset):
    class Blind:
        name, version = "blind", "1"

        def screen(self, paths):
            return [[] for _ in paths]

    from video_agent.pipeline import Context, screen
    from video_agent.config import Config

    ctx = Context(Config.model_validate({"storage": {"root": str(layout.root)}}), layout, repo, {})
    stats = screen(ctx, screener=Blind())
    assert stats["screened"] == 6 and stats["candidate_positive"] == 0
    assert {r[0] for r in repo.fetchall("SELECT verification_status FROM frames")} == {m.UNREVIEWED}
    assert repo.scalar("SELECT COUNT(*) FROM screening_results") == 6
    assert repo.scalar("SELECT COUNT(*) FROM reviews") == 0


# --- review queue ---------------------------------------------------------


def test_queue_export_and_import_round_trip(repo, layout, dataset, tmp_path):
    repo.add_screening(dataset[3], "yolo", "v", [{"class": "person", "confidence": 0.9, "box": [0, 0, 1, 1]},
                                                {"class": "knife", "confidence": 0.6, "box": [0, 0, 1, 1]}])
    out = layout.annotations / "review_queue.csv"
    assert export_queue(repo, out) == 6
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert list(rows[0].keys()) == QUEUE_COLUMNS
    assert rows[0]["frame_id"] == dataset[3] and rows[0]["priority"] == "4"
    assert all(r["decision"] == "" for r in rows)

    rows[0].update(decision="verified_positive", reviewer="alice", person_holding_weapon="yes")
    rows[1].update(decision="verified_negative", reviewer="alice", target_absent_attested="true")
    rows[2].update(decision="verified_negative", reviewer="alice")              # no attestation
    rows[3].update(decision="verified_positive", reviewer="")                    # no reviewer
    rows[4].update(decision="looks fine", reviewer="alice")                      # bad decision
    filled = tmp_path / "filled.csv"
    with open(filled, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, QUEUE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({**rows[5], "frame_id": "ghost_frame", "decision": "ambiguous", "reviewer": "alice"})
    result = import_reviews(repo, filled)
    assert result["applied"] == 2 and result["skipped_blank"] == 1 and len(result["problems"]) == 4
    statuses = dict(repo.fetchall("SELECT frame_id, verification_status FROM frames"))
    assert statuses[rows[0]["frame_id"]] == m.VERIFIED_POSITIVE
    assert statuses[rows[1]["frame_id"]] == m.VERIFIED_NEGATIVE
    assert sum(1 for s in statuses.values() if s == m.UNREVIEWED) == 4
    holding = repo.fetchone("SELECT person_holding_weapon FROM reviews WHERE frame_id = ?", (rows[0]["frame_id"],))[0]
    assert holding == 1
    assert export_queue(repo, out) == 4            # reviewed frames leave the queue


# --- exports --------------------------------------------------------------


def test_unverified_selection_has_no_label_fields_and_verified_is_separate(repo, layout, dataset):
    summary = exporter.export_all(repo, layout)
    assert summary["frame_manifest"] == 6 and summary["verified_labels"] == 0
    primary = read_jsonl(layout.selections / "unverified" / "primary_selection.jsonl")
    assert len(primary) == 6
    for rec in primary:
        assert not (exporter.LABEL_FIELDS & set(rec))
        assert rec["verification_status"] == m.UNREVIEWED and rec["intended_category"] == "cctv_weapon_positive"
    assert read_jsonl(layout.selections / "verified" / "verified_positive.jsonl") == []
    assert read_jsonl(layout.selections / "verified" / "verified_negative.jsonl") == []

    repo.add_review(dataset[0], reviewer="alice", decision=m.VERIFIED_POSITIVE, person_holding_weapon=True)
    repo.add_review(dataset[1], reviewer="alice", decision=m.VERIFIED_NEGATIVE, target_absent_attested=True)
    repo.add_review(dataset[2], reviewer="alice", decision=m.AMBIGUOUS)
    exporter.export_all(repo, layout)
    pos = read_jsonl(layout.selections / "verified" / "verified_positive.jsonl")
    neg = read_jsonl(layout.selections / "verified" / "verified_negative.jsonl")
    assert [r["frame_id"] for r in pos] == [dataset[0]] and pos[0]["person_holding_weapon"] is True
    assert [r["frame_id"] for r in neg] == [dataset[1]] and neg[0]["target_absent_attested"] is True
    labels = read_jsonl(layout.annotations / "verified_labels.jsonl")
    assert {r["frame_id"] for r in labels} == {dataset[0], dataset[1]}
    assert all(r["reviewer"] == "alice" and r["review_id"] for r in labels)


def test_exporter_refuses_to_label_an_unverified_frame():
    with pytest.raises(exporter.LabelLeak):
        exporter.guard_unverified({"frame_id": "f", "verification_status": m.CANDIDATE_POSITIVE, "label": "weapon"})
    with pytest.raises(exporter.LabelLeak):
        exporter.guard_unverified({"frame_id": "f", "verification_status": m.UNREVIEWED, "positive": True})
    assert exporter.guard_unverified({"frame_id": "f", "verification_status": m.VERIFIED_POSITIVE, "label": "x"})


def test_every_manifest_line_carries_status_license_and_provenance(repo, layout, dataset):
    exporter.export_all(repo, layout)
    frames = read_jsonl(layout.annotations / "frame_manifest.jsonl")
    required = {"frame_id", "video_id", "platform", "source_url", "timestamp_seconds", "intended_category",
                "verification_status", "image_path", "width", "height", "image_checksum",
                "image_quality_metrics", "deduplication_status", "duplicate_of", "rejection_reasons",
                "license_review_status", "license_normalized", "usage_restriction", "share_alike",
                "eligibility_decision_id", "created_at"}
    for rec in frames:
        assert required <= set(rec)
        assert rec["image_checksum"].startswith("sha256:") and layout.abs(rec["image_path"]).is_file()
        assert rec["license_normalized"] == "cc_by"
    videos = read_jsonl(layout.annotations / "video_manifest.jsonl")
    assert len(videos) == 1 and videos[0]["queries"] and videos[0]["video"]["sha256"]
    assert {"license_raw", "license_normalized", "usage_restriction", "share_alike"} <= set(videos[0])


def test_redistribution_export_excludes_restricted_frames(repo, layout):
    for vid, lic, usage in (("free", "cc_by", "none"), ("sharealike", "cc_by_sa", "share_alike"),
                            ("noncommercial", "cc_by_nc", "private_research_only"), ("mystery", "unknown", None)):
        build_dataset(repo, layout, {0: textured(hash(vid) % 1000), 10_000: textured(hash(vid) % 1000 + 1)}, vid=vid)
        granted = "granted" if usage else "unknown"
        repo.conn.execute(
            "UPDATE candidates SET license_normalized = ?, usage_restriction = ?, share_alike = ?, "
            "content_permission = ? WHERE platform_video_id = ?", (lic, usage, int(lic == "cc_by_sa"), granted, vid))
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)

    private = exporter.export_all(repo, layout, purpose="private_research")
    assert private["frame_manifest"] == 8
    kept_private = read_jsonl(layout.annotations / "frame_manifest.jsonl")
    assert {r["usage_restriction"] for r in kept_private} == {"none", "share_alike", "private_research_only", None}

    summary = exporter.export_all(repo, layout, purpose="redistribution")
    kept = read_jsonl(layout.annotations / "frame_manifest.redistribution.jsonl")
    assert summary["frame_manifest"] == 4 and summary["excluded"] == 4
    assert {r["usage_restriction"] for r in kept} == {"none", "share_alike"}
    excluded = read_jsonl(layout.annotations / "export_exclusions.redistribution.jsonl")
    assert len(excluded) == 4 and all(e["reason"] for e in excluded)
    attribution = read_jsonl(layout.annotations / "attribution_share_alike.redistribution.jsonl")
    assert len(attribution) == 2 and {a["license"] for a in attribution} == {"cc_by_sa"}
    with pytest.raises(ValueError):
        exporter.export_all(repo, layout, purpose="anything_goes")


def test_exports_are_stable_across_reruns(repo, layout, dataset):
    exporter.export_all(repo, layout)
    first = (layout.annotations / "frame_manifest.jsonl").read_bytes()
    exporter.export_all(repo, layout)
    assert (layout.annotations / "frame_manifest.jsonl").read_bytes() == first


# --- splits ---------------------------------------------------------------


def test_split_assignment_is_deterministic():
    assert assign_split("internet_archive:chan1") == assign_split("internet_archive:chan1")
    seen = {assign_split(f"g{i}") for i in range(300)}
    assert seen == {"train", "val", "test"}


def test_frames_of_one_video_and_videos_of_one_uploader_stay_together(repo, layout):
    for i in range(12):
        build_dataset(repo, layout, {0: textured(300 + i), 10_000: textured(400 + i)}, vid=f"vid{i:02d}")
        uploader = f"uploader{i % 4}"
        repo.conn.execute("UPDATE candidates SET uploader_id = ? WHERE platform_video_id = ?", (uploader, f"vid{i:02d}"))
    build_dataset(repo, layout, {0: textured(999)}, vid="movie", category="auxiliary_movie")
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    result = recommend_splits(repo)
    where = {vid: name for name, split in result["splits"].items() for vid in split["videos"]}
    assert len(where) == 13                                     # each video in exactly one split
    by_group: dict[str, set[str]] = {}
    for vid, group in result["groups"].items():
        by_group.setdefault(group, set()).add(where[vid])
    operational = {g: s for g, s in by_group.items() if s != {"auxiliary_only"}}
    assert all(len(s) == 1 for s in by_group.values()) and len(operational) == 4
    movie = repo.fetchone("SELECT candidate_id FROM candidates WHERE platform_video_id = 'movie'")[0]
    assert where[movie] == "auxiliary_only"
    for split in result["splits"].values():
        assert split["verified_frames"] == 0 and split["unverified_frames"] == split["selected_frames"]


# --- manifest consistency -------------------------------------------------


def test_frame_upsert_does_not_duplicate_or_reset_state(repo, layout, dataset):
    repo.add_review(dataset[0], reviewer="alice", decision=m.VERIFIED_POSITIVE)
    row = dict(repo.fetchone("SELECT * FROM frames WHERE frame_id = ?", (dataset[0],)))
    repo.upsert_frame({"frame_id": row["frame_id"], "video_id": row["video_id"], "timestamp_ms": row["timestamp_ms"],
                       "sampling_mode": "fixed", "image_path": row["image_path"], "image_sha256": row["image_sha256"]})
    after = dict(repo.fetchone("SELECT * FROM frames WHERE frame_id = ?", (dataset[0],)))
    assert repo.scalar("SELECT COUNT(*) FROM frames") == 6
    assert after["verification_status"] == m.VERIFIED_POSITIVE and after["dedup_status"] == row["dedup_status"]


def test_foreign_keys_hold(repo, dataset):
    assert repo.fetchall("PRAGMA foreign_key_check") == []
    with pytest.raises(sqlite3.IntegrityError):
        repo.upsert_frame({"frame_id": "x_0000000000", "video_id": "no_such_video", "timestamp_ms": 0,
                           "sampling_mode": "fixed", "image_path": "p"})
