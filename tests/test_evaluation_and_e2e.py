"""Evaluation metrics, report generation, configuration, dry run, resume, and the end-to-end run."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest

from video_agent import models as m
from video_agent import pipeline
from video_agent.acquisition.validator import sha256_file
from video_agent.config import ConfigError, load_config
from video_agent.db.repository import Repository
from video_agent.db.schema import LATEST_VERSION, migrate
from video_agent.dedup.engine import run_dedup
from video_agent.discovery.base import AdapterResult, SearchAdapter
from video_agent.evaluation.metrics import NE, distribution, evaluate_all, rate
from video_agent.evaluation.report import flatten, write_reports

from conftest import make_candidate, needs_ffmpeg, textured
from test_dedup import build_dataset

# --- metric helpers -------------------------------------------------------


def test_rate_carries_formula_and_denominator():
    r = rate(3, 4, "a / b")
    assert r == {"value": 0.75, "numerator": 3, "denominator": 4, "formula": "a / b"}


def test_zero_denominator_is_not_evaluated_not_zero():
    r = rate(0, 0, "a / b")
    assert r["value"] == NE and r["value"] != 0


def test_distribution():
    d = distribution([1, 2, 3, 4, 5, None])
    assert d["count"] == 5 and d["min"] == 1 and d["max"] == 5 and d["median"] == 3 and d["mean"] == 3
    assert distribution([]) == NE and distribution([None]) == NE


# --- empty and populated databases ----------------------------------------


def test_nothing_processed_reports_not_evaluated_everywhere(repo, layout):
    ev = evaluate_all(repo, layout)
    for section in ("acquisition", "extraction", "quality", "deduplication", "screening", "diversity",
                    "provenance", "reliability"):
        assert ev[section]["status"] == NE and ev[section]["reason"], section
    assert ev["model_performance"] == NE
    text = json.dumps(ev)
    assert '"candidates_discovered": 0' not in text and '"total_frames_extracted": 0' not in text


def test_metrics_match_hand_computed_values(repo, layout):
    a = textured(50)
    flat = (textured(51) * 0 + 128).astype("uint8")
    ids = build_dataset(repo, layout, {0: a, 500: a, 10_000: textured(52), 20_000: textured(53), 30_000: flat})
    cid = repo.fetchone("SELECT candidate_id FROM candidates")[0]
    repo.conn.execute("UPDATE candidates SET state = 'processed', attempts = 1 WHERE candidate_id = ?", (cid,))
    repo.conn.execute("UPDATE videos SET extraction_status = 'completed', extraction_seconds = 2.5")
    for vid, state in (("pend0000001", m.PENDING_REVIEW), ("pend0000002", m.PENDING_REVIEW),
                       ("rej00000001", m.REJECTED)):
        c, _ = repo.upsert_candidate(make_candidate("youtube", vid), query="q", category="cctv_hard_negative",
                                     search_method="official_api")
        repo.set_candidate_state(c, state, "test")
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    repo.add_review(ids[2], reviewer="alice", decision=m.VERIFIED_POSITIVE)
    job = repo.start_job("acquire")
    repo.add_event(job, "retry", item_id=cid, category="download")
    repo.add_event(job, "failure", item_id="x", category="server")
    repo.add_event(job, "skip", item_id="y", category="storage_cap")
    repo.finish_job(job)

    ev = evaluate_all(repo, layout)
    acq = ev["acquisition"]
    assert acq["candidates_discovered"] == 4 and acq["candidates_rejected"] == 1
    assert acq["candidates_pending_review"] == 2 and acq["successful_downloads"] == 1
    assert acq["acquisition_success_rate"]["value"] == 1.0 and acq["acquisition_success_rate"]["denominator"] == 1
    assert acq["candidates_by_platform"] == {"internet_archive": 1, "youtube": 3}

    ext = ev["extraction"]
    assert ext["total_frames_extracted"] == 5 and ext["videos_processed"] == 1
    assert ext["average_frames_per_video"]["value"] == 5.0
    assert ext["extraction_throughput_fps"]["value"] == 2.0          # 5 frames / 2.5 s
    assert ext["extraction_error_rate"]["value"] == 0.0
    assert ext["frames_per_category"] == {"cctv_weapon_positive": 5}

    q = ev["quality"]
    assert q["frames_evaluated"] == 5 and q["frames_by_outcome"][m.Q_ACCEPTED] == 4
    assert sum(q["frames_by_outcome"].values()) == 5 and q["blur_score_distribution"]["count"] == 5

    d = ev["deduplication"]
    assert d["frames_evaluated"] == 4 and d["frames_retained"] == 3
    assert d["temporally_redundant"] + d["exact_duplicates"] == 1
    assert d["redundancy_rate"] == {"value": 0.25, "numerator": 1, "denominator": 4,
                                    "formula": d["redundancy_rate"]["formula"]}
    assert d["threshold_evaluation"] == NE

    p = ev["provenance"]
    assert p["frames_total"] == 5 and p["verified_frames"] == 1 and p["unverified_frames"] == 4
    assert p["verified_fraction"]["value"] == 0.2
    # build_dataset records a non-eligible decision and no video file: provenance must say so, not hide it.
    assert p["frames_with_complete_provenance"] == 0
    assert {"eligible_decision", "source_video_file"} <= set(p["missing_links"])

    rel = ev["reliability"]
    assert rel["retry_count"] == 1 and rel["failure_categories"] == {"server": 1}
    assert rel["skip_categories"] == {"storage_cap": 1} and rel["jobs_by_status"] == {"completed": 1}
    assert ev["diversity"]["unique_source_videos"] == 1
    assert ev["diversity"]["visual_diversity"]["selected_frames_sampled"] == 3
    assert ev["screening"]["status"] == NE


def test_every_rate_in_the_report_has_a_formula(repo, layout):
    build_dataset(repo, layout, {0: textured(1), 10_000: textured(2)})
    repo.conn.execute("UPDATE videos SET extraction_status = 'completed', extraction_seconds = 1")
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "numerator" in node and "denominator" in node:
                found.append(node)
            for value in node.values():
                walk(value)

    walk(evaluate_all(repo, layout))
    assert len(found) >= 8
    assert all(isinstance(r.get("formula"), str) and "/" in r["formula"] for r in found)


def test_reports_are_written_and_parse(repo, layout):
    build_dataset(repo, layout, {0: textured(1), 10_000: textured(2)})
    repo.conn.execute("UPDATE videos SET extraction_status = 'completed', extraction_seconds = 1")
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    write_reports(repo, layout)
    for name in ("acquisition_report.json", "frame_quality_report.json", "deduplication_report.json",
                 "dataset_evaluation.json"):
        assert isinstance(json.loads((layout.reports / name).read_text(encoding="utf-8")), dict)
    rows = list(csv.reader(open(layout.reports / "dataset_summary.csv", encoding="utf-8")))
    assert rows[0] == ["metric", "value"] and len(rows) > 30
    assert any(r[0].endswith(".formula") for r in rows)
    summary = (layout.reports / "summary.md").read_text(encoding="utf-8")
    assert "not model-performance metrics" in summary and "Model performance" in summary
    full = json.loads((layout.reports / "dataset_evaluation.json").read_text(encoding="utf-8"))
    assert full["model_performance"] == NE
    for banned in ("mAP", "precision", "recall", "accuracy"):
        assert banned not in json.dumps(full["quality"]) and banned not in json.dumps(full["acquisition"])


def test_flatten():
    out: list = []
    flatten("", {"a": {"b": 1, "r": rate(1, 2, "x / y")}, "l": []}, out)
    assert ("a.b", 1) in out and ("a.r", 0.5) in out and ("a.r.formula", "x / y") in out and ("l", "[]") in out


# --- configuration --------------------------------------------------------


def test_default_config_is_valid_and_keeps_risky_options_off():
    cfg = load_config("config/default.yaml")
    assert cfg.search.ytdlp_search_fallback is False and cfg.acquisition.backends["ytdlp"] is False
    assert cfg.screening.enabled is False and cfg.dedup.embedding.enabled is False
    assert sum(len(v) for v in cfg.queries.values()) == 120
    assert set(cfg.queries) <= set(m.CATEGORIES)


@pytest.mark.parametrize("body,needle", [
    ("storage: {root: x}\nextraction: {interval_seconds: -1}\n", "extraction.interval_seconds"),
    ("storage: {root: x}\nextraction: {mode: psychic}\n", "extraction.mode"),
    ("storage: {root: x}\nplatforms: {dailymotion: {enabled: true}}\n", "platforms"),
    ("storage: {root: x}\nqueries: {weapons_galore: [a]}\n", "queries"),
    ("storage: {root: x}\nquality: {blur_min: {cctv: 1}}\n", "quality"),
    ("storage: {root: x}\nunknown_section: 1\n", "unknown_section"),
    ("extraction: {mode: fixed}\n", "storage"),
    ("- just\n- a list\n", "mapping"),
])
def test_invalid_config_fails_and_names_the_key(tmp_path, body, needle):
    path = tmp_path / "c.yaml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ConfigError) as err:
        load_config(path)
    assert needle in str(err.value)


def test_missing_config_file():
    with pytest.raises(ConfigError):
        load_config("no/such/config.yaml")


# --- migrations and jobs --------------------------------------------------


def test_migration_is_idempotent_and_preserves_rows(tmp_path):
    db = tmp_path / "m.sqlite"
    repo = Repository(db)
    cid, _ = repo.upsert_candidate(make_candidate(), query="q", category="cctv_weapon_positive",
                                   search_method="official_api")
    repo.close()
    again = Repository(db)
    assert again.schema_version == LATEST_VERSION and migrate(again.conn, db) == LATEST_VERSION
    assert again.get_candidate(cid)["platform"] == "youtube"
    assert again.scalar("SELECT COUNT(*) FROM schema_version") == LATEST_VERSION
    again.close()


def test_unfinished_job_is_marked_interrupted_and_linked_on_restart(repo):
    first = repo.start_job("extract")                     # never finished: the process "died"
    second = repo.start_job("extract")
    repo.finish_job(second)
    jobs = {r["job_id"]: r for r in repo.fetchall("SELECT * FROM jobs")}
    assert jobs[first]["status"] == "interrupted" and jobs[second]["resumed_from"] == first
    events = [r["event"] for r in repo.fetchall("SELECT event FROM job_events ORDER BY event_id")]
    assert events == ["interrupt", "resume"]
    other = repo.start_job("dedup")
    assert repo.fetchone("SELECT resumed_from FROM jobs WHERE job_id = ?", (other,))[0] is None


# --- dry run --------------------------------------------------------------


class StubAdapter(SearchAdapter):
    name = "internet_archive"

    def search(self, query, category, limit):
        cand = make_candidate("internet_archive", "stub_item", license_normalized="cc_by", duration_seconds=30.0)
        ev = {"kind": "method", "evidence_type": "platform_official_download", "platform": "internet_archive",
              "method": "official_direct", "created_by": "adapter:internet_archive",
              "detail": {"endpoint": "e", "response_field": "f", "response_sha256": "h",
                         "download_url": "https://archive.org/download/stub_item/a.mp4", "retrieved_at": "t"}}
        blocked = make_candidate("internet_archive", "stub_nd", license_normalized="cc_by_nd")
        return AdapterResult(status=m.A_OK, candidates=[cand, blocked], evidence={"stub_item": ev})


def test_dry_run_plans_without_touching_the_dataset(ctx_factory, tmp_path):
    ctx = ctx_factory(dry_run=True)
    root = tmp_path / "raw_dataset"
    assert not root.exists()
    pipeline.discover(ctx, adapters={"internet_archive": StubAdapter()})
    pipeline.rank(ctx)
    stats = pipeline.eligibility(ctx)
    plan = pipeline.plan(ctx)
    assert stats[m.ELIGIBLE] == 1 and stats[m.PENDING_REVIEW] == 1
    assert [p["candidate_id"] for p in plan["would_download"]] and plan["candidates"] == 2
    assert plan["would_download"][0]["license"] == "cc_by"
    assert not root.exists()                               # nothing was created or downloaded


def test_discovery_is_idempotent_and_records_adapter_status(ctx_factory):
    ctx = ctx_factory()
    for _ in range(2):
        pipeline.discover(ctx, adapters={"internet_archive": StubAdapter()})
    assert ctx.repo.scalar("SELECT COUNT(*) FROM candidates") == 2
    assert ctx.repo.scalar("SELECT COUNT(*) FROM permission_evidence") == 1
    status = ctx.repo.fetchone("SELECT * FROM adapter_status WHERE adapter = 'internet_archive'")
    assert status["status"] == m.A_UNVERIFIED and status["last_result"] == m.A_OK


def test_unconfigured_platforms_do_not_stop_a_run(ctx_factory):
    ctx = ctx_factory(platforms={"internet_archive": {"enabled": False}, "wikimedia_commons": {"enabled": True},
                                 "youtube": {"enabled": True}, "vimeo": {"enabled": True},
                                 "bilibili": {"enabled": True}})
    stats = pipeline.discover(ctx)
    got = {name: p["status"] for name, p in stats["platforms"].items()}
    assert got == {"youtube": m.A_NOT_CONFIGURED, "vimeo": m.A_NOT_CONFIGURED, "bilibili": m.A_UNSUPPORTED,
                   "wikimedia_commons": m.A_NOT_CONFIGURED}
    assert stats["queries_run"] == 0 and ctx.repo.scalar("SELECT COUNT(*) FROM candidates") == 0
    assert ctx.repo.scalar("SELECT COUNT(*) FROM job_events WHERE event = 'skip'") == 4


# --- end to end -----------------------------------------------------------


def import_corpus(ctx, corpus, names):
    ids = {}
    for name in names:
        category = "cctv_hard_negative" if name in ("static", "dark") else "cctv_weapon_positive"
        ids[name] = pipeline.import_local(ctx, corpus[name], category=category, evidence_type="own_content",
                                          reviewer="tester", declaration="generated locally with ffmpeg lavfi")
    return ids


@needs_ffmpeg
def test_end_to_end_local_import(ctx_factory, corpus):
    ctx = ctx_factory()
    names = ["moving", "static", "dark", "lowres", "reencoded", "truncated", "not_video"]
    source_hashes = {n: sha256_file(corpus[n]) for n in names}
    ids = import_corpus(ctx, corpus, names)
    out = pipeline.run(ctx, skip_discovery=True)

    assert out["eligibility"][m.ELIGIBLE] == 7
    assert out["acquire"]["downloaded"] == 5 and out["acquire"]["failed"] == 2
    states = {n: ctx.repo.get_candidate(c)["state"] for n, c in ids.items()}
    assert states["truncated"] == m.FAILED and states["not_video"] == m.FAILED
    assert all(states[n] == m.PROCESSED for n in ("moving", "static", "dark", "lowres", "reencoded"))
    for n in ("truncated", "not_video"):
        video = ctx.repo.get_video(ids[n])
        assert video["validation_status"] == "quarantined"
        assert ctx.layout.abs(video["file_path"]).parent == ctx.layout.video_quarantine

    # Source files are untouched, and stored copies match them.
    for n in names:
        assert sha256_file(corpus[n]) == source_hashes[n]
    for n in ("moving", "static"):
        video = ctx.repo.get_video(ids[n])
        assert video["sha256"] == source_hashes[n] and ctx.layout.abs(video["file_path"]).is_file()

    frames = ctx.repo.fetchall("SELECT * FROM frames")
    assert len(frames) == 8 + 6 + 4 + 4 + 8
    assert all(f["verification_status"] == m.UNREVIEWED for f in frames)       # nothing is labeled
    assert all(ctx.layout.abs(f["image_path"]).is_file() for f in frames)
    for f in frames:
        assert f["frame_id"] == f"{f['video_id']}_{f['timestamp_ms']:010d}"
        assert ctx.layout.abs(f["image_path"]).stem == f["frame_id"]

    # The static clip collapses to one representative; the re-encoded clip duplicates the original.
    static_selected = ctx.repo.scalar(
        "SELECT COUNT(*) FROM frames WHERE video_id = ? AND in_primary_selection = 1", (ids["static"],))
    assert static_selected == 1
    reenc = ctx.repo.fetchall("SELECT dedup_status, duplicate_of FROM frames WHERE video_id = ?", (ids["reencoded"],))
    moving_ids = {r[0] for r in ctx.repo.fetchall("SELECT frame_id FROM frames WHERE video_id = ?", (ids["moving"],))}
    cross = [r for r in reenc if r["duplicate_of"] in moving_ids] + [
        r for r in ctx.repo.fetchall("SELECT duplicate_of FROM frames WHERE video_id = ?", (ids["moving"],))
        if r["duplicate_of"] and r["duplicate_of"] not in moving_ids]
    assert len(cross) >= 6
    # Dark frames are kept and flagged, not rejected.
    dark = ctx.repo.fetchall(
        "SELECT r.decision FROM filter_results r JOIN frames f ON f.frame_id = r.frame_id "
        "WHERE f.video_id = ? AND r.filter_name = 'exposure'", (ids["dark"],))
    assert dark and {r[0] for r in dark} == {m.Q_FLAGGED}

    # Outputs exist; verified selections are empty; reports are populated.
    lay = ctx.layout
    for path in (lay.annotations / "frame_manifest.jsonl", lay.annotations / "video_manifest.jsonl",
                 lay.annotations / "verified_labels.jsonl", lay.annotations / "review_queue.csv",
                 lay.selections / "unverified" / "primary_selection.jsonl",
                 lay.selections / "verified" / "verified_positive.jsonl",
                 lay.selections / "splits" / "split_recommendation.json", lay.reports / "summary.md",
                 lay.reports / "dataset_evaluation.json", lay.reports / "dataset_summary.csv",
                 lay.reports / "acquisition_report.json", lay.reports / "frame_quality_report.json",
                 lay.reports / "deduplication_report.json", lay.db_path):
        assert path.is_file(), path
    assert (lay.selections / "verified" / "verified_positive.jsonl").read_text() == ""
    ev = json.loads((lay.reports / "dataset_evaluation.json").read_text(encoding="utf-8"))
    assert ev["acquisition"]["successful_downloads"] == 5
    assert ev["acquisition"]["acquisition_success_rate"]["value"] == round(5 / 7, 4)
    assert ev["provenance"]["provenance_completeness"]["value"] == 1.0
    assert ev["provenance"]["verified_frames"] == 0 and ev["screening"]["status"] == NE
    assert ev["reliability"]["failure_categories"] == {"corrupt": 2}

    # Running everything again changes nothing.
    counts = {t: ctx.repo.scalar(f"SELECT COUNT(*) FROM {t}") for t in ("candidates", "videos", "frames",
                                                                         "filter_results", "dedup_records")}
    manifest = (lay.annotations / "frame_manifest.jsonl").read_bytes()
    again = pipeline.run(ctx, skip_discovery=True)
    assert again["acquire"]["downloaded"] == 0 and again["extract"]["frames"] == 0
    assert counts == {t: ctx.repo.scalar(f"SELECT COUNT(*) FROM {t}") for t in counts}
    assert (lay.annotations / "frame_manifest.jsonl").read_bytes() == manifest


@needs_ffmpeg
def test_extraction_resumes_after_interruption_without_duplicates(ctx_factory, corpus):
    ctx = ctx_factory()
    ids = import_corpus(ctx, corpus, ["moving"])
    pipeline.eligibility(ctx)
    pipeline.acquire(ctx)
    with pytest.raises(KeyboardInterrupt):
        pipeline.extract(ctx, stop_after_segments=1)        # stops after the first 3-second segment
    vid = ids["moving"]
    partial = ctx.repo.scalar("SELECT COUNT(*) FROM frames WHERE video_id = ?", (vid,))
    video = ctx.repo.get_video(vid)
    assert partial == 3 and video["extraction_status"] == "in_progress" and video["extraction_checkpoint_ms"] == 3000
    assert ctx.repo.get_candidate(vid)["state"] == m.DOWNLOADED

    stats = pipeline.extract(ctx)
    stamps = [r[0] for r in ctx.repo.fetchall(
        "SELECT timestamp_ms FROM frames WHERE video_id = ? ORDER BY timestamp_ms", (vid,))]
    assert stats["resumed"] == 1 and stats["frames"] == 5
    assert len(stamps) == 8 and len(set(stamps)) == 8
    files = list(ctx.layout.frame_dir("cctv_weapon_positive", vid).iterdir())
    assert len(files) == 8
    assert ctx.repo.get_video(vid)["extraction_status"] == "completed"
    assert ctx.repo.get_candidate(vid)["state"] == m.PROCESSED
    jobs = ctx.repo.fetchall("SELECT status, resumed_from FROM jobs WHERE stage = 'extract' ORDER BY started_at, rowid")
    assert [j["status"] for j in jobs] == ["interrupted", "completed"] and jobs[1]["resumed_from"]
    ev = evaluate_all(ctx.repo, ctx.layout)
    assert ev["reliability"]["interrupted_jobs"] == 1 and ev["reliability"]["successfully_resumed_jobs"] == 1

    # A third run finds nothing to do.
    assert pipeline.extract(ctx)["frames"] == 0
    assert ctx.repo.scalar("SELECT COUNT(*) FROM frames") == 8


@needs_ffmpeg
def test_frame_limits_and_quarantine_of_a_damaged_frame(ctx_factory, corpus):
    ctx = ctx_factory(extraction={"max_frames_per_video": 3, "max_frames_per_job": 5, "interval_seconds": 1.0,
                                  "segment_seconds": 3})
    ids = import_corpus(ctx, corpus, ["moving", "lowres"])
    pipeline.eligibility(ctx)
    pipeline.acquire(ctx)
    pipeline.extract(ctx)
    per_video = dict(ctx.repo.fetchall("SELECT video_id, COUNT(*) FROM frames GROUP BY video_id"))
    assert sum(per_video.values()) == 5 and max(per_video.values()) == 3   # per-video and per-job limits

    victim = ctx.repo.fetchone("SELECT frame_id, image_path FROM frames ORDER BY frame_id LIMIT 1")
    path = ctx.layout.abs(victim["image_path"])
    path.write_bytes(path.read_bytes()[:300])              # damage one frame on disk
    stats = pipeline.filter_frames(ctx)
    assert stats[m.Q_QUARANTINE] == 1
    row = ctx.repo.fetchone("SELECT * FROM frames WHERE frame_id = ?", (victim["frame_id"],))
    moved = ctx.layout.abs(row["image_path"])
    assert row["quality_outcome"] == m.Q_QUARANTINE and moved.is_file() and not path.exists()
    assert ctx.layout.frame_quarantine in moved.parents     # quarantined, not deleted
    reason = ctx.repo.fetchone("SELECT reason FROM filter_results WHERE frame_id = ?", (victim["frame_id"],))[0]
    assert "decode" in reason
    assert len(ids) == 2


@needs_ffmpeg
def test_import_requires_real_evidence(ctx_factory, corpus):
    ctx = ctx_factory()
    with pytest.raises(pipeline.PipelineError):
        pipeline.import_local(ctx, corpus["moving"], category="cctv_weapon_positive", evidence_type="own_content",
                              reviewer="  ", declaration="mine")
    with pytest.raises(pipeline.PipelineError):
        pipeline.import_local(ctx, corpus["moving"], category="cctv_weapon_positive",
                              evidence_type="reviewer_says_ok", reviewer="tester")
    # No declaration: the candidate exists but is not eligible, so nothing is copied.
    cid = pipeline.import_local(ctx, corpus["moving"], category="cctv_weapon_positive",
                                evidence_type="own_content", reviewer="tester", declaration=None)
    stats = pipeline.eligibility(ctx)
    assert stats[m.PENDING_REVIEW] == 1 and ctx.repo.get_candidate(cid)["state"] == m.PENDING_REVIEW
    assert pipeline.acquire(ctx)["downloaded"] == 0
    assert hashlib.sha256(corpus["moving"].read_bytes()).hexdigest() == ctx.repo.get_candidate(cid)["platform_video_id"]
