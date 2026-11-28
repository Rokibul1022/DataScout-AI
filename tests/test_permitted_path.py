"""Quota and cache for YouTube discovery, sidecar import, request drafts, frame-set import, person flag."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from PIL import Image

from video_agent import models as m
from video_agent import pipeline
from video_agent.acquisition.retry import FatalError, RetryPolicy
from video_agent.dataset import exporter
from video_agent.dedup.engine import run_dedup
from video_agent.discovery.quota import ApiCache, QuotaLedger, quota_day
from video_agent.discovery.youtube import YouTubeAdapter
from video_agent.eligibility import policy
from video_agent.eligibility.licenses import detect_license_from_text
from video_agent.evaluation.metrics import evaluate_all
from video_agent.review.queue import export_queue
from video_agent.review.requests import write_request_drafts

from conftest import make_candidate, textured
from test_dedup import build_dataset

FAST = RetryPolicy(max_attempts=2, base_seconds=0.01, max_seconds=0.02, jitter=False)
T0 = datetime(2026, 10, 13, 20, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


def yt_client(calls, *, quota_error=False):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path.rsplit("/", 1)[-1], dict(request.url.params)))
        if quota_error:
            return httpx.Response(403, json={"error": {"errors": [{"reason": "quotaExceeded"}]}})
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json={"items": [{"id": {"videoId": f"vid{i:08d}"}} for i in range(3)]})
        ids = request.url.params["id"].split(",")
        return httpx.Response(200, json={"items": [
            {"id": v, "snippet": {"title": "rifle"}, "contentDetails": {"duration": "PT20S"},
             "status": {"license": "youtube"}} for v in ids]})

    return httpx.Client(transport=httpx.MockTransport(handler))


# --- quota ledger and cache -----------------------------------------------


def test_quota_day_is_pacific():
    assert quota_day(datetime(2026, 10, 14, 6, 0, tzinfo=timezone.utc)) == "2026-10-13"
    assert quota_day(datetime(2026, 10, 14, 9, 0, tzinfo=timezone.utc)) == "2026-10-14"


def test_ledger_counts_stops_and_resumes_next_day(tmp_path):
    clock = Clock()
    ledger = QuotaLedger(tmp_path / "q.json", 250, clock)
    ledger.spend(100)
    ledger.spend(101)
    assert ledger.status()["used"] == 201 and ledger.status()["remaining"] == 49
    with pytest.raises(FatalError) as err:
        ledger.spend(100)
    assert err.value.category == "quota" and ledger.status()["used"] == 201      # nothing overspent
    assert QuotaLedger(tmp_path / "q.json", 250, clock).status()["used"] == 201  # persisted
    clock.now += timedelta(days=1)
    assert ledger.status()["used"] == 0
    ledger.spend(100)
    ledger.mark_exhausted()
    assert ledger.status()["remaining"] == 0
    with pytest.raises(FatalError):
        ledger.spend(1)
    clock.now += timedelta(days=1)
    ledger.spend(1)


def test_cache_round_trip_and_expiry(tmp_path):
    clock = Clock()
    cache = ApiCache(tmp_path / "c", max_age_days=30, clock=clock)
    assert cache.get(query="a") is None
    cache.put([{"x": 1}], query="a")
    assert cache.get(query="a") == [{"x": 1}] and cache.get(query="b") is None
    clock.now += timedelta(days=31)
    assert cache.get(query="a") is None


def test_youtube_spends_101_units_asks_for_50_and_caches(tmp_path):
    calls, clock = [], Clock()
    ledger = QuotaLedger(tmp_path / "q.json", 1000, clock)
    cache = ApiCache(tmp_path / "c", clock=clock)
    adapter = YouTubeAdapter("KEY", yt_client(calls), policy=FAST, ledger=ledger, cache=cache)
    first = adapter.search("rifle range", "ordinary_weapon_positive", 2)
    assert first.status == m.A_OK and len(first.candidates) == 2
    assert [c[0] for c in calls] == ["search", "videos"] and calls[0][1]["maxResults"] == "50"
    assert ledger.status()["used"] == 101
    again = adapter.search("rifle range", "ordinary_weapon_positive", 3)
    assert again.status == m.A_OK and len(again.candidates) == 3            # all results were cached
    assert len(calls) == 2 and ledger.status()["used"] == 101                # no call, no quota
    assert "cache" in again.detail


def test_youtube_stops_cleanly_at_the_budget_and_resumes_next_day(tmp_path):
    calls, clock = [], Clock()
    ledger = QuotaLedger(tmp_path / "q.json", 150, clock)
    adapter = YouTubeAdapter("KEY", yt_client(calls), policy=FAST, ledger=ledger,
                             cache=ApiCache(tmp_path / "c", clock=clock))
    assert adapter.search("one", "c", 5).status == m.A_OK
    blocked = adapter.search("two", "c", 5)
    assert blocked.status == m.A_ERROR and blocked.error_category == "quota"
    assert len(calls) == 2                                   # the second query made no request at all
    clock.now += timedelta(days=1)
    assert adapter.search("two", "c", 5).status == m.A_OK and len(calls) == 4


def test_platform_quota_response_stops_the_rest_of_the_day(tmp_path):
    calls, clock = [], Clock()
    ledger = QuotaLedger(tmp_path / "q.json", 10_000, clock)
    adapter = YouTubeAdapter("KEY", yt_client(calls, quota_error=True), policy=FAST, ledger=ledger)
    res = adapter.search("one", "c", 5)
    assert res.status == m.A_ERROR and res.error_category == "quota" and ledger.status()["exhausted"]
    adapter.search("two", "c", 5)
    assert len(calls) == 1                                   # no further requests today


def test_discovery_stops_the_platform_on_quota_and_keeps_going_elsewhere(ctx_factory, tmp_path):
    ctx = ctx_factory(queries={"ordinary_weapon_positive": ["q1", "q2", "q3"]})
    calls = []
    ledger = QuotaLedger(tmp_path / "q.json", 150, Clock())
    adapter = YouTubeAdapter("KEY", yt_client(calls), policy=FAST, ledger=ledger)
    stats = pipeline.discover(ctx, adapters={"youtube": adapter})
    assert stats["platforms"]["youtube"]["queries"] == 2 and stats["created"] == 3
    assert ctx.repo.scalar("SELECT COUNT(*) FROM job_events WHERE event='failure' AND category='quota'") == 1
    states = {r[0] for r in ctx.repo.fetchall("SELECT state FROM candidates")}
    pipeline.eligibility(ctx)
    assert states == {m.DISCOVERED}
    assert {r[0] for r in ctx.repo.fetchall("SELECT state FROM candidates")} == {m.PENDING_REVIEW}


def test_key_check():
    ok, detail = YouTubeAdapter("KEY", httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"items": [{"id": "x"}]}))), policy=FAST).check_key()
    assert ok and "passed" in detail
    bad, detail = YouTubeAdapter("KEY", httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json={"error": "keyInvalid"}))), policy=FAST).check_key()
    assert not bad and "KEY" not in detail
    assert YouTubeAdapter(None, httpx.Client(), policy=FAST).check_key()[0] is False


# --- sidecar import -------------------------------------------------------


def test_import_scan_uses_sidecars_and_leaves_originals_alone(ctx_factory):
    ctx = ctx_factory()
    folder = ctx.layout.import_dir
    for name in ("mine.mp4", "given.mp4", "nosidecar.mp4", "badcat.mp4", "noletter.mp4"):
        (folder / name).write_bytes(name.encode() * 500)
    (folder / "reply.eml").write_text("You may use my video. - Owner", encoding="utf-8")
    side = lambda name, **spec: (folder / f"{name}.json").write_text(json.dumps(spec), encoding="utf-8")  # noqa: E731
    side("mine.mp4", category="cctv_weapon_positive", evidence="own_content", reviewer="Tester",
         declaration="I recorded this")
    side("given.mp4", category="ordinary_weapon_positive", evidence="rights_holder_supplied_file",
         reviewer="Tester", issuer="The Owner", artifact="reply.eml", usage_restriction="none")
    side("badcat.mp4", category="weapons", evidence="own_content", reviewer="Tester", declaration="mine")
    side("noletter.mp4", category="cctv_weapon_positive", evidence="rights_holder_supplied_file",
         reviewer="Tester", issuer="Someone")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}

    result = pipeline.import_scan(ctx)
    assert sorted(r["file"] for r in result["registered"]) == ["given.mp4", "mine.mp4"]
    assert len(result["problems"]) == 3
    assert any("no sidecar" in p for p in result["problems"])
    assert any("issuer and artifact" in p for p in result["problems"])
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()} == before
    stats = pipeline.eligibility(ctx)
    assert stats[m.ELIGIBLE] == 2
    given = ctx.repo.fetchone("SELECT * FROM candidates WHERE title = 'given'")
    assert given["platform_video_id"] == before["given.mp4"] and given["usage_restriction"] == "none"
    types = {r[0] for r in ctx.repo.fetchall("SELECT evidence_type FROM permission_evidence")}
    assert types == {"own_content", "rights_holder_supplied_file"}
    # Scanning again registers nothing twice.
    pipeline.import_scan(ctx)
    assert ctx.repo.scalar("SELECT COUNT(*) FROM candidates") == 2
    assert ctx.repo.scalar("SELECT COUNT(*) FROM permission_evidence") == 2


# --- permission-request drafts --------------------------------------------


def test_request_drafts_are_written_for_pending_candidates_only_and_never_sent(repo, layout):
    a, _ = repo.upsert_candidate(make_candidate("youtube", "aaaaaaaaaaa", title="Rifle drill", uploader="RangeGuy"),
                                 query="q", category="ordinary_weapon_positive", search_method="official_api")
    b, _ = repo.upsert_candidate(make_candidate("youtube", "bbbbbbbbbbb"), query="q",
                                 category="ordinary_weapon_positive", search_method="official_api")
    c, _ = repo.upsert_candidate(make_candidate("internet_archive", "item"), query="q",
                                 category="ordinary_weapon_positive", search_method="official_api")
    repo.set_candidate_state(a, m.PENDING_REVIEW, "x")
    repo.set_candidate_state(c, m.PENDING_REVIEW, "x")
    repo.update_candidate(a, metadata_score=0.9)
    result = write_request_drafts(repo, layout, top=10, sender="Dr. Example, example@example.org")
    assert result["written"] == 1 and result["sent"] == 0
    files = list((layout.annotations / "permission_requests").iterdir())
    assert [f.name for f in files] == [f"{a}.txt"]
    text = files[0].read_text(encoding="utf-8")
    for needle in ("DRAFT - not sent", "https://example.test/aaaaaaaaaaa", "Rifle drill", "RangeGuy",
                   "still frames", "written permission", "copy of the original video file", "research",
                   "Dr. Example", "rights_holder_supplied_file"):
        assert needle in text, needle
    files[0].write_text("my edited draft", encoding="utf-8")
    again = write_request_drafts(repo, layout, top=10)
    assert again["written"] == 0 and again["already_existed"] == 1
    assert files[0].read_text(encoding="utf-8") == "my edited draft"       # edits are never overwritten
    assert repo.get_candidate(a)["state"] == m.PENDING_REVIEW and b          # drafting changes no state


# --- frame-set import -----------------------------------------------------

CC_BY = "Creative Commons Attribution 4.0 International Public License\nhttps://creativecommons.org/licenses/by/4.0/"
CC_BY_ND = "Attribution-NoDerivatives 4.0 International\nhttps://creativecommons.org/licenses/by-nd/4.0/"


@pytest.mark.parametrize("text,expected", [
    (CC_BY, "cc_by"), (CC_BY_ND, "cc_by_nd"),
    ("CC0 1.0 Universal Public Domain Dedication", "cc0"),
    ("Attribution-ShareAlike 4.0 International", "cc_by_sa"),
    ("Attribution-NonCommercial 4.0 International", "cc_by_nc"),
    ("Attribution-NonCommercial-ShareAlike 4.0", "cc_by_nc_sa"),
    ("Attribution-NonCommercial-NoDerivatives 4.0 International", "cc_by_nc_nd"),
    ("Creative Commons Attribution-Non-Commercial-No Derivatives", "cc_by_nc_nd"),
    ("All rights reserved.", "unknown"), ("free to use, trust me", "unknown"), ("", "unknown"), (None, "unknown"),
])
def test_license_is_read_from_the_text(text, expected):
    assert detect_license_from_text(text) == expected


def frame_folder(tmp_path, n=4):
    folder = tmp_path / "their_frames"
    folder.mkdir()
    for i in range(n):
        Image.fromarray(textured(900 + i)).save(folder / f"img_{i:03d}.png")
    (folder / "notes.txt").write_text("not an image", encoding="utf-8")
    return folder


def test_frame_set_import_with_license_text(ctx_factory, tmp_path):
    ctx = ctx_factory()
    folder = frame_folder(tmp_path)
    lic = tmp_path / "LICENSE.txt"
    lic.write_text(CC_BY, encoding="utf-8")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    result = pipeline.import_frame_set(ctx, folder, category="ordinary_weapon_positive", license_file=lic,
                                       reviewer="Tester", source="Some Lab")
    assert result["frames"] == 4 and result["license"] == "cc_by" and result["usage_restriction"] == "none"
    cid = result["candidate_id"]
    cand = ctx.repo.get_candidate(cid)
    assert cand["state"] == m.PROCESSED and cand["platform"] == "frame_set" and cand["content_permission"] == "granted"
    frames = ctx.repo.fetchall("SELECT * FROM frames ORDER BY timestamp_ms")
    assert len(frames) == 4 and {f["sampling_mode"] for f in frames} == {"imported"}
    assert {f["verification_status"] for f in frames} == {m.UNREVIEWED}      # importing labels nothing
    assert all(ctx.layout.abs(f["image_path"]).is_file() for f in frames)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before      # originals untouched
    ev = ctx.repo.fetchone("SELECT * FROM permission_evidence")
    assert ev["evidence_type"] == "stored_license_text" and ev["created_by"] == "Tester"
    assert (ctx.layout.evidence / ev["artifact_path"]).read_text(encoding="utf-8") == CC_BY
    # The rest of the pipeline runs on it, and provenance resolves.
    pipeline.filter_frames(ctx)
    pipeline.dedup(ctx)
    pipeline.organize(ctx)
    assert ctx.repo.scalar("SELECT COUNT(*) FROM frames WHERE in_primary_selection = 1") == 4
    assert evaluate_all(ctx.repo, ctx.layout)["provenance"]["provenance_completeness"]["value"] == 1.0
    again = pipeline.import_frame_set(ctx, folder, category="ordinary_weapon_positive", license_file=lic,
                                      reviewer="Tester")
    assert again.get("already_imported") and ctx.repo.scalar("SELECT COUNT(*) FROM frames") == 4


@pytest.mark.parametrize("text", [CC_BY_ND, "All rights reserved.", "free to use, trust me"])
def test_frame_set_with_unusable_license_is_refused(ctx_factory, tmp_path, text):
    ctx = ctx_factory()
    lic = tmp_path / "LICENSE.txt"
    lic.write_text(text, encoding="utf-8")
    with pytest.raises(pipeline.PipelineError, match="does not establish"):
        pipeline.import_frame_set(ctx, frame_folder(tmp_path), category="ordinary_weapon_positive",
                                  license_file=lic, reviewer="Tester")
    assert ctx.repo.scalar("SELECT COUNT(*) FROM candidates") == 0
    assert ctx.repo.scalar("SELECT COUNT(*) FROM frames") == 0


def test_frame_set_needs_the_license_file_a_reviewer_and_frames(ctx_factory, tmp_path):
    ctx = ctx_factory()
    lic = tmp_path / "LICENSE.txt"
    lic.write_text(CC_BY, encoding="utf-8")
    folder = frame_folder(tmp_path)
    kwargs = dict(category="ordinary_weapon_positive", reviewer="Tester")
    with pytest.raises(pipeline.PipelineError, match="license text file"):
        pipeline.import_frame_set(ctx, folder, license_file=tmp_path / "missing.txt", **kwargs)
    with pytest.raises(pipeline.PipelineError, match="reviewer"):
        pipeline.import_frame_set(ctx, folder, license_file=lic, category="ordinary_weapon_positive", reviewer=" ")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(pipeline.PipelineError, match="no .jpg or .png"):
        pipeline.import_frame_set(ctx, empty, license_file=lic, **kwargs)


def test_stored_license_evidence_must_match_the_recorded_license(ctx_factory, tmp_path):
    ctx = ctx_factory()
    lic = tmp_path / "LICENSE.txt"
    lic.write_text(CC_BY, encoding="utf-8")
    cid = pipeline.import_frame_set(ctx, frame_folder(tmp_path), category="ordinary_weapon_positive",
                                    license_file=lic, reviewer="Tester")["candidate_id"]
    row = dict(ctx.repo.get_candidate(cid))
    evidence = ctx.repo.evidence_for(row)
    root = ctx.layout.evidence
    assert policy.evaluate(row, evidence, evidence_root=root).result == m.ELIGIBLE
    # The same evidence does not support a different license claim.
    assert policy.evaluate({**row, "license_normalized": "cc0"}, evidence, evidence_root=root).result == m.PENDING_REVIEW
    # A changed artifact no longer matches its recorded hash.
    (root / evidence[0]["artifact_path"]).write_text(CC_BY + " edited", encoding="utf-8")
    assert policy.evaluate(row, evidence, evidence_root=root).result == m.PENDING_REVIEW
    # It cannot unlock a platform download.
    yt = {**make_candidate("youtube", "abcdefghijk", license_normalized="cc_by"), "candidate_id": cid}
    assert policy.evaluate(yt, evidence, evidence_root=root).result == m.PENDING_REVIEW


# --- the YOLO person flag -------------------------------------------------


def test_person_flag_raises_priority_and_no_person_frames_stay(repo, layout):
    ids = build_dataset(repo, layout, {i * 10_000: textured(800 + i) for i in range(4)})
    person = [{"class": "person", "confidence": 0.9, "box": [0, 0, 5, 5]}]
    repo.add_screening(ids[1], "yolo", "v", person)
    repo.add_screening(ids[2], "yolo", "v", [])
    repo.add_screening(ids[3], "yolo", "v", [{"class": "chair", "confidence": 0.9, "box": [0, 0, 5, 5]}])
    ctx = pipeline.Context(pipeline.Config.model_validate({"storage": {"root": str(layout.root)}}), layout, repo, {})
    assert pipeline.relevance(ctx) == {"skipped_disabled": 1}                 # off unless explicitly enabled
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    exporter.export_all(repo, layout)
    lines = {json.loads(x)["frame_id"]: json.loads(x)
             for x in (layout.annotations / "frame_manifest.jsonl").read_text().splitlines()}
    assert [lines[i]["person_detected"] for i in ids] == [None, True, False, False]
    assert all(lines[i]["in_primary_selection"] for i in ids)                 # frames with no person stay
    assert {lines[i]["verification_status"] for i in ids} == {m.UNREVIEWED}   # and nothing is labeled
    assert not any(exporter.LABEL_FIELDS & set(lines[i]) for i in ids)
    export_queue(repo, layout.annotations / "review_queue.csv")
    rows = list(csv.DictReader(open(layout.annotations / "review_queue.csv", encoding="utf-8")))
    assert len(rows) == 4 and rows[0]["frame_id"] == ids[1]                   # the person frame is reviewed first
    assert int(rows[0]["priority"]) > int(rows[1]["priority"])
