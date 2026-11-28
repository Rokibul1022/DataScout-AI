"""Retry/backoff, rate limiting, video integrity checks, acquisition, interruption and recovery."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import pytest

from video_agent import models as m
from video_agent.acquisition.manager import AcquisitionManager
from video_agent.acquisition.retry import (
    FatalError, RateLimiter, RetryableError, RetryPolicy, backoff_delay, retry_call,
)
from video_agent.acquisition.validator import ValidationFailure, parse_rate, sha256_file, validate_video
from video_agent.eligibility.method_registry import POLICY_VERSION
from video_agent.ids import candidate_id

from conftest import FFMPEG, FFPROBE, make_candidate, needs_ffmpeg

# --- retry and rate limiting ----------------------------------------------


def test_backoff_grows_exponentially_and_is_capped():
    p = RetryPolicy(max_attempts=10, base_seconds=1, max_seconds=10, jitter=False)
    assert [backoff_delay(i, p) for i in range(1, 7)] == [1, 2, 4, 8, 10, 10]


def test_backoff_jitter_is_bounded_and_seeded():
    p = RetryPolicy(base_seconds=2, max_seconds=100, jitter=True)
    a = [backoff_delay(i, p, random.Random(7)) for i in range(1, 6)]
    b = [backoff_delay(i, p, random.Random(7)) for i in range(1, 6)]
    assert a == b
    for i, delay in enumerate(a, start=1):
        full = min(100, 2 * 2 ** (i - 1))
        assert full / 2 <= delay <= full


def test_retries_stop_at_the_maximum():
    calls, slept = [], []

    def fn():
        calls.append(1)
        raise RetryableError("nope")

    with pytest.raises(RetryableError):
        retry_call(fn, RetryPolicy(max_attempts=3, base_seconds=0.1, jitter=False), sleep=slept.append)
    assert len(calls) == 3 and slept == [0.1, 0.2]


def test_fatal_errors_are_not_retried():
    calls = []

    def fn():
        calls.append(1)
        raise FatalError("policy", category="policy")

    with pytest.raises(FatalError):
        retry_call(fn, RetryPolicy(max_attempts=5), sleep=lambda s: None)
    assert len(calls) == 1


def test_retry_after_overrides_a_shorter_backoff():
    slept, state = [], {"n": 0}

    def fn():
        state["n"] += 1
        if state["n"] == 1:
            raise RetryableError("429", category="rate_limit", retry_after=30)
        return "ok"

    assert retry_call(fn, RetryPolicy(base_seconds=1, jitter=False), sleep=slept.append) == "ok"
    assert slept == [30]


def test_rate_limiter_spaces_calls():
    now, slept = {"t": 0.0}, []

    def sleep(s):
        slept.append(s)
        now["t"] += s

    limiter = RateLimiter(60, clock=lambda: now["t"], sleep=sleep)  # one per second
    for _ in range(4):
        limiter.acquire()
    assert slept == [1.0, 1.0, 1.0]


# --- video integrity ------------------------------------------------------


def test_parse_rate():
    assert parse_rate("30000/1001") == pytest.approx(29.97, abs=0.01)
    assert parse_rate("25") == 25 and parse_rate("0/0") is None and parse_rate(None) is None


@needs_ffmpeg
def test_valid_video_is_described(corpus):
    info = validate_video(corpus["moving"], ffprobe=FFPROBE, ffmpeg=FFMPEG, expected_duration=8.0)
    assert (info.width, info.height) == (320, 180)
    assert info.duration_seconds == pytest.approx(8.0, abs=0.2)
    assert info.frame_rate == pytest.approx(30, abs=0.1) and info.codec
    assert info.sha256 == sha256_file(corpus["moving"]) and len(info.sha256) == 64


@needs_ffmpeg
@pytest.mark.parametrize("name", ["truncated", "not_video"])
def test_corrupt_and_incomplete_files_are_rejected(corpus, name):
    with pytest.raises(ValidationFailure):
        validate_video(corpus[name], ffprobe=FFPROBE, ffmpeg=FFMPEG)


@needs_ffmpeg
def test_missing_small_and_mismatched_files(corpus, tmp_path):
    with pytest.raises(ValidationFailure, match="does not exist"):
        validate_video(tmp_path / "nope.mp4", ffprobe=FFPROBE)
    tiny = tmp_path / "tiny.mp4"
    tiny.write_bytes(b"")
    with pytest.raises(ValidationFailure, match="too small"):
        validate_video(tiny, ffprobe=FFPROBE)
    with pytest.raises(ValidationFailure, match="size mismatch"):
        validate_video(corpus["moving"], ffprobe=FFPROBE, expected_size=5)
    with pytest.raises(ValidationFailure, match="checksum mismatch"):
        validate_video(corpus["moving"], ffprobe=FFPROBE, expected_sha1="0" * 40)
    with pytest.raises(ValidationFailure, match="incomplete"):
        validate_video(corpus["moving"], ffprobe=FFPROBE, expected_duration=60.0)


# --- acquisition manager --------------------------------------------------


class FakeBackend:
    """Stands in for a platform download. Copies a local clip, optionally failing first."""

    name = "official_direct"

    def __init__(self, source: Path, *, fail_times: int = 0, fatal: bool = False, partial_then_die: bool = False):
        self.source, self.fail_times, self.fatal = source, fail_times, fatal
        self.partial_then_die = partial_then_die
        self.calls = 0

    def fetch(self, cand, detail, dest):
        self.calls += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.partial_then_die:
            dest.write_bytes(self.source.read_bytes()[:5000])
            raise RetryableError("connection lost", category="network")
        if self.fatal:
            raise FatalError("HTTP 403: access refused", category="access")
        if self.calls <= self.fail_times:
            raise RetryableError("HTTP 503", category="server")
        shutil.copyfile(self.source, dest)


def eligible_candidate(repo, vid="item_one", **extra):
    c = make_candidate("internet_archive", vid, license_normalized="cc_by", duration_seconds=8.0, **extra)
    cid, _ = repo.upsert_candidate(c, query="q", category="cctv_weapon_positive", search_method="official_api")
    eid = repo.add_evidence({
        "candidate_id": cid, "kind": "method", "evidence_type": "platform_official_download",
        "platform": "internet_archive", "method": "official_direct", "created_by": "adapter:internet_archive",
        "detail": {"endpoint": "https://api", "response_field": "files[].name", "response_sha256": "aa",
                   "download_url": "https://dl/clip.mp4", "retrieved_at": "2026-10-13T00:00:00Z"},
    })
    repo.set_candidate_state(cid, m.ELIGIBLE, "test")
    return cid, eid


def manager(repo, layout, backend, **over):
    kwargs = dict(
        backends={"official_direct": backend}, enabled_backends={"official_direct": True},
        retry_policy=RetryPolicy(max_attempts=3, base_seconds=0.001, max_seconds=0.002),
        rate_limit_per_minute=600000, concurrency=2, max_total_bytes=1e12, min_free_bytes=0,
        min_duration=1, max_duration=3600, ffprobe=FFPROBE, ffmpeg=FFMPEG, sleep=lambda s: None,
    )
    kwargs.update(over)
    return AcquisitionManager(repo, layout, **kwargs)


@needs_ffmpeg
def test_successful_acquisition_records_everything(repo, layout, corpus):
    cid, eid = eligible_candidate(repo)
    job = repo.start_job("acquire")
    stats = manager(repo, layout, FakeBackend(corpus["moving"])).run(job)
    assert stats["downloaded"] == 1 and stats["failed"] == 0
    video = repo.get_video(cid)
    path = layout.abs(video["file_path"])
    assert path.is_file() and path.parent == layout.video_dir("cctv_weapon_positive")
    assert video["sha256"] == sha256_file(corpus["moving"]) and video["validation_status"] == "valid"
    assert (video["width"], video["height"]) == (320, 180)
    assert repo.get_candidate(cid)["state"] == m.DOWNLOADED
    decision = repo.fetchone("SELECT * FROM eligibility_decisions WHERE decision_id = ?", (video["decision_id"],))
    assert decision["result"] == "eligible" and eid in decision["evidence_ids"]
    assert decision["policy_version"] == POLICY_VERSION
    assert not list(layout.videos.rglob("*.part"))


@needs_ffmpeg
def test_valid_copy_is_never_downloaded_twice(repo, layout, corpus):
    cid, _ = eligible_candidate(repo)
    backend = FakeBackend(corpus["moving"])
    manager(repo, layout, backend).run(repo.start_job("acquire"))
    repo.conn.execute("UPDATE candidates SET state = 'eligible' WHERE candidate_id = ?", (cid,))
    stats = manager(repo, layout, backend).run(repo.start_job("acquire"))
    assert backend.calls == 1 and stats["skipped"] == 1 and stats["downloaded"] == 0
    assert repo.scalar("SELECT COUNT(*) FROM videos") == 1
    assert repo.scalar("SELECT COUNT(*) FROM job_events WHERE category = 'already_downloaded'") == 1


@needs_ffmpeg
def test_transient_failures_are_retried_and_counted(repo, layout, corpus):
    cid, _ = eligible_candidate(repo)
    backend = FakeBackend(corpus["moving"], fail_times=2)
    job = repo.start_job("acquire")
    stats = manager(repo, layout, backend).run(job)
    assert backend.calls == 3 and stats["downloaded"] == 1 and stats["retries"] == 2
    assert repo.scalar("SELECT COUNT(*) FROM job_events WHERE event = 'retry'") == 2


@needs_ffmpeg
def test_exhausted_retries_and_fatal_errors_mark_failed(repo, layout, corpus):
    a, _ = eligible_candidate(repo, "item_a")
    job = repo.start_job("acquire")
    stats = manager(repo, layout, FakeBackend(corpus["moving"], fail_times=99)).run(job)
    assert stats["failed"] == 1 and repo.get_candidate(a)["state"] == m.FAILED
    b, _ = eligible_candidate(repo, "item_b")
    fatal = FakeBackend(corpus["moving"], fatal=True)
    manager(repo, layout, fatal).run(job)
    # The first candidate failed transiently, so the second pass tries it again (attempt 2) as well as b.
    assert fatal.calls == 2 and repo.get_candidate(b)["state"] == m.FAILED
    assert repo.get_candidate(a)["state"] == m.FAILED and repo.get_candidate(a)["attempts"] == 2
    cats = {r[0] for r in repo.fetchall("SELECT category FROM job_events WHERE event = 'failure'")}
    assert cats == {"server", "access"}


@needs_ffmpeg
def test_corrupt_download_is_quarantined_not_accepted(repo, layout, corpus):
    cid, _ = eligible_candidate(repo)
    manager(repo, layout, FakeBackend(corpus["truncated"])).run(repo.start_job("acquire"))
    video = repo.get_video(cid)
    assert video["validation_status"] == "quarantined" and video["validation_reason"]
    assert layout.abs(video["file_path"]).parent == layout.video_quarantine
    assert repo.get_candidate(cid)["state"] == m.FAILED
    assert not any(layout.video_dir("cctv_weapon_positive").iterdir())


@needs_ffmpeg
def test_interrupted_download_leaves_only_a_part_file(repo, layout, corpus):
    cid, _ = eligible_candidate(repo)
    manager(repo, layout, FakeBackend(corpus["moving"], partial_then_die=True)).run(repo.start_job("acquire"))
    folder = layout.video_dir("cctv_weapon_positive")
    assert [p.suffix for p in folder.iterdir()] == [".part"]
    assert repo.get_video(cid) is None and repo.get_candidate(cid)["state"] == m.FAILED


@needs_ffmpeg
def test_restart_recovers_a_download_left_in_progress(repo, layout, corpus):
    cid, _ = eligible_candidate(repo)
    repo.set_candidate_state(cid, m.ACQUISITION_IN_PROGRESS, None)   # as a killed process leaves it
    backend = FakeBackend(corpus["moving"])
    job = repo.start_job("acquire")
    stats = manager(repo, layout, backend).run(job)
    assert stats["reset_after_interrupt"] == 1 and stats["downloaded"] == 1 and backend.calls == 1
    assert repo.get_candidate(cid)["state"] == m.DOWNLOADED
    assert repo.scalar("SELECT COUNT(*) FROM videos") == 1
    assert repo.scalar("SELECT COUNT(*) FROM job_events WHERE category = 'interrupted_download'") == 1


@needs_ffmpeg
def test_gate_is_rechecked_before_download(repo, layout, corpus):
    cid, eid = eligible_candidate(repo)
    repo.revoke_evidence(eid, "reviewer-a", "withdrawn after queuing")
    backend = FakeBackend(corpus["moving"])
    stats = manager(repo, layout, backend).run(repo.start_job("acquire"))
    assert backend.calls == 0 and stats["blocked_by_policy"] == 1
    assert repo.get_candidate(cid)["state"] == m.PENDING_REVIEW and repo.get_video(cid) is None


@needs_ffmpeg
def test_no_candidate_is_downloaded_unless_the_policy_says_eligible(repo, layout, corpus):
    """A candidate forced into the eligible state without evidence is still not downloaded."""
    c = make_candidate("youtube", "abcdefghijk", license_normalized="cc_by")
    cid, _ = repo.upsert_candidate(c, query="q", category="cctv_weapon_positive", search_method="official_api")
    repo.set_candidate_state(cid, m.ELIGIBLE, "forced")
    backend = FakeBackend(corpus["moving"])
    mgr = manager(repo, layout, backend, backends={"official_direct": backend, "ytdlp": backend},
                  enabled_backends={"official_direct": True, "ytdlp": True})
    stats = mgr.run(repo.start_job("acquire"))
    assert backend.calls == 0 and stats["blocked_by_policy"] == 1
    assert repo.get_candidate(cid)["state"] == m.PENDING_REVIEW


@needs_ffmpeg
def test_storage_cap_and_free_space_floor_stop_downloads(repo, layout, corpus):
    cid, _ = eligible_candidate(repo)
    backend = FakeBackend(corpus["moving"])
    stats = manager(repo, layout, backend, max_total_bytes=0).run(repo.start_job("acquire"))
    assert backend.calls == 0 and stats["skipped"] == 1 and repo.get_candidate(cid)["state"] == m.ELIGIBLE
    stats = manager(repo, layout, backend, min_free_bytes=10**9, free_bytes=lambda: 10**6).run(
        repo.start_job("acquire"))
    assert backend.calls == 0 and repo.get_candidate(cid)["state"] == m.ELIGIBLE
    cats = {r[0] for r in repo.fetchall("SELECT category FROM job_events WHERE event = 'skip'")}
    assert cats == {"storage_cap", "disk_free"}


@needs_ffmpeg
def test_disabled_backend_skips_without_changing_eligibility(repo, layout, corpus):
    cid, _ = eligible_candidate(repo)
    backend = FakeBackend(corpus["moving"])
    stats = manager(repo, layout, backend, enabled_backends={"official_direct": False}).run(
        repo.start_job("acquire"))
    assert backend.calls == 0 and stats["skipped"] == 1 and repo.get_candidate(cid)["state"] == m.ELIGIBLE


@needs_ffmpeg
def test_uploader_cap_limits_videos_from_one_source(repo, layout, corpus):
    for i in range(4):
        eligible_candidate(repo, f"same_{i}")                  # all four share uploader_id "chan1"
    other, _ = eligible_candidate(repo, "other_0", uploader_id="chan2")
    backend = FakeBackend(corpus["moving"])
    stats = manager(repo, layout, backend, max_per_uploader=2).run(repo.start_job("acquire"))
    assert stats["downloaded"] == 3 and stats["skipped"] == 2 and backend.calls == 3
    assert repo.get_candidate(other)["state"] == m.DOWNLOADED
    states = [r[0] for r in repo.fetchall("SELECT state FROM candidates WHERE uploader_id = 'chan1'")]
    assert sorted(states) == [m.DOWNLOADED, m.DOWNLOADED, m.ELIGIBLE, m.ELIGIBLE]
    # The cap also counts videos already held, so a second run adds none from that uploader.
    again = manager(repo, layout, backend, max_per_uploader=2).run(repo.start_job("acquire"))
    assert again["downloaded"] == 0 and backend.calls == 3
    assert repo.scalar("SELECT COUNT(*) FROM job_events WHERE category = 'uploader_cap'") == 4


def test_candidate_id_matches_video_id():
    assert candidate_id("internet_archive", "item_one") == candidate_id("internet_archive", "item_one")
