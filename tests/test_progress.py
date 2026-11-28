"""Live progress: what the page shows while a run is working."""

from __future__ import annotations

import sys
import types

import httpx
import pytest

from video_agent import pipeline
from video_agent.acquisition.backends import DirectBackend, YtDlpBackend
from video_agent.discovery.base import ok_result
from video_agent.webapp import Job

from conftest import FFMPEG, FFPROBE, make_candidate


class Recorder:
    def __init__(self):
        self.events = []

    def __call__(self, **kw):
        self.events.append(kw)

    @property
    def logs(self):
        return [e["log"] for e in self.events if "log" in e]

    @property
    def subs(self):
        return [e for e in self.events if e.get("sub")]


def test_search_reports_each_platform_query_and_the_titles_it_found(ctx_factory):
    class Fake:
        search_method = "official_api"
        categories = None

        def __init__(self, name):
            self.name = name

        def search(self, query, category, limit):
            cands = [make_candidate("youtube", f"{self.name[:1]}vid{i:07d}"[:11].ljust(11, "x"),
                                    title=f"Title {i} for {query}") for i in range(7)]
            return ok_result(cands)

    ctx = ctx_factory()
    ctx.cfg.queries = {"cctv_weapon_positive": ["CCTV footage gunman", "doorbell camera man with gun"]}
    rec = Recorder()
    ctx.reporter = rec
    pipeline.discover(ctx, adapters={"youtube": Fake("youtube")})
    logs = "\n".join(rec.logs)
    assert "=== Searching youtube: 2 queries ===" in logs
    assert "youtube | CCTV footage gunman -> 7 results" in logs
    assert "- Title 0 for CCTV footage gunman" in logs and "Title 5" not in logs      # first five titles only
    assert [(s["done"], s["total"]) for s in rec.subs] == [(1, 2), (2, 2)]
    assert rec.subs[0]["sub"] == "Searching platforms" and rec.subs[0]["item"] == "youtube: CCTV footage gunman"


def test_a_reporter_that_fails_never_breaks_the_run(ctx_factory):
    def broken(**kw):
        raise RuntimeError("the page went away")

    ctx = ctx_factory()
    ctx.reporter = broken
    ctx.report(sub="x", done=1, total=2)            # must not raise
    ctx.cfg.queries = {}
    assert pipeline.discover(ctx, adapters={})["queries_run"] == 0


def test_direct_download_reports_a_rising_fraction():
    body = b"x" * 400_000

    def handler(request):
        return httpx.Response(200, content=body, headers={"Content-Length": str(len(body))})

    seen = []
    backend = DirectBackend(lambda: httpx.Client(transport=httpx.MockTransport(handler)), max_bytes=10 ** 9)
    import tempfile
    from pathlib import Path

    dest = Path(tempfile.mkdtemp()) / "v.mp4.part"
    backend.fetch({}, {"download_url": "https://example.test/v.mp4"}, dest, progress=seen.append)
    assert seen and seen == sorted(seen) and 0 < seen[0] <= 1 and abs(seen[-1] - 1.0) < 1e-9
    assert dest.stat().st_size == len(body)


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg not installed")
def test_clip_cut_reports_progress_from_ffmpeg(tmp_path, monkeypatch, corpus):
    source = next(iter(corpus.values()))

    class FakeYDL:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            return {"url": str(source), "duration": 60}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    seen = []
    backend = YtDlpBackend(clip_seconds=2, max_height=480, ffmpeg=FFMPEG)
    dest = tmp_path / "v" / "abc.mp4.part"
    backend.fetch({"url": "https://www.youtube.com/watch?v=abcdefghijk", "duration_seconds": 60}, {}, dest,
                  progress=seen.append)
    assert dest.is_file() and seen and all(0 <= f <= 1 for f in seen)


def test_job_snapshot_carries_the_sub_progress_the_stage_list_and_a_bounded_log():
    job = Job()
    job.stage_labels = ["Searching platforms", "Ranking candidates"]
    job.update(sub="Downloading videos", done=3, total=12, item="Armed robbery clip 45%", log="queued | a")
    snap = job.snapshot()
    assert snap["sub"] == {"label": "Downloading videos", "done": 3, "total": 12, "item": "Armed robbery clip 45%"}
    assert snap["stages"] == ["Searching platforms", "Ranking candidates"] and snap["log"] == ["queued | a"]
    job.reset_sub()
    assert job.snapshot()["sub"]["label"] == ""
    for i in range(3200):
        job.update(log=f"line {i}")
    assert len(job.log) <= 3000 and job.log[-1] == "line 3199"          # old lines are dropped, new kept
    assert len(job.snapshot()["log"]) == 300


def test_secrets_are_redacted_in_progress_lines():
    from video_agent.logging_utils import register_secret

    register_secret("sekret-token-value-123")
    job = Job()
    job.update(item="calling with sekret-token-value-123", log="url=?key=sekret-token-value-123")
    snap = job.snapshot()
    assert "sekret-token-value-123" not in snap["sub"]["item"] and "sekret-token-value-123" not in snap["log"][0]


# --- speed: platforms in parallel, learned yield, instance fail-fast, advisory sizes -------------------------


def test_platforms_search_at_the_same_time(ctx_factory):
    import threading
    import time

    barrier = threading.Barrier(3, timeout=5)

    class Waits:
        search_method = "official_api"
        categories = None

        def __init__(self, name):
            self.name = name

        def search(self, query, category, limit):
            barrier.wait()                      # all three must be inside search() at once, or this times out
            return ok_result([])

    ctx = ctx_factory()
    ctx.cfg.queries = {"cctv_weapon_positive": ["CCTV gunman"]}
    started = time.time()
    stats = pipeline.discover(ctx, adapters={n: Waits(n) for n in ("a", "b", "c")})
    assert stats["queries_run"] == 3 and time.time() - started < 5


def test_a_query_that_earlier_runs_showed_to_be_worthless_is_skipped_but_a_good_one_is_not(ctx_factory):
    from video_agent.discovery.query_yield import QueryYield, count_matches

    ctx = ctx_factory()
    path = pipeline.api_cache_dir(ctx) / "query_yield.json"
    store = QueryYield(path)
    store.record("youtube", "cctv_weapon_positive", "junk query", 50, 1)        # 2% fit
    store.record("youtube", "cctv_weapon_positive", "good query", 50, 20)       # 40% fit
    store.record("youtube", "cctv_weapon_positive", "few results", 5, 0)        # too few to judge
    store.save()

    calls = []

    class Fake:
        name = "youtube"
        search_method = "official_api"
        categories = None

        def search(self, query, category, limit):
            calls.append(query)
            return ok_result([make_candidate("youtube", "a" * 11, title="CCTV footage gunman robbery")])

    ctx.cfg.queries = {"cctv_weapon_positive": ["junk query", "good query", "few results", "new query"]}
    stats = pipeline.discover(ctx, adapters={"youtube": Fake()})
    assert calls == ["good query", "few results", "new query"] and stats["skipped_low_yield"] == 1
    assert count_matches("cctv_weapon_positive", [make_candidate(title="CCTV footage gunman robbery"),
                                                  make_candidate(title="Movie trailer")]) == (2, 1)
    reloaded = QueryYield(path)
    assert reloaded.verdict("youtube", "cctv_weapon_positive", "junk query")[0] is True
    assert reloaded.verdict("youtube", "cctv_weapon_positive", "new query")[0] is False


def test_a_slow_peertube_instance_is_tried_once_and_not_asked_again():
    from video_agent.discovery.peertube import PeerTubeAdapter

    uuid = "0123456789abcdef0123456789abcdef"
    other = "fedcba9876543210fedcba9876543210"
    hit = lambda u, name: {"uuid": u, "name": name, "url": f"https://dead.example.org/w/{u}", "duration": 30,
                          "licence": {"id": 1, "label": "Attribution"}, "tags": ["cctv"], "description": "camera"}
    calls = []

    def handler(request):
        if request.url.host == "sepiasearch.org":
            return httpx.Response(200, json={"total": 2, "data": [hit(uuid, "CCTV footage a"), hit(other, "CCTV footage b")]})
        calls.append(request.url.path)
        return httpx.Response(503)              # the instance is down

    from video_agent.acquisition.retry import RetryPolicy
    from test_discovery import client_for

    adapter = PeerTubeAdapter(client_for(handler), policy=RetryPolicy(max_attempts=4, base_seconds=0.01,
                              max_seconds=0.02, jitter=False), sleep=lambda s: None, pause_seconds=0, workers=1)
    res = adapter.search("cctv", "cctv_hard_negative", 10)
    assert res.status == "ok" and len(calls) == 1       # one attempt, and the second hit on that host is not asked
    assert res.retries == 0


def test_pixabay_size_is_advisory_within_two_percent_but_a_truncated_file_still_fails(tmp_path):
    from conftest import FFMPEG, FFPROBE
    from video_agent.acquisition.validator import ValidationFailure, validate_video

    if not (FFMPEG and FFPROBE):
        pytest.skip("ffmpeg not installed")
    import subprocess

    clip = tmp_path / "c.mp4"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=25:duration=3", "-pix_fmt", "yuv420p", str(clip)], check=True)
    size = clip.stat().st_size
    kw = dict(ffprobe=FFPROBE, ffmpeg=FFMPEG)
    off = size + max(1, size // 100)                                                  # 1% off
    validate_video(clip, expected_size=off, size_tolerance=0.02, **kw)             # accepted
    with pytest.raises(ValidationFailure, match="size mismatch"):
        validate_video(clip, expected_size=off, **kw)                                  # strict by default
    with pytest.raises(ValidationFailure, match="size mismatch"):
        validate_video(clip, expected_size=int(size * 1.5), size_tolerance=0.02, **kw)   # a real shortfall


def test_the_form_passes_the_search_settings_the_page_has_no_field_for():
    import tempfile
    from pathlib import Path

    from video_agent.config import load_config
    from video_agent.webapp import App

    app = App(Path(tempfile.mkdtemp()), Path("config/default.yaml"), None)
    _n, cfg = app.build_config({"name": "x", "platforms": ["youtube"],
                                "categories": {"cctv_weapon_positive": {"enabled": True, "videos": 3, "queries": "q"}}})
    base = load_config("config/default.yaml")
    assert cfg["search"]["youtube_exclude_terms"] == list(base.search.youtube_exclude_terms) != []
    assert cfg["search"]["bilibili_ytdlp_search"] == base.search.bilibili_ytdlp_search
    assert cfg["search"]["skip_low_yield_queries"] is True
