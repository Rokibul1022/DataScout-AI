"""Operator authorization in the gate, second-detector agreement, YOLO-format predictions, video removal."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from video_agent import models as m
from video_agent import pipeline
from video_agent.acquisition.backends import YtDlpBackend
from video_agent.config import Config
from video_agent.dataset import exporter
from video_agent.dedup.engine import run_dedup
from video_agent.eligibility import policy
from video_agent.evaluation.metrics import NE, evaluate_all
from video_agent.ids import candidate_id

from conftest import make_candidate, needs_ffmpeg, textured
from test_dedup import build_dataset

NOW = datetime(2026, 10, 14, tzinfo=timezone.utc)
STATEMENT = ("The operator authorized fetching YouTube videos with yt-dlp for private research only; "
             "frames are kept and nothing is redistributed.")


def yt(vid="abcdefghijk", **extra):
    c = make_candidate("youtube", vid, license_normalized="platform_standard", **extra)
    c["candidate_id"] = candidate_id("youtube", vid)
    return c


def auth(eid="auth-1", **over):
    ev = {"evidence_id": eid, "candidate_id": None, "evidence_type": "operator_authorization",
          "platform": "youtube", "method": "ytdlp", "created_by": "the operator", "kind": "both",
          "detail": {"statement": STATEMENT, "purpose": "private_research", "frames_only": True}}
    ev.update(over)
    return ev


def decide(c, evidence=()):
    return policy.evaluate(c, list(evidence), now=NOW)


# --- the gate ---------------------------------------------------------------


def test_without_the_authorization_a_youtube_video_is_still_pending():
    d = decide(yt())
    assert d.result == m.PENDING_REVIEW and d.method_permission == m.NOT_PERMITTED


def test_a_recorded_authorization_makes_it_eligible_as_permitted_by_operator_never_as_permitted():
    d = decide(yt(), [auth()])
    assert d.result == m.ELIGIBLE and d.method == "ytdlp"
    assert d.method_permission == m.PERMITTED_BY_OPERATOR != m.PERMITTED
    assert d.content_permission == m.GRANTED
    assert d.usage_restriction == "private_research_only"          # so a redistribution export excludes it
    assert any("accept that risk" in r for r in d.reasons) and d.evidence_ids == ("auth-1",)


@pytest.mark.parametrize("restriction", sorted(m.HARD_RESTRICTIONS))
def test_authorization_never_overrides_a_hard_restriction(restriction):
    assert decide(yt(restrictions=[restriction]), [auth()]).result == m.REJECTED


@pytest.mark.parametrize("change", [
    {"platform": "vimeo"},                               # another platform
    {"method": "official_direct"},                       # another method
    {"detail": {"statement": "ok", "purpose": "private_research"}},      # no real statement
    {"detail": {"statement": STATEMENT, "purpose": "redistribution"}},   # not private research
    {"method": None},
    {"created_by": "adapter:youtube"},                   # an adapter cannot grant it
    {"created_by": ""},
])
def test_an_authorization_that_does_not_fit_is_ignored(change):
    assert decide(yt(), [auth(**change)]).result == m.PENDING_REVIEW


def test_authorization_does_not_cover_other_platforms_or_a_revoked_record():
    vimeo = make_candidate("vimeo", "1234567", license_normalized="by")
    vimeo["candidate_id"] = candidate_id("vimeo", "1234567")
    assert decide(vimeo, [auth()]).result == m.PENDING_REVIEW                     # the record is for youtube
    revocation = {"evidence_id": "rev", "evidence_type": "revocation", "revokes": "auth-1",
                  "platform": "youtube", "created_by": "the operator"}
    assert decide(yt(), [auth(), revocation]).result == m.PENDING_REVIEW


def test_a_denial_still_applies_alongside_an_authorization():
    denied = {"evidence_id": "d", "candidate_id": yt()["candidate_id"], "platform": "youtube",
              "evidence_type": "content_denied", "created_by": "the operator"}
    assert decide(yt(), [auth(), denied]).result == m.REJECTED


def test_registry_and_backend_defaults_are_unchanged():
    from video_agent.eligibility.method_registry import REGISTRY

    assert REGISTRY[("youtube", "ytdlp")].status == m.NOT_PERMITTED       # the platform's position stands
    assert Config.model_validate({"storage": {"root": "x"}}).acquisition.backends["ytdlp"] is False
    with pytest.raises(ValueError):
        YtDlpBackend({"cookiefile": "x.txt"})                              # still no cookies
    assert YtDlpBackend(max_bytes=5_000_000).options["max_filesize"] == 5_000_000
    assert YtDlpBackend().options["format"].startswith("bv*")              # video only, no audio stream


def test_recording_an_authorization_is_validated_and_idempotent(ctx_factory):
    ctx = ctx_factory()
    kw = dict(platform="youtube", method="ytdlp", reviewer="The Operator", statement=STATEMENT)
    first = pipeline.record_operator_authorization(ctx, **kw)
    assert pipeline.record_operator_authorization(ctx, **kw) == first
    assert ctx.repo.scalar("SELECT COUNT(*) FROM permission_evidence WHERE evidence_type='operator_authorization'") == 1
    for bad in ({"reviewer": " "}, {"statement": "yes"}, {"method": "official_direct"}, {"platform": "wikimedia"}):
        with pytest.raises(pipeline.PipelineError):
            pipeline.record_operator_authorization(ctx, **{**kw, **bad})
    # It makes a stored YouTube candidate eligible after re-evaluation, with private-research usage.
    cid, _ = ctx.repo.upsert_candidate(make_candidate("youtube", "abcdefghijk", license_normalized="platform_standard"),
                                       query="q", category="cctv_weapon_positive", search_method="official_api")
    assert pipeline.eligibility(ctx)[m.ELIGIBLE] == 1
    row = ctx.repo.get_candidate(cid)
    assert row["state"] == m.ELIGIBLE and row["method_permission"] == m.PERMITTED_BY_OPERATOR
    assert row["usage_restriction"] == "private_research_only"


def test_frames_from_an_authorized_fetch_are_excluded_from_a_redistribution_export(repo, layout):
    ids = build_dataset(repo, layout, {0: textured(1500), 10_000: textured(1501)}, vid="abcdefghijk")
    repo.conn.execute("UPDATE candidates SET usage_restriction='private_research_only', "
                      "content_permission='granted', method_permission='permitted_by_operator'")
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    assert exporter.export_all(repo, layout, purpose="private_research")["frame_manifest"] == 2
    red = exporter.export_all(repo, layout, purpose="redistribution")
    assert red["frame_manifest"] == 0 and red["excluded"] == 2 and len(ids) == 2


# --- the yt-dlp backend finds the file yt-dlp actually wrote -----------------


def test_ytdlp_backend_moves_whatever_file_yt_dlp_wrote_to_the_expected_path(tmp_path, monkeypatch):
    """Regression: yt-dlp dropped ".part" and chose its own extension, so the file was never found."""
    import sys
    import types

    captured = {}

    class FakeYDL:
        def __init__(self, options):
            captured["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            from pathlib import Path as P

            template = captured["options"]["outtmpl"]
            assert "%(ext)s" in template                       # yt-dlp is asked for a template, not a fixed name
            out = P(template.replace("%(ext)s", "webm"))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"video bytes")
            return {"requested_downloads": [{"filepath": str(out)}]}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    dest = tmp_path / "videos" / "abc123.mp4.part"
    YtDlpBackend().fetch({"url": "https://www.youtube.com/watch?v=abcdefghijk"}, {}, dest)
    assert dest.read_bytes() == b"video bytes"
    assert not (tmp_path / "videos" / ".ytdlp" / "abc123").exists()              # scratch is cleaned up
    for forbidden in ("cookiefile", "username", "password", "proxy"):
        assert forbidden not in captured["options"]


def test_a_transient_failure_is_retried_but_a_restricted_video_is_not(repo, layout):
    from video_agent.acquisition.manager import AcquisitionManager
    from video_agent.acquisition.retry import RetryPolicy
    from conftest import FFMPEG, FFPROBE

    def fail(vid, reason, attempts):
        cid, _ = repo.upsert_candidate(make_candidate("youtube", vid, license_normalized="platform_standard"),
                                       query="q", category="cctv_weapon_positive", search_method="official_api")
        repo.set_candidate_state(cid, m.ELIGIBLE, "x")
        repo.set_candidate_state(cid, m.ACQUISITION_IN_PROGRESS, None)
        repo.set_candidate_state(cid, m.FAILED, reason)
        repo.update_candidate(cid, attempts=attempts)
        return cid

    transient = fail("transient0001", "file does not exist", 1)
    restricted = fail("restricted001", "the video is restricted", 1)
    exhausted = fail("exhausted0001", "file does not exist", 3)
    mgr = AcquisitionManager(repo, layout, backends={}, enabled_backends={}, retry_policy=RetryPolicy(),
                             rate_limit_per_minute=600, concurrency=1, max_total_bytes=1e12, min_free_bytes=0,
                             min_duration=1, max_duration=3600, ffprobe=FFPROBE or "ffprobe", ffmpeg=FFMPEG,
                             sleep=lambda s: None)
    stats = mgr.run(repo.start_job("acquire"))
    assert stats["retried_after_failure"] == 1
    assert repo.get_candidate(restricted)["state"] == m.FAILED and repo.get_candidate(exhausted)["state"] == m.FAILED
    assert repo.get_candidate(transient)["state"] != m.FAILED          # back in the queue (then blocked: no backend)


# --- source video removal ---------------------------------------------------


@needs_ffmpeg
def test_source_video_can_be_removed_after_extraction_and_provenance_still_resolves(ctx_factory, corpus):
    ctx = ctx_factory(acquisition={"retain_source_videos": False})
    cid = pipeline.import_local(ctx, corpus["moving"], category="cctv_weapon_positive", evidence_type="own_content",
                                reviewer="tester", declaration="generated locally with ffmpeg")
    pipeline.eligibility(ctx)
    pipeline.acquire(ctx)
    video = ctx.repo.get_video(cid)
    path = ctx.layout.abs(video["file_path"])
    assert path.is_file()
    pipeline.extract(ctx)
    video = ctx.repo.get_video(cid)
    assert not path.exists() and video["source_deleted_at"] and video["sha256"]       # removed, and recorded
    assert ctx.repo.scalar("SELECT COUNT(*) FROM frames WHERE video_id = ?", (cid,)) == 8
    pipeline.filter_frames(ctx)
    pipeline.dedup(ctx)
    pipeline.organize(ctx)
    ev = evaluate_all(ctx.repo, ctx.layout)
    assert ev["provenance"]["provenance_completeness"]["value"] == 1.0
    assert "source_video_file" not in ev["provenance"]["missing_links"]
    assert pipeline.extract(ctx)["frames"] == 0                                         # nothing is redone


@needs_ffmpeg
def test_source_video_is_kept_by_default(ctx_factory, corpus):
    ctx = ctx_factory()
    cid = pipeline.import_local(ctx, corpus["moving"], category="cctv_weapon_positive", evidence_type="own_content",
                                reviewer="tester", declaration="generated locally with ffmpeg")
    pipeline.eligibility(ctx)
    pipeline.acquire(ctx)
    pipeline.extract(ctx)
    assert ctx.layout.abs(ctx.repo.get_video(cid)["file_path"]).is_file()
    assert ctx.repo.get_video(cid)["source_deleted_at"] is None


# --- second detector and YOLO-format predictions ----------------------------


def box(name, conf, xyxy):
    return {"class": name, "confidence": conf, "box": list(xyxy)}


class Fake:
    def __init__(self, name, by_frame):
        self.name, self.version, self.by_frame = name, "v1", by_frame

    def screen(self, paths):
        return [self.by_frame.get(Path(p).stem, []) for p in paths]


from pathlib import Path  # noqa: E402


def test_second_opinion_reports_agreement_and_is_not_confused_with_primary(repo, layout):
    ids = build_dataset(repo, layout, {i * 10_000: textured(1600 + i) for i in range(3)})
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    repo.add_screening(ids[0], "gdd", "v", [box("gun", 0.9, (10, 10, 100, 60)), box("person", 0.9, (0, 0, 200, 300))])
    repo.add_screening(ids[1], "gdd", "v", [box("gun", 0.8, (50, 50, 120, 100))])
    repo.add_screening(ids[2], "gdd", "v", [])
    ctx = pipeline.Context(Config.model_validate({"storage": {"root": str(layout.root)}}), layout, repo, {})
    assert pipeline.second_opinion(ctx) == {"skipped_not_configured": 1}
    second = Fake("oiv7", {
        ids[0]: [box("Rifle", 0.5, (12, 12, 98, 58)), box("Man", 0.6, (0, 0, 190, 290))],   # agrees on both
        ids[1]: [box("Handgun", 0.4, (300, 300, 340, 340))],                               # elsewhere: disagrees
    })
    assert pipeline.second_opinion(ctx, screener=second) == {"checked": 3}
    assert pipeline.second_opinion(ctx, screener=second) == {"checked": 0}            # not repeated
    so = evaluate_all(repo, layout)["second_opinion"]
    cat = so["categories"]["cctv_weapon_positive"]
    assert cat["frames_checked"] == 3 and so["second_model"] == "oiv7"
    assert cat["gun_boxes_corroborated"]["numerator"] == 1 and cat["gun_boxes_corroborated"]["denominator"] == 2
    assert cat["person_boxes_corroborated"]["value"] == 1.0
    assert "formula" in cat["gun_boxes_corroborated"]
    # The primary detections are untouched by the second opinion.
    assert repo.scalar("SELECT COUNT(*) FROM screening_results") == 3
    assert evaluate_all(repo, layout)["screening"]["frames_screened"] == 3


def test_second_opinion_is_not_evaluated_when_it_was_not_run(repo, layout):
    build_dataset(repo, layout, {0: textured(1700)})
    assert evaluate_all(repo, layout)["second_opinion"]["status"] == NE


def test_yolo_format_predictions_are_written_normalised_with_classes_and_a_warning(repo, layout):
    ids = build_dataset(repo, layout, {0: textured(1800), 10_000: textured(1801)})
    repo.conn.execute("UPDATE frames SET width = 640, height = 360")
    repo.add_screening(ids[0], "gdd", "v", [box("gun", 0.91, (64, 36, 192, 108)), box("person", 0.77, (0, 0, 320, 360))])
    repo.add_screening(ids[1], "gdd", "v", [])
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    summary = exporter.export_all(repo, layout)
    folder = layout.selections / "predictions_yolo"
    assert summary["predictions_yolo"] == 2
    assert (folder / "classes.txt").read_text().split() == ["person", "gun"]
    readme = (folder / "README.txt").read_text()
    assert "PREDICTED" in readme and "not annotations" in readme and "reviewed" in readme
    files = sorted(p for p in folder.rglob("*.txt") if p.name not in ("classes.txt", "README.txt"))
    assert len(files) == 2
    first = next(p for p in files if p.stem == ids[0])
    lines = [x.split() for x in first.read_text().splitlines()]
    gun = next(x for x in lines if x[0] == "1")
    assert [float(v) for v in gun[1:]] == pytest.approx([0.2, 0.2, 0.2, 0.2, 0.91])     # cx, cy, w, h, conf
    assert next(p for p in files if p.stem == ids[1]).read_text() == ""                  # a frame with no boxes
    manifest = [json.loads(x) for x in (layout.annotations / "frame_manifest.jsonl").read_text().splitlines()]
    assert {x["verification_status"] for x in manifest} == {m.UNREVIEWED}                # still nothing verified


def test_the_benchmark_travels_with_the_dataset_report(ctx_factory, tmp_path):
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps({
        "benchmark": "YouTube-GDD", "split": "test", "images": 491, "date": "2026-10-14T00:00:00Z",
        "model": {"file": "best.pt"}, "note": "scored against human-verified labels",
        "classes": {"gun": {"ground_truth_boxes": 868, "ap50": 0.8, "ap50_95": 0.5,
                            "at_operating_confidence": {"confidence": 0.25, "precision": 0.9, "recall": 0.8},
                            "recall_by_size": {"small": {"ground_truth": 67, "recall": 0.5}}},
                    "person": {"ground_truth_boxes": 386, "ap50": 0.9, "ap50_95": 0.7,
                               "at_operating_confidence": {"confidence": 0.25, "precision": 0.95, "recall": 0.85}}},
        "gun_image_level": {"recall": 0.9}}), encoding="utf-8")
    ctx = ctx_factory(screening={"benchmark_report": str(bench)})
    ev = pipeline.evaluate(ctx)
    assert ev["detector_benchmark"]["gun"]["ap50"] == 0.8 and ev["detector_benchmark"]["images"] == 491
    assert (ctx.layout.reports / "detector_benchmark.json").is_file()
    summary = (ctx.layout.reports / "summary.md").read_text(encoding="utf-8")
    assert "Detector accuracy" in summary and "best.pt" in summary and "human-verified" in summary
    (ctx.layout.reports / "detector_benchmark.json").unlink()      # same dataset folder, benchmark not attached
    bare = ctx_factory()
    assert pipeline.evaluate(bare)["detector_benchmark"]["status"] == NE


def test_ytdlp_clip_is_cut_by_our_own_ffmpeg_and_decodes_cleanly(tmp_path, monkeypatch, corpus):
    """Regression: yt-dlp's own section download produced clips that did not decode, and an ffmpeg crash."""
    import subprocess
    import sys
    import types

    from conftest import FFMPEG, FFPROBE

    if not (FFMPEG and FFPROBE):
        pytest.skip("ffmpeg not installed")
    source = next(iter(corpus.values()))

    class FakeYDL:
        def __init__(self, options):
            assert "download_ranges" not in options             # yt-dlp is not asked to cut sections
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            assert download is False                            # only the stream address is resolved
            return {"url": str(source), "http_headers": {"User-Agent": "x", "Cookie": "must-not-pass"},
                    "duration": 60}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    dest = tmp_path / "videos" / "abc123.mp4.part"
    backend = YtDlpBackend(clip_seconds=2, max_height=480, ffmpeg=FFMPEG)
    assert backend.clipped
    backend.fetch({"url": "https://www.youtube.com/watch?v=abcdefghijk", "duration_seconds": 60}, {}, dest)
    assert dest.is_file() and dest.stat().st_size > 0
    # the whole file decodes without a single error
    run = subprocess.run([FFMPEG, "-v", "error", "-i", str(dest), "-f", "null", "-"], capture_output=True, text=True)
    assert run.returncode == 0 and run.stderr.strip() == ""
    assert not (tmp_path / "videos" / ".ytdlp" / "abc123").exists()


def test_ytdlp_clip_failure_is_reported_not_raised_as_a_crash(tmp_path, monkeypatch):
    import sys
    import types

    from video_agent.acquisition.retry import RetryableError

    class FakeYDL:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            return {"url": str(tmp_path / "missing.mp4")}

    from conftest import FFMPEG

    if not FFMPEG:
        pytest.skip("ffmpeg not installed")
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    with pytest.raises(RetryableError, match="could not cut the clip"):
        YtDlpBackend(clip_seconds=2, ffmpeg=FFMPEG).fetch(
            {"url": "https://www.youtube.com/watch?v=abcdefghijk"}, {}, tmp_path / "v" / "x.mp4.part")
