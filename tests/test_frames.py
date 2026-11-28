"""Frame extraction, timestamp preservation, corrupt image handling and quality filter thresholds."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from video_agent import models as m
from video_agent.frames.extractor import FrameExtractor, pick_motion_indices, scale_filter
from video_agent.frames.quality import (
    check_blur, check_contrast, check_exposure, check_resolution, combine, evaluate_frame,
)

from conftest import FFMPEG, needs_ffmpeg, textured, write_image

THRESHOLDS = dict(blur_min=20, brightness_min=10, brightness_max=245, contrast_min=8, min_height=144)


def extractor(**kw) -> FrameExtractor:
    return FrameExtractor(FFMPEG, **kw)


# --- extraction -----------------------------------------------------------


@needs_ffmpeg
def test_fixed_sampling_count_and_timestamps(corpus, tmp_path):
    res = extractor().extract_fixed(corpus["moving"], tmp_path / "o", interval=1.0, start=0, duration=None, limit=100)
    assert res.error is None
    stamps = [ts for ts, _ in res.frames]
    assert len(stamps) == 8
    for i, ts in enumerate(stamps):
        assert abs(ts - i * 1000) <= 40          # within one source frame of each whole second
    assert all(p.is_file() and p.stat().st_size > 0 for _, p in res.frames)


@needs_ffmpeg
def test_extraction_is_deterministic(corpus, tmp_path):
    a = extractor().extract_fixed(corpus["moving"], tmp_path / "a", interval=1.0, start=0, duration=None, limit=100)
    b = extractor().extract_fixed(corpus["moving"], tmp_path / "b", interval=1.0, start=0, duration=None, limit=100)
    assert [ts for ts, _ in a.frames] == [ts for ts, _ in b.frames]
    assert [p.read_bytes() for _, p in a.frames] == [p.read_bytes() for _, p in b.frames]


@needs_ffmpeg
def test_segments_join_without_gaps_or_duplicates(corpus, tmp_path):
    whole = extractor().extract_fixed(corpus["moving"], tmp_path / "w", interval=1.0, start=0, duration=None,
                                      limit=100)
    stamps = []
    for start in (0, 3, 6):
        seg = extractor().extract_fixed(corpus["moving"], tmp_path / f"s{start}", interval=1.0, start=start,
                                        duration=3, limit=100)
        stamps += [ts for ts, _ in seg.frames]
    assert stamps == [ts for ts, _ in whole.frames]


@needs_ffmpeg
def test_variable_frame_rate_timestamps_are_presentation_times(corpus, tmp_path):
    res = extractor().extract_fixed(corpus["vfr"], tmp_path / "o", interval=0.5, start=0, duration=None, limit=100)
    stamps = [ts for ts, _ in res.frames]
    assert len(stamps) >= 6 and stamps == sorted(set(stamps))
    # Source keeps frames 0-3 of every 10: frames exist only in the first 133 ms of each third of a second.
    for ts in stamps:
        assert (ts % 333) <= 140 or (ts % 333) >= 330


@needs_ffmpeg
def test_frame_limit_is_respected(corpus, tmp_path):
    res = extractor().extract_fixed(corpus["moving"], tmp_path / "o", interval=1.0, start=0, duration=None, limit=3)
    assert len(res.frames) == 3


@needs_ffmpeg
def test_output_is_downscaled_but_never_upscaled(corpus, tmp_path):
    small = extractor(max_side=1280).extract_fixed(corpus["lowres"], tmp_path / "a", interval=1.0, start=0,
                                                   duration=None, limit=2)
    with Image.open(small.frames[0][1]) as img:
        assert img.size == (176, 144)
    shrunk = extractor(max_side=160).extract_fixed(corpus["moving"], tmp_path / "b", interval=1.0, start=0,
                                                   duration=None, limit=2)
    with Image.open(shrunk.frames[0][1]) as img:
        assert img.size == (160, 90)
    assert scale_filter(None) is None


@needs_ffmpeg
def test_png_output(corpus, tmp_path):
    res = extractor(image_format="png").extract_fixed(corpus["moving"], tmp_path / "o", interval=2.0, start=0,
                                                      duration=None, limit=10)
    assert len(res.frames) == 4 and all(p.suffix == ".png" for _, p in res.frames)


@needs_ffmpeg
def test_scene_sampling_finds_the_cuts(corpus, tmp_path):
    res = extractor().extract_scene(corpus["scenes"], tmp_path / "o", threshold=0.1, limit=100)
    stamps = [ts for ts, _ in res.frames]
    assert stamps[0] <= 40
    for cut in (4000, 6000):                      # negate at 4 s and hflip at 6 s are hard cuts
        assert any(abs(ts - cut) <= 80 for ts in stamps), stamps
    assert len(stamps) < 30


@needs_ffmpeg
def test_motion_sampling_takes_fewer_frames_from_a_static_video(corpus, tmp_path):
    kw = dict(threshold=1.0, analysis_fps=4, min_gap_seconds=0.5, limit=100)
    static = extractor().extract_motion(corpus["static"], tmp_path / "s", **kw)
    moving = extractor().extract_motion(corpus["moving"], tmp_path / "m", **kw)
    assert len(static.frames) == 1
    assert len(moving.frames) > 3


def test_motion_index_selection():
    diffs = np.array([0, 9, 9, 9, 0, 0, 9, 0])
    assert pick_motion_indices(diffs, threshold=4, analysis_fps=4, min_gap_seconds=0.5, limit=10) == [0, 2, 4, 7]
    assert pick_motion_indices(np.zeros(10), threshold=4, analysis_fps=4, min_gap_seconds=0.5, limit=10) == [0]
    assert len(pick_motion_indices(np.full(50, 9.0), threshold=4, analysis_fps=4, min_gap_seconds=0.25, limit=5)) == 5


@needs_ffmpeg
def test_partially_readable_video_yields_frames_and_a_reason(corpus, tmp_path):
    res = extractor().extract_fixed(corpus["truncated"], tmp_path / "o", interval=1.0, start=0, duration=None,
                                    limit=100)
    assert 1 <= len(res.frames) < 8
    assert res.error


@needs_ffmpeg
def test_unreadable_video_yields_no_frames_and_a_reason(corpus, tmp_path):
    res = extractor().extract_fixed(corpus["not_video"], tmp_path / "o", interval=1.0, start=0, duration=None,
                                    limit=100)
    assert res.frames == [] and res.error


# --- quality filters ------------------------------------------------------


def test_sharp_well_exposed_image_is_accepted(tmp_path):
    fq = evaluate_frame(write_image(tmp_path / "a.png", textured(1)), **THRESHOLDS)
    assert fq.outcome == m.Q_ACCEPTED
    assert {r.filter_name for r in fq.results} == {"integrity", "blur", "exposure", "contrast", "graphic", "resolution"}
    assert all(r.reason for r in fq.results)
    assert (fq.width, fq.height) == (640, 360) and len(fq.phash) == 16
    assert set(fq.metrics) == {"blur", "brightness", "contrast"}


def test_blur_threshold_sides():
    sharp = np.asarray(Image.fromarray(textured(2)).convert("L"))
    blurred = np.asarray(Image.fromarray(textured(2)).convert("L").resize((40, 22)).resize((640, 360)))
    assert check_blur(sharp, 20).decision == m.Q_ACCEPTED
    assert check_blur(blurred, 2000).decision == m.Q_REJECTED
    value = check_blur(sharp, 0).metric
    assert check_blur(sharp, value + 1).decision == m.Q_REJECTED
    assert check_blur(sharp, value - 1).decision == m.Q_ACCEPTED


def test_blur_threshold_differs_by_footage_group(tmp_path):
    soft = Image.fromarray(textured(3)).resize((160, 90)).resize((640, 360), Image.BILINEAR)
    path = tmp_path / "soft.png"
    soft.save(path)
    value = evaluate_frame(path, **THRESHOLDS).metrics["blur"]
    cctv = evaluate_frame(path, **{**THRESHOLDS, "blur_min": value / 2})
    ordinary = evaluate_frame(path, **{**THRESHOLDS, "blur_min": value * 2})
    assert cctv.outcome == m.Q_ACCEPTED and ordinary.outcome == m.Q_REJECTED


def test_default_thresholds_keep_a_sharp_low_detail_frame(tmp_path):
    """Regression: a plain background with one softly edged subject scores low on Laplacian variance.

    With the old ordinary-video threshold of 60, frames like this, including a person holding a
    rifle in front of a studio backdrop (scores 12 to 18), were all rejected.
    """
    from PIL import ImageFilter

    from video_agent.config import QualityConfig

    cfg = QualityConfig()
    img = np.full((360, 640, 3), 235, np.uint8)
    img[80:300, 250:390] = (60, 70, 65)                  # a subject on a plain backdrop
    soft = Image.fromarray(img).filter(ImageFilter.GaussianBlur(1))   # measured at about 11
    path = tmp_path / "studio.png"
    soft.save(path)
    fq = evaluate_frame(path, blur_min=cfg.blur_min["ordinary_video"], brightness_min=10, brightness_max=245,
                        contrast_min=cfg.contrast_min, min_height=cfg.min_height["ordinary_video"])
    assert 5 <= fq.metrics["blur"] < 60                   # the old threshold would have rejected it
    assert fq.outcome == m.Q_ACCEPTED
    black = np.zeros((360, 640, 3), np.uint8)             # an empty frame is still rejected
    fq = evaluate_frame(write_image(tmp_path / "black.png", black), blur_min=cfg.blur_min["ordinary_video"],
                        brightness_min=10, brightness_max=245, contrast_min=8, min_height=240)
    assert fq.outcome != m.Q_ACCEPTED


def test_dark_frames_are_flagged_and_kept(tmp_path):
    dark = (textured(4) * 0.03).astype(np.uint8)
    gray = np.asarray(Image.fromarray(dark).convert("L"))
    result = check_exposure(gray, 10, 245)
    assert result.decision == m.Q_FLAGGED and "night" in result.reason
    assert combine([result]) == m.Q_ACCEPTED


def test_overexposed_and_low_contrast(tmp_path):
    assert check_exposure(np.full((90, 160), 252, np.uint8), 10, 245).decision == m.Q_REJECTED
    assert check_exposure(np.full((90, 160), 128, np.uint8), 10, 245).decision == m.Q_ACCEPTED
    flat = check_contrast(np.full((90, 160), 128, np.uint8), 8)
    assert flat.decision == m.Q_QUARANTINE          # uncertain, so quarantined and not deleted
    fq = evaluate_frame(write_image(tmp_path / "flat.png", np.full((360, 640, 3), 128, np.uint8)), **THRESHOLDS)
    assert fq.outcome in (m.Q_QUARANTINE, m.Q_REJECTED)


def test_resolution_policy_keeps_low_res_cctv():
    assert check_resolution(176, 144, 144).decision == m.Q_ACCEPTED
    assert check_resolution(176, 144, 240).decision == m.Q_REJECTED
    assert check_resolution(1920, 1080, 240).decision == m.Q_ACCEPTED


@pytest.mark.parametrize("kind", ["missing", "empty", "garbage", "truncated"])
def test_corrupt_images_are_quarantined_with_a_reason(tmp_path, kind):
    path = tmp_path / "bad.jpg"
    if kind == "empty":
        path.write_bytes(b"")
    elif kind == "garbage":
        path.write_bytes(b"\xff\xd8\xff" + bytes(range(256)) * 4)
    elif kind == "truncated":
        good = write_image(tmp_path / "good.jpg", textured(5))
        path.write_bytes(good.read_bytes()[:700])
    fq = evaluate_frame(path, **THRESHOLDS)
    assert fq.outcome == m.Q_QUARANTINE
    assert len(fq.results) == 1 and fq.results[0].filter_name == "integrity" and fq.results[0].reason


def test_combine_rules():
    from video_agent.frames.quality import FilterResult as F

    ok = F("integrity", m.Q_ACCEPTED, "decoded")
    assert combine([ok, F("blur", m.Q_REJECTED, "x"), F("contrast", m.Q_QUARANTINE, "y")]) == m.Q_REJECTED
    assert combine([ok, F("contrast", m.Q_QUARANTINE, "y")]) == m.Q_QUARANTINE
    assert combine([F("integrity", m.Q_QUARANTINE, "bad"), F("blur", m.Q_REJECTED, "x")]) == m.Q_QUARANTINE
    assert combine([ok, F("exposure", m.Q_FLAGGED, "dark")]) == m.Q_ACCEPTED


def test_white_slide_is_rejected_as_graphic_but_a_pale_studio_is_not(tmp_path):
    from video_agent.frames.quality import check_graphic

    slide = np.full((360, 640), 255, np.uint8)
    slide[300:340, 20:200] = 0                            # a logo and a line of text on white
    assert check_graphic(slide).decision == m.Q_REJECTED
    studio = np.full((360, 640), 235, np.uint8)
    assert check_graphic(studio).decision == m.Q_ACCEPTED
