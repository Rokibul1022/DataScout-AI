"""Shared fixtures. The corpus is generated locally with ffmpeg, so it is fully authorized."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from video_agent import pipeline
from video_agent.config import find_tool
from video_agent.dataset.organizer import DatasetLayout
from video_agent.db.repository import Repository

FFMPEG = find_tool("ffmpeg")
FFPROBE = find_tool("ffprobe")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe not installed")


def make_clip(path: Path, source: str, *, extra: list[str] | None = None, vf: str | None = None) -> Path:
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", source]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", *(extra or []), str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


@pytest.fixture(scope="session")
def corpus(tmp_path_factory) -> dict[str, Path]:
    if not (FFMPEG and FFPROBE):
        pytest.skip("ffmpeg/ffprobe not installed")
    d = tmp_path_factory.mktemp("corpus")
    clips = {
        "moving": make_clip(d / "moving.mp4", "testsrc2=size=320x180:rate=30:duration=8"),
        "static": make_clip(d / "static.mp4", "smptebars=size=320x180:rate=30:duration=6"),
        "scenes": make_clip(
            d / "scenes.mp4", "testsrc2=size=320x180:rate=30:duration=8",
            vf="hue=h='90*floor(t/2)',negate=enable='between(t,4,6)',hflip=enable='gte(t,6)'"),
        "dark": make_clip(d / "dark.mp4", "testsrc2=size=320x180:rate=30:duration=4", vf="lutrgb=r=val*0.03:g=val*0.03:b=val*0.03"),
        "lowres": make_clip(d / "lowres.mp4", "testsrc2=size=176x144:rate=30:duration=4"),
        "vfr": make_clip(d / "vfr.mkv", "testsrc2=size=320x180:rate=30:duration=6",
                         vf="select='lt(mod(n,10),4)'", extra=["-fps_mode", "vfr"]),
        "reencoded": d / "reencoded.mp4",
    }
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(clips["moving"]),
                    "-b:v", "150k", "-pix_fmt", "yuv420p", str(clips["reencoded"])], check=True)
    data = clips["moving"].read_bytes()
    clips["truncated"] = d / "truncated.mp4"
    clips["truncated"].write_bytes(data[: int(len(data) * 0.55)])
    clips["not_video"] = d / "not_video.mp4"
    clips["not_video"].write_bytes(np.random.default_rng(0).integers(0, 256, 20000, dtype=np.uint8).tobytes())
    return clips


@pytest.fixture
def layout(tmp_path) -> DatasetLayout:
    lay = DatasetLayout(tmp_path / "raw_dataset")
    lay.create()
    return lay


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def base_config(root: Path, **overrides) -> dict:
    cfg = {
        "storage": {"root": str(root), "max_total_gb": 5, "min_free_gb": 0},
        "extraction": {"interval_seconds": 1.0, "segment_seconds": 3, "max_side": 1280},
        "acquisition": {"rate_limit_per_minute": 6000, "retry": {"max_attempts": 2, "base_seconds": 0.01,
                                                                 "max_seconds": 0.02}},
        "queries": {"cctv_weapon_positive": ["cctv person carrying rifle"]},
    }
    for key, value in overrides.items():
        cfg.setdefault(key, {}).update(value) if isinstance(value, dict) else cfg.__setitem__(key, value)
    return cfg


@pytest.fixture
def ctx_factory(tmp_path):
    """Build a pipeline Context on a temp dataset root."""
    made = []

    def factory(dry_run: bool = False, **overrides) -> pipeline.Context:
        cfg_path = tmp_path / f"config_{len(made)}.yaml"
        cfg_path.write_text(yaml.safe_dump(base_config(tmp_path / "raw_dataset", **overrides)), encoding="utf-8")
        ctx = pipeline.open_context(cfg_path, dry_run=dry_run, env_file=None)
        made.append(ctx)
        return ctx

    yield factory
    for ctx in made:
        try:
            ctx.close()
        except Exception:
            pass


def make_candidate(platform="youtube", vid="abcdefghijk", **extra) -> dict:
    cand = {
        "platform": platform, "platform_video_id": vid, "url": f"https://example.test/{vid}",
        "title": "CCTV person carrying rifle", "description": "surveillance footage", "uploader": "chan",
        "uploader_id": "chan1", "duration_seconds": 60.0, "max_height": 720, "license_raw": None,
        "license_normalized": "unknown", "restrictions": [],
    }
    cand.update(extra)
    return cand


def write_image(path: Path, array: np.ndarray, quality: int = 92) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, quality=quality) if path.suffix == ".jpg" else Image.fromarray(array).save(path)
    return path


def textured(seed: int = 0, size=(360, 640)) -> np.ndarray:
    """A sharp, well-exposed test image with a distinct layout per seed."""
    rng = np.random.default_rng(seed)
    img = np.zeros((*size, 3), dtype=np.uint8)
    for _ in range(40):
        y, x = int(rng.integers(0, size[0] - 40)), int(rng.integers(0, size[1] - 40))
        h, w = int(rng.integers(20, 120)), int(rng.integers(20, 160))
        img[y:y + h, x:x + w] = rng.integers(30, 255, 3)
    return img
