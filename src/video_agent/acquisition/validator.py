"""Post-acquisition video validation: existence, size, ffprobe, checksum."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ValidationFailure(Exception):
    """The file is missing, corrupt or incomplete. `reason` is recorded in the manifest."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class VideoInfo:
    size_bytes: int
    sha256: str
    sha1: str
    duration_seconds: float | None
    width: int | None
    height: int | None
    frame_rate: float | None
    codec: str | None
    container: str | None
    probe: dict[str, Any]


def file_hashes(path: Path) -> tuple[str, str]:
    """Return (sha256, sha1) of a file, read in chunks."""
    h256, h1 = hashlib.sha256(), hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h256.update(chunk)
            h1.update(chunk)
    return h256.hexdigest(), h1.hexdigest()


def sha256_file(path: Path) -> str:
    return file_hashes(path)[0]


def parse_rate(value: str | None) -> float | None:
    if not value or value in ("0/0", "N/A"):
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            return float(num) / float(den) if float(den) else None
        return float(value)
    except ValueError:
        return None


def run_ffprobe(path: Path, ffprobe: str, timeout: float = 120) -> dict[str, Any]:
    cmd = [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValidationFailure("ffprobe timed out") from exc
    except OSError as exc:
        raise ValidationFailure(f"ffprobe could not run: {exc}") from exc
    if proc.returncode != 0:
        message = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValidationFailure("ffprobe rejected the file: " + (message[-1][:200] if message else "no detail"))
    try:
        return json.loads(proc.stdout.decode("utf-8", "replace"))
    except ValueError as exc:
        raise ValidationFailure("ffprobe output was not readable") from exc


def tail_decodes(path: Path, ffmpeg: str, timeout: float = 120) -> str | None:
    """Decode the last seconds of the file. Returns None when clean, else the reason.

    A truncated file can keep a valid header and still be missing its tail.
    """
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-sseof", "-2", "-i", str(path), "-an", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "decode check timed out"
    except OSError as exc:
        return f"ffmpeg could not run: {exc}"
    errors = proc.stderr.decode("utf-8", "replace").strip()
    if proc.returncode != 0 or errors:
        last = errors.splitlines()[-1][:200] if errors else f"exit code {proc.returncode}"
        return f"end of file does not decode: {last}"
    return None


def validate_video(
    path: Path,
    *,
    ffprobe: str,
    ffmpeg: str | None = None,
    min_bytes: int = 1024,
    expected_duration: float | None = None,
    expected_size: int | None = None,
    expected_sha1: str | None = None,
    expected_sha256: str | None = None,
    size_tolerance: float = 0.0,
) -> VideoInfo:
    """Validate a downloaded file. Raises ValidationFailure with the reason."""
    if not path.is_file():
        raise ValidationFailure("file does not exist")
    size = path.stat().st_size
    if size < min_bytes:
        raise ValidationFailure(f"file too small ({size} bytes)")
    # Some platforms state a size that is a little off (Pixabay's differed by up to 0.1%). Those get a
    # tolerance; a truncated download is still far outside it, and the decode check below catches the rest.
    if expected_size is not None and abs(size - expected_size) > size_tolerance * expected_size:
        raise ValidationFailure(f"size mismatch: expected {expected_size} bytes, got {size}")
    sha256, sha1 = file_hashes(path)
    if expected_sha1 and sha1 != expected_sha1.lower():
        raise ValidationFailure("checksum mismatch (sha1)")
    if expected_sha256 and sha256 != expected_sha256.lower():
        raise ValidationFailure("checksum mismatch (sha256)")
    probe = run_ffprobe(path, ffprobe)
    streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    # Cover art in audio files shows up as a video stream; ignore attached pictures.
    streams = [s for s in streams if not (s.get("disposition") or {}).get("attached_pic")]
    if not streams:
        raise ValidationFailure("no video stream found")
    stream = streams[0]
    fmt = probe.get("format") or {}
    duration = None
    for source in (fmt.get("duration"), stream.get("duration")):
        try:
            duration = float(source)
            break
        except (TypeError, ValueError):
            continue
    width, height = stream.get("width"), stream.get("height")
    if not width or not height:
        raise ValidationFailure("video stream has no dimensions")
    if duration is not None and duration <= 0:
        raise ValidationFailure("video has zero duration")
    if expected_duration and duration is not None:
        tolerance = max(2.0, 0.05 * expected_duration)
        if duration < expected_duration - tolerance:
            raise ValidationFailure(
                f"incomplete: duration {duration:.1f}s is shorter than the advertised {expected_duration:.1f}s"
            )
    if ffmpeg:
        problem = tail_decodes(path, ffmpeg)
        if problem:
            raise ValidationFailure(problem)
    return VideoInfo(
        size_bytes=size,
        sha256=sha256,
        sha1=sha1,
        duration_seconds=duration,
        width=int(width),
        height=int(height),
        frame_rate=parse_rate(stream.get("avg_frame_rate")) or parse_rate(stream.get("r_frame_rate")),
        codec=stream.get("codec_name"),
        container=fmt.get("format_name"),
        probe={"format": fmt, "video_stream": stream},
    )
