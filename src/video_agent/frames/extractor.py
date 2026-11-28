"""Frame extraction with ffmpeg. Frames are streamed to disk, never held in memory.

Timestamps come from presentation timestamps reported by ffmpeg's showinfo
filter, so variable-frame-rate video is handled. Output is never upscaled.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_PTS = re.compile(r"Parsed_showinfo.*?\bn:\s*(\d+)\s.*?pts_time:\s*(-?[0-9.]+)")
_DECODE_PROBLEM = re.compile(r"(?i)\b(error|invalid data|corrupt|partial file|truncat\w*|missing picture)\b")
_ANALYSIS_W, _ANALYSIS_H = 160, 90


@dataclass
class SegmentResult:
    frames: list[tuple[int, Path]] = field(default_factory=list)  # (timestamp_ms, temp file)
    error: str | None = None


def scale_filter(max_side: int | None) -> str | None:
    """Downscale so the longer side is at most max_side. Smaller sources are left as they are."""
    if not max_side:
        return None
    m = int(max_side)
    return (
        f"scale=w='if(gt(max(iw,ih),{m}),if(gte(iw,ih),{m},-2),iw)'"
        f":h='if(gt(max(iw,ih),{m}),if(gte(iw,ih),-2,{m}),ih)'"
    )


def fixed_select(interval: float) -> str:
    """Select the first frame in each interval bucket. Buckets align across segments."""
    return f"select='isnan(prev_selected_t)+gt(floor((t+0.0005)/{interval}),floor((prev_selected_t+0.0005)/{interval}))'"


def scene_select(threshold: float) -> str:
    return f"select='isnan(prev_selected_t)+gt(scene,{threshold})'"


def pick_motion_indices(
    diffs: np.ndarray, *, threshold: float, analysis_fps: float, min_gap_seconds: float, limit: int
) -> list[int]:
    """Choose analysis-frame indices where motion exceeds the threshold, spaced by min_gap.

    diffs[i] is the mean absolute difference between analysis frames i and i+1.
    The first frame is always kept so a static video still yields one frame.
    """
    chosen = [0]
    min_gap = max(1, int(round(min_gap_seconds * analysis_fps)))
    for i, value in enumerate(diffs, start=1):
        if len(chosen) >= limit:
            break
        if value > threshold and i - chosen[-1] >= min_gap:
            chosen.append(i)
    return chosen


class FrameExtractor:
    def __init__(
        self,
        ffmpeg: str,
        *,
        image_format: str = "jpg",
        jpeg_quality: int = 2,
        max_side: int | None = 1280,
        timeout: float = 3600,
    ) -> None:
        self.ffmpeg, self.image_format, self.jpeg_quality = ffmpeg, image_format, jpeg_quality
        self.max_side, self.timeout = max_side, timeout

    # --- internals --------------------------------------------------------

    def _run(self, video: Path, out_dir: Path, filters: list[str], *, limit: int,
             start: float | None = None, duration: float | None = None) -> SegmentResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        for stale in out_dir.glob(f"*.{self.image_format}"):
            stale.unlink()
        chain = [*filters, "showinfo"]
        scale = scale_filter(self.max_side)
        if scale:
            chain.append(scale)
        cmd = [self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info", "-copyts"]
        if start is not None and start > 0:
            cmd += ["-ss", f"{start:.3f}"]
        if duration is not None:
            cmd += ["-t", f"{duration:.3f}"]
        cmd += ["-i", str(video), "-an", "-sn", "-dn", "-vf", ",".join(chain), "-fps_mode", "vfr",
                "-frames:v", str(max(1, limit))]
        if self.image_format == "jpg":
            cmd += ["-q:v", str(self.jpeg_quality)]
        cmd += ["-start_number", "0", str(out_dir / f"%06d.{self.image_format}")]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return SegmentResult(error="ffmpeg timed out")
        except OSError as exc:
            return SegmentResult(error=f"ffmpeg could not run: {exc}")
        stderr = proc.stderr.decode("utf-8", "replace")
        stamps = [float(match.group(2)) for match in _PTS.finditer(stderr)]
        files = sorted(out_dir.glob(f"*.{self.image_format}"))
        result = SegmentResult()
        for stamp, path in zip(stamps, files):
            result.frames.append((max(0, int(round(stamp * 1000))), path))
        problems = []
        if proc.returncode != 0:
            tail = [ln for ln in stderr.strip().splitlines() if ln.strip()]
            problems.append("ffmpeg exited with an error: " + (tail[-1][:200] if tail else str(proc.returncode)))
        else:
            # ffmpeg can exit cleanly after reading a damaged file; its log still says so.
            for line in stderr.splitlines():
                if "Parsed_showinfo" not in line and _DECODE_PROBLEM.search(line):
                    problems.append("decoder reported problems: " + line.strip()[:200])
                    break
        if len(stamps) != len(files):
            problems.append(f"{len(files)} images written but {len(stamps)} timestamps reported")
        if problems:
            result.error = "; ".join(problems)
        return result

    def _motion_diffs(self, video: Path, analysis_fps: float) -> tuple[np.ndarray, str | None]:
        cmd = [self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(video), "-an", "-sn",
               "-vf", f"fps={analysis_fps},scale={_ANALYSIS_W}:{_ANALYSIS_H},format=gray",
               "-f", "rawvideo", "-"]
        size = _ANALYSIS_W * _ANALYSIS_H
        diffs: list[float] = []
        previous = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            return np.zeros(0), f"ffmpeg could not run: {exc}"
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
            if previous is not None:
                diffs.append(float(np.abs(frame - previous).mean()))
            previous = frame
        _, stderr = proc.communicate()
        error = None
        if proc.returncode != 0:
            tail = stderr.decode("utf-8", "replace").strip().splitlines()
            error = "motion analysis stopped early: " + (tail[-1][:200] if tail else str(proc.returncode))
        if previous is None:
            return np.zeros(0), error or "no frames could be decoded"
        return np.asarray(diffs), error

    # --- public -----------------------------------------------------------

    def extract_fixed(self, video: Path, out_dir: Path, *, interval: float, start: float, duration: float | None,
                      limit: int) -> SegmentResult:
        return self._run(video, out_dir, [fixed_select(interval)], limit=limit, start=start, duration=duration)

    def extract_scene(self, video: Path, out_dir: Path, *, threshold: float, limit: int) -> SegmentResult:
        return self._run(video, out_dir, [scene_select(threshold)], limit=limit)

    def extract_motion(self, video: Path, out_dir: Path, *, threshold: float, analysis_fps: float,
                       min_gap_seconds: float, limit: int) -> SegmentResult:
        diffs, error = self._motion_diffs(video, analysis_fps)
        if diffs.size == 0 and error and "no frames" in error:
            return SegmentResult(error=error)
        indices = pick_motion_indices(diffs, threshold=threshold, analysis_fps=analysis_fps,
                                      min_gap_seconds=min_gap_seconds, limit=limit)
        select = "select='" + "+".join(f"eq(n,{i})" for i in indices) + "'"
        result = self._run(video, out_dir, [f"fps={analysis_fps}", select], limit=limit)
        if error:
            result.error = "; ".join(x for x in (error, result.error) if x)
        return result
