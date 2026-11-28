"""Acquisition backends. A backend only fetches; the permission gate decides whether it may."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx

from .retry import FatalError, RetryableError

VIDEO_EXTENSIONS = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".ogv", ".avi", ".mpg", ".mpeg")


def safe_extension(name: str | None) -> str:
    suffix = Path(str(name or "")).suffix.lower()
    return suffix if suffix in VIDEO_EXTENSIONS else ".mp4"


class DirectBackend:
    """Fetches the official download link recorded in platform_official_download evidence."""

    name = "official_direct"

    def __init__(
        self,
        client_factory: Callable[[], httpx.Client],
        *,
        max_bytes: float,
    ) -> None:
        self.client_factory, self.max_bytes = client_factory, max_bytes

    def fetch(self, cand: Mapping[str, Any], detail: Mapping[str, Any], dest: Path, progress=None) -> None:
        url = detail.get("download_url")
        if not url or not str(url).startswith("https://"):
            raise FatalError("no https download link in the evidence", category="policy")
        dest.parent.mkdir(parents=True, exist_ok=True)
        offset = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with self.client_factory() as client:
                with client.stream("GET", str(url), headers=headers, follow_redirects=True) as response:
                    status = response.status_code
                    if status == 416 and offset:
                        dest.unlink()
                        raise RetryableError("resume offset rejected; restarting", category="network")
                    if status == 429:
                        retry_after = response.headers.get("Retry-After")
                        raise RetryableError(
                            "rate limited", category="rate_limit",
                            retry_after=float(retry_after) if retry_after and retry_after.isdigit() else None,
                        )
                    if status in (401, 403):
                        raise FatalError(f"HTTP {status}: access refused", category="access")
                    if status >= 500:
                        raise RetryableError(f"HTTP {status}", category="server")
                    if status >= 400:
                        raise FatalError(f"HTTP {status}", category="client_error")
                    mode = "ab" if (offset and status == 206) else "wb"
                    written = offset if mode == "ab" else 0
                    try:
                        total_bytes = int(response.headers.get("Content-Length") or 0) + (
                            offset if mode == "ab" else 0)
                    except ValueError:
                        total_bytes = 0
                    with open(dest, mode) as fh:
                        for chunk in response.iter_bytes(1 << 16):
                            written += len(chunk)
                            if progress is not None and total_bytes:
                                progress(written / total_bytes)
                            if written > self.max_bytes:
                                raise FatalError("file exceeds the configured size limit", category="too_large")
                            fh.write(chunk)
        except httpx.TimeoutException as exc:
            raise RetryableError("download timed out", category="timeout") from exc
        except httpx.HTTPError as exc:
            raise RetryableError(f"network error: {type(exc).__name__}", category="network") from exc


class LocalBackend:
    """Copies a user-supplied file from the import folder. The original is left untouched."""

    name = "local_import"

    def fetch(self, cand: Mapping[str, Any], detail: Mapping[str, Any], dest: Path, progress=None) -> None:
        source = detail.get("source_path")
        if not source or not Path(source).is_file():
            raise FatalError("import source file not found", category="missing_source")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        if progress is not None:
            progress(1.0)


# Options that would use someone's session, credentials or a restriction bypass.
FORBIDDEN_YTDLP_OPTIONS = frozenset(
    {
        "cookiefile", "cookiesfrombrowser", "username", "password", "videopassword", "netrc",
        "netrc_location", "ap_username", "ap_password", "ap_mso", "geo_bypass", "geo_bypass_country",
        "geo_bypass_ip_block", "proxy", "geo_verification_proxy", "allow_unplayable_formats",
        "client_certificate", "http_headers", "extractor_args", "age_limit",
    }
)
FIXED_YTDLP_OPTIONS = {
    "quiet": True,
    "no_warnings": True,
    "noplaylist": True,
    "geo_bypass": False,
    # Frames are all that is wanted, so video only (no audio stream, no merge step), at most 720p,
    # preferring H.264 so any decoder can read it.
    "format": "bv*[height<=720][vcodec^=avc1]/bv*[height<=720]/b[height<=720]",
    "retries": 0,
    "socket_timeout": 30,
}


class _Finished:
    def __init__(self, returncode: int, stderr: str) -> None:
        self.returncode, self.stderr = returncode, stderr


def _run_with_progress(cmd: list[str], clip_seconds: float, progress, *, timeout: float) -> _Finished:
    """Run ffmpeg, reporting how much of the clip is done. Stderr is drained on a thread."""
    import threading
    import time

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    errors: list[str] = []
    drain = threading.Thread(target=lambda: errors.append(proc.stderr.read()), daemon=True)
    drain.start()
    started = time.monotonic()
    try:
        for line in proc.stdout:
            if time.monotonic() - started > timeout:
                proc.kill()
                raise RetryableError("clip download timed out", category="timeout")
            if progress is not None and line.startswith(("out_time_us=", "out_time_ms=")):
                try:
                    seconds = int(line.split("=", 1)[1]) / 1_000_000
                except ValueError:
                    continue
                if seconds >= 0 and clip_seconds:
                    progress(min(0.99, seconds / clip_seconds))
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise RetryableError("clip download timed out", category="timeout") from None
    drain.join(timeout=5)
    return _Finished(proc.returncode, errors[0] if errors else "")


class YtDlpBackend:
    """yt-dlp fetch with a fixed option set.

    Reaching this backend requires a decision whose method is `ytdlp`. The policy produces one in
    two cases only: valid platform-issued written permission, or a recorded operator authorization
    (permission_by_operator), which is private-research only. No cookies, credentials or bypass
    options can be added; see FORBIDDEN_YTDLP_OPTIONS.
    """

    name = "ytdlp"

    def __init__(
        self,
        extra_options: Mapping[str, Any] | None = None,
        *,
        max_bytes: float | None = None,
        clip_seconds: float | None = None,
        max_height: int | None = None,
        ffmpeg: str | None = None,
    ) -> None:
        extra = dict(extra_options or {})
        forbidden = sorted(set(extra) & FORBIDDEN_YTDLP_OPTIONS)
        if forbidden:
            raise ValueError(f"forbidden yt-dlp options: {forbidden}")
        self.options = {**extra, **FIXED_YTDLP_OPTIONS}
        if max_height:
            h = int(max_height)
            self.options["format"] = f"bv*[height<={h}][vcodec^=avc1]/bv*[height<={h}]/b[height<={h}]"
        if max_bytes:
            self.options["max_filesize"] = int(max_bytes)
        self.ffmpeg = str(ffmpeg) if ffmpeg else None
        if ffmpeg:
            self.options["ffmpeg_location"] = str(ffmpeg)
        self.clip_seconds = clip_seconds
        self.max_bytes = max_bytes
        # True when only part of the video is fetched, so the manager skips the full-length check.
        self.clipped = bool(clip_seconds)

    def _fetch_clip(self, yt_dlp, cand: Mapping[str, Any], dest: Path, progress=None) -> None:
        """Resolve the stream URL with yt-dlp, then cut one clip of it with our own ffmpeg call.

        Only the bytes of the clip are read (ffmpeg seeks by range request), nothing else is stored,
        and the clip is re-encoded so it always starts and ends on decodable frames. yt-dlp's own
        section download copies the stream and cuts between keyframes, which produced clips that did
        not decode and, on some videos, an ffmpeg crash.
        """
        ffmpeg = self.ffmpeg or shutil.which("ffmpeg")
        if not ffmpeg:
            raise FatalError("ffmpeg was not found", category="backend_missing")
        # The format options only; the clip is not downloaded by yt-dlp.
        options = {k: v for k, v in self.options.items() if k != "max_filesize"}
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(cand["url"], download=False)
        stream = (info or {}).get("url")
        if not stream:
            formats = (info or {}).get("requested_formats") or []
            stream = formats[0].get("url") if formats else None
            if formats:
                info = formats[0]
        if not stream:
            raise RetryableError("yt-dlp returned no stream address", category="network")
        total = cand.get("duration_seconds") or (info or {}).get("duration")
        clip = float(self.clip_seconds)
        start = 0.0
        if total and total > clip:
            start = min(60.0, 0.1 * total, total - clip)          # skip a short lead-in on long videos
        headers = "".join(
            f"{k}: {v}\r\n" for k, v in ((info or {}).get("http_headers") or {}).items()
            if str(k).lower() not in ("cookie", "authorization"))
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
        if headers and str(stream).lower().startswith(("http://", "https://")):
            cmd += ["-headers", headers]
        cmd += ["-ss", f"{start:.2f}", "-i", str(stream), "-t", f"{clip:.2f}", "-an", "-sn",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart"]
        if self.max_bytes:
            cmd += ["-fs", str(int(self.max_bytes))]
        out = dest.parent / ".ytdlp" / (dest.name.split(".")[0] + "_clip.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd.append(str(out))
        # -progress writes "out_time_us=..." lines to stdout, which gives a percent of the clip.
        cmd = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
        proc = _run_with_progress(cmd, clip, progress, timeout=900)
        if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            tail = " ".join((proc.stderr or "").strip().splitlines()[-2:])[:300]
            if "403" in tail or "401" in tail:
                raise RetryableError(f"stream address refused: {tail}", category="network")
            raise RetryableError(f"ffmpeg could not cut the clip (exit {proc.returncode & 0xFFFFFFFF if proc.returncode < 0 else proc.returncode}): {tail}",
                                 category="network")
        if dest.exists():
            dest.unlink()
        shutil.move(str(out), str(dest))

    def fetch(self, cand: Mapping[str, Any], detail: Mapping[str, Any], dest: Path, progress=None) -> None:
        try:
            import yt_dlp
        except ImportError as exc:
            raise FatalError("yt-dlp is not installed", category="backend_missing") from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        # yt-dlp decides the final file name and extension itself (it drops a ".part" suffix, and
        # the container depends on the stream), so ask for a template in a scratch folder, read back
        # the path it actually wrote, and move that file to where the caller expects it.
        scratch = dest.parent / ".ytdlp" / dest.name.split(".")[0]
        scratch.mkdir(parents=True, exist_ok=True)
        options = {**self.options, "outtmpl": str(scratch / "video.%(ext)s"), "nopart": True}
        if self.clip_seconds:
            try:
                self._fetch_clip(yt_dlp, cand, dest, progress)
            except (RetryableError, FatalError):
                raise
            except Exception as exc:
                text = str(exc).lower()
                if any(k in text for k in ("sign in", "login", "private", "drm", "age", "not available in your")):
                    raise FatalError("the video is restricted", category="access") from exc
                raise RetryableError(f"yt-dlp failed: {type(exc).__name__}", category="network") from exc
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            return
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(cand["url"], download=True)
            written = None
            for entry in (info or {}).get("requested_downloads") or []:
                if entry.get("filepath") and Path(entry["filepath"]).is_file():
                    written = Path(entry["filepath"])
                    break
            if written is None:
                files = sorted(p for p in scratch.iterdir() if p.is_file() and p.stat().st_size > 0)
                written = files[0] if files else None
            if written is None:
                raise RetryableError("yt-dlp finished but wrote no file", category="network")
            if dest.exists():
                dest.unlink()
            shutil.move(str(written), str(dest))
        except (RetryableError, FatalError):
            raise
        except Exception as exc:
            text = str(exc).lower()
            if any(k in text for k in ("sign in", "login", "private", "drm", "age", "not available in your")):
                raise FatalError("the video is restricted", category="access") from exc
            raise RetryableError(f"yt-dlp failed: {type(exc).__name__}", category="network") from exc
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
