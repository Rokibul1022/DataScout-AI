"""Acquisition orchestration: gate re-check, storage limits, rate limiting, retries, validation."""

from __future__ import annotations

import inspect
import threading

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .. import models as m
from ..dataset.organizer import DatasetLayout
from ..db.repository import Repository
from ..eligibility import policy
from ..eligibility.method_registry import POLICY_VERSION
from ..logging_utils import get_logger
from ..models import utcnow
from .backends import safe_extension
from .retry import FatalError, RateLimiter, RetryableError, RetryPolicy, retry_call
from .validator import ValidationFailure, VideoInfo, sha256_file, validate_video

log = get_logger("acquisition")

# Platforms whose API states a file size that is only approximately right.
ADVISORY_SIZE_TOLERANCE = {"pixabay": 0.02, "peertube": 0.02}


@dataclass
class FetchOutcome:
    candidate_id: str
    ok: bool
    part_path: Path
    info: VideoInfo | None = None
    retries: int = 0
    error: str | None = None
    category: str | None = None
    quarantine: bool = False
    retry_reasons: list[str] | None = None


def evidence_detail(evidence: list[dict], evidence_ids: tuple[str, ...], method: str) -> dict[str, Any]:
    """Details the backend needs, taken only from the evidence the decision relied on."""
    for ev in evidence:
        if ev["evidence_id"] in evidence_ids and ev.get("detail"):
            if ev["evidence_type"] == "platform_official_download" and method == "official_direct":
                return dict(ev["detail"])
            if method == "local_import" and ev["detail"].get("source_path"):
                return dict(ev["detail"])
    return {}


class AcquisitionManager:
    def __init__(
        self,
        repo: Repository,
        layout: DatasetLayout,
        *,
        backends: Mapping[str, Any],
        enabled_backends: Mapping[str, bool],
        retry_policy: RetryPolicy,
        rate_limit_per_minute: float,
        concurrency: int,
        max_total_bytes: float,
        min_free_bytes: float,
        min_duration: float,
        max_duration: float,
        ffprobe: str,
        ffmpeg: str | None,
        max_videos: int | None = None,
        max_per_uploader: int | None = None,
        category_limits: Mapping[str, int] | None = None,
        allow_partial_category_match: bool = False,
        reporter: Any = None,
        sleep: Callable[[float], None] | None = None,
        free_bytes: Callable[[], int] | None = None,
    ) -> None:
        self.repo, self.layout = repo, layout
        self.backends, self.enabled_backends = backends, enabled_backends
        self.retry_policy = retry_policy
        self.concurrency = concurrency
        self.max_total_bytes, self.min_free_bytes = max_total_bytes, min_free_bytes
        self.min_duration, self.max_duration = min_duration, max_duration
        self.ffprobe, self.ffmpeg = ffprobe, ffmpeg
        self.max_videos = max_videos
        self.max_per_uploader = max_per_uploader
        self.category_limits = dict(category_limits) if category_limits else None
        self.allow_partial_category_match = allow_partial_category_match
        self.reporter = reporter
        self._active: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()
        self._done = self._total = 0
        kwargs = {"sleep": sleep} if sleep else {}
        self.limiter = RateLimiter(rate_limit_per_minute, **kwargs)
        self.sleep = sleep
        self.free_bytes = free_bytes or layout.free_bytes

    # --- helpers ----------------------------------------------------------

    def _existing_valid_copy(self, cid: str) -> bool:
        video = self.repo.get_video(cid)
        if video is None or video["validation_status"] != "valid":
            return False
        path = self.layout.abs(video["file_path"])
        return path.is_file() and path.stat().st_size == video["file_size_bytes"] and sha256_file(path) == video["sha256"]

    def _download(self, cand: dict, method: str, detail: dict, part: Path) -> FetchOutcome:
        backend = self.backends[method]
        retries = [0]
        reasons: list[str] = []

        title = (cand.get("title") or cand["candidate_id"])[:60]
        cid = cand["candidate_id"]
        takes_progress = "progress" in inspect.signature(backend.fetch).parameters

        def progress(fraction: float) -> None:
            with self._lock:
                self._active[cid] = (title, max(0.0, min(1.0, float(fraction))))
            self._publish()

        def attempt() -> None:
            self.limiter.acquire()
            progress(0.0)
            if takes_progress:
                backend.fetch(cand, detail, part, progress=progress)
            else:
                backend.fetch(cand, detail, part)

        def on_retry(n: int, exc: RetryableError, delay: float) -> None:
            retries[0] += 1
            reasons.append(f"{exc.category}: {exc}")

        kwargs = {"sleep": self.sleep} if self.sleep else {}
        try:
            retry_call(attempt, self.retry_policy, on_retry=on_retry, **kwargs)
        except (RetryableError, FatalError) as exc:
            return FetchOutcome(cand["candidate_id"], False, part, retries=retries[0], error=str(exc),
                                category=exc.category)
        except OSError as exc:
            return FetchOutcome(cand["candidate_id"], False, part, retries=retries[0], error=str(exc),
                                category="disk")
        try:
            info = validate_video(
                part,
                ffprobe=self.ffprobe,
                ffmpeg=self.ffmpeg,
                # A clipped download is shorter than the advertised video by design.
                expected_duration=None if getattr(backend, "clipped", False) else cand.get("duration_seconds"),
                expected_size=detail.get("expected_size"),
                size_tolerance=ADVISORY_SIZE_TOLERANCE.get(cand.get("platform"), 0.0),
                expected_sha1=detail.get("expected_sha1"),
                expected_sha256=detail.get("expected_sha256"),
            )
        except ValidationFailure as exc:
            return FetchOutcome(cand["candidate_id"], False, part, retries=retries[0], error=exc.reason,
                                category="corrupt", quarantine=True)
        return FetchOutcome(cand["candidate_id"], True, part, info=info, retries=retries[0],
                            retry_reasons=reasons)

    def _say(self, **kw: Any) -> None:
        if self.reporter is not None:
            try:
                self.reporter(**kw)
            except Exception:  # noqa: BLE001
                pass

    def _publish(self) -> None:
        """Show every download in flight, with its percent."""
        with self._lock:
            now = " | ".join(f"{t} {int(100 * f)}%" for t, f in self._active.values())
            done, total = self._done, self._total
        self._say(sub="Downloading videos", done=done, total=total, item=now)

    # --- main entry -------------------------------------------------------

    def run(self, job_id: str) -> dict[str, int]:
        repo = self.repo
        stats = {"attempted": 0, "downloaded": 0, "failed": 0, "skipped": 0, "blocked_by_policy": 0,
                 "retries": 0, "reset_after_interrupt": 0}
        for cid in repo.reset_stale_in_progress():
            stats["reset_after_interrupt"] += 1
            repo.add_event(job_id, "resume", item_id=cid, category="interrupted_download",
                           detail="left in progress by an earlier run; returned to eligible")

        # A fetch that failed for a transient reason gets another go, up to three attempts in all.
        # A video that was refused as restricted is not retried.
        for row in repo.fetchall(
            "SELECT candidate_id FROM candidates WHERE state = ? AND attempts < 3 "
            "AND COALESCE(state_reason, '') NOT LIKE '%restricted%'", (m.FAILED,)):
            repo.set_candidate_state(row["candidate_id"], m.ELIGIBLE, "retrying after a failed attempt")
            repo.add_event(job_id, "retry", item_id=row["candidate_id"], category="failed_attempt",
                           detail="returned to eligible for another attempt")
            stats["retried_after_failure"] = stats.get("retried_after_failure", 0) + 1

        used_bytes = self.layout.total_size()
        # Source diversity: videos already held, per uploader.
        per_uploader: dict[tuple[str, str], int] = {}
        for r in repo.fetchall(
            """SELECT c.platform, COALESCE(c.uploader_id, c.uploader) AS up, COUNT(*) AS n
               FROM videos v JOIN candidates c ON c.candidate_id = v.video_id
               WHERE v.validation_status = 'valid' AND COALESCE(c.uploader_id, c.uploader) IS NOT NULL
               GROUP BY 1, 2"""):
            per_uploader[(r["platform"], r["up"])] = r["n"]
        per_category: dict[str, int] = {
            r["cat"]: r["n"] for r in repo.fetchall(
                """SELECT c.primary_category AS cat, COUNT(*) AS n FROM videos v
                   JOIN candidates c ON c.candidate_id = v.video_id
                   WHERE v.validation_status = 'valid' GROUP BY 1""")}
        capped: dict[str, int] = {}
        mismatched: dict[str, int] = {}
        planned: list[tuple[dict, str, dict, str, Path, Path]] = []
        for row in repo.list_candidates([m.ELIGIBLE]):
            if self.max_videos is not None and len(planned) >= self.max_videos:
                break
            cand = dict(row)
            cid = cand["candidate_id"]
            evidence = repo.evidence_for(cand)
            # The gate is evaluated again immediately before every download.
            decision = policy.evaluate(cand, evidence, evidence_root=self.layout.evidence)
            decision_id = repo.add_decision(cid, decision, POLICY_VERSION)
            if decision.result != m.ELIGIBLE:
                repo.set_candidate_state(cid, decision.result, "; ".join(decision.reasons)[:500])
                repo.add_event(job_id, "skip", item_id=cid, category="policy",
                               detail="no longer eligible at download time")
                stats["blocked_by_policy"] += 1
                continue
            method = decision.method
            if not self.enabled_backends.get(method, False) or method not in self.backends:
                repo.add_event(job_id, "skip", item_id=cid, category="backend_disabled",
                               detail=f"backend {method} is not enabled")
                stats["skipped"] += 1
                continue
            # The metadata has to support the category the video would be filed under. This is a
            # text check; the frames are checked visually later. Files the user supplied are exempt:
            # the category was their statement.
            category = cand["primary_category"]
            match = cand.get("category_match")
            if cand["platform"] not in ("local", "frame_set") and (
                    match == "mismatch" or (match == "partial" and not self.allow_partial_category_match)):
                mismatched[category] = mismatched.get(category, 0) + 1
                continue
            limit = (self.category_limits or {}).get(category)
            if limit is not None and per_category.get(category, 0) >= limit:
                capped[category] = capped.get(category, 0) + 1
                continue
            if self._existing_valid_copy(cid):
                repo.set_candidate_state(cid, m.ACQUISITION_IN_PROGRESS, "valid copy already on disk")
                repo.set_candidate_state(cid, m.DOWNLOADED, "valid copy already on disk")
                repo.add_event(job_id, "skip", item_id=cid, category="already_downloaded",
                               detail="valid copy exists; not downloaded again")
                stats["skipped"] += 1
                continue
            duration = cand.get("duration_seconds")
            if duration is not None and not (self.min_duration <= duration <= self.max_duration):
                repo.add_event(job_id, "skip", item_id=cid, category="duration_out_of_range",
                               detail=f"duration {duration:.0f}s outside the configured range")
                stats["skipped"] += 1
                continue
            # For local imports the "uploader" is whoever registered the file, not a source.
            uploader = None if cand["platform"] == "local" else cand.get("uploader_id") or cand.get("uploader")
            up_key = (cand["platform"], uploader)
            if self.max_per_uploader is not None and uploader and \
                    per_uploader.get(up_key, 0) >= self.max_per_uploader:
                repo.add_event(job_id, "skip", item_id=cid, category="uploader_cap",
                               detail=f"already holding {per_uploader[up_key]} videos from this uploader")
                stats["skipped"] += 1
                continue
            detail = evidence_detail(evidence, decision.evidence_ids, method)
            expected = int(detail.get("expected_size") or 0)
            if used_bytes + expected >= self.max_total_bytes:
                repo.add_event(job_id, "skip", item_id=cid, category="storage_cap",
                               detail="configured storage limit reached")
                stats["skipped"] += 1
                break
            if self.free_bytes() - expected < self.min_free_bytes:
                repo.add_event(job_id, "skip", item_id=cid, category="disk_free",
                               detail="free disk space below the configured floor")
                stats["skipped"] += 1
                break
            used_bytes += expected
            per_category[category] = per_category.get(category, 0) + 1
            if uploader:
                per_uploader[up_key] = per_uploader.get(up_key, 0) + 1
            raw = json.loads(cand["raw_metadata"]) if cand.get("raw_metadata") else {}
            name = (raw.get("file") or {}).get("name") or detail.get("source_path") or detail.get("download_url")
            ext = safe_extension(str(name).split("?")[0])
            final = self.layout.video_dir(cand["primary_category"]) / f"{cid}{ext}"
            final.parent.mkdir(parents=True, exist_ok=True)      # topic folders are made on demand
            part = final.with_name(final.name + ".part")
            repo.set_candidate_state(cid, m.ACQUISITION_IN_PROGRESS, None)
            repo.update_candidate(cid, attempts=(cand.get("attempts") or 0) + 1)
            planned.append((cand, method, detail, decision_id, part, final))

        for category, n in capped.items():
            repo.add_event(job_id, "skip", category="category_cap",
                           detail=f"{category}: {n} eligible candidates not downloaded (limit reached)")
        for category, n in mismatched.items():
            repo.add_event(job_id, "skip", category="category_mismatch",
                           detail=f"{category}: {n} eligible candidates skipped, metadata does not fit the category")
        stats["category_capped"] = sum(capped.values())
        stats["category_mismatch"] = sum(mismatched.values())

        if not planned:
            return stats

        by_id = {p[0]["candidate_id"]: p for p in planned}
        self._done, self._total = 0, len(planned)
        self._say(sub="Downloading videos", done=0, total=len(planned),
                  log=f"=== Downloading {len(planned)} videos ===")
        for cand, *_rest in planned:
            self._say(log=f"queued | [{cand['platform']}] {(cand.get('title') or cand['candidate_id'])[:80]}")
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = [pool.submit(self._download, cand, method, detail, part)
                       for cand, method, detail, _d, part, _f in planned]
            for future in as_completed(futures):
                outcome = future.result()
                cand, method, detail, decision_id, part, final = by_id[outcome.candidate_id]
                self._finish(job_id, cand, method, decision_id, final, outcome, stats)
                with self._lock:
                    self._active.pop(outcome.candidate_id, None)
                    self._done += 1
                title = (cand.get("title") or cand["candidate_id"])[:70]
                if outcome.ok:
                    size = final.stat().st_size / 1e6 if final.exists() else 0.0
                    self._say(log=f"downloaded | {title} ({size:.1f} MB)")
                else:
                    self._say(log=f"FAILED | {title}: {(outcome.error or 'unknown')[:110]}")
                self._publish()
        return stats

    def _finish(
        self, job_id: str, cand: dict, method: str, decision_id: str, final: Path, outcome: FetchOutcome,
        stats: dict[str, int],
    ) -> None:
        repo, cid = self.repo, cand["candidate_id"]
        stats["attempted"] += 1
        stats["retries"] += outcome.retries
        reasons = outcome.retry_reasons or []
        for i in range(outcome.retries):
            repo.add_event(job_id, "retry", item_id=cid, category="download",
                           detail=reasons[i][:300] if i < len(reasons) else None)
        if outcome.ok and outcome.info is not None:
            os.replace(outcome.part_path, final)
            info = outcome.info
            with repo.tx():
                repo.upsert_video(
                    {
                        "video_id": cid, "decision_id": decision_id, "acquisition_method": method,
                        "file_path": self.layout.rel(final), "file_size_bytes": info.size_bytes,
                        "sha256": info.sha256, "duration_seconds": info.duration_seconds,
                        "width": info.width, "height": info.height, "frame_rate": info.frame_rate,
                        "codec": info.codec, "container": info.container,
                        "probe_json": json.dumps(info.probe, default=str), "validation_status": "valid",
                        "validation_reason": None, "acquired_at": utcnow(),
                    }
                )
                repo.set_candidate_state(cid, m.DOWNLOADED, None)
            stats["downloaded"] += 1
            return
        reason = outcome.error or "unknown failure"
        with repo.tx():
            if outcome.quarantine and outcome.part_path.exists():
                self.layout.video_quarantine.mkdir(parents=True, exist_ok=True)
                target = self.layout.video_quarantine / final.name
                shutil.move(str(outcome.part_path), str(target))
                repo.upsert_video(
                    {
                        "video_id": cid, "decision_id": decision_id, "acquisition_method": method,
                        "file_path": self.layout.rel(target), "file_size_bytes": target.stat().st_size,
                        "sha256": sha256_file(target), "validation_status": "quarantined",
                        "validation_reason": reason, "acquired_at": utcnow(),
                    }
                )
            repo.set_candidate_state(cid, m.FAILED, reason[:500])
            repo.add_event(job_id, "failure", item_id=cid, category=outcome.category, detail=reason[:500])
        stats["failed"] += 1
        log.warning("acquisition failed", extra={"data": {"candidate": cid, "reason": reason}})
