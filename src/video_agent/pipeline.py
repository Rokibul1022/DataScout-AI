"""Orchestration only. Each stage wires components together and records a job; logic lives elsewhere."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from . import models as m
from .acquisition.backends import DirectBackend, LocalBackend, YtDlpBackend
from .acquisition.manager import AcquisitionManager
from .acquisition.retry import RetryPolicy
from .acquisition.validator import sha256_file
from .config import Config, find_tool, load_config, load_secrets
from .dataset import exporter
from .dataset.organizer import DatasetLayout
from .dataset.splits import write_splits
from .db.repository import Repository
from .dedup.engine import run_dedup
from .discovery.base import SearchAdapter
from .discovery.bilibili import BilibiliAdapter
from .discovery.internet_archive import InternetArchiveAdapter
from .discovery.manual import MANUAL_QUERY, read_url_list
from .discovery.peertube import PeerTubeAdapter
from .discovery.pixabay import PixabayAdapter
from .discovery.quota import ApiCache, QuotaLedger
from .discovery.query_yield import QueryYield, count_matches
from .discovery.vimeo import VimeoAdapter
from .discovery.wikimedia import WikimediaCommonsAdapter
from .discovery.youtube import YouTubeAdapter
from .discovery.ytdlp_search import YtDlpSearchAdapter
from .eligibility import policy
from .eligibility.method_registry import POLICY_VERSION
from .evaluation.report import write_reports
from .frames.extractor import FrameExtractor
from .frames.quality import evaluate_frame
from .ids import candidate_id, frame_id
from .logging_utils import get_logger, setup_logging
from .models import CATEGORIES, category_info, is_category, utcnow
from .ranking.ranker import rank_all
from .review.queue import export_queue, import_reviews
from .screening.base import POTENTIAL_WEAPON_CLASSES, PERSON_CLASSES, automated_hint, summarize

log = get_logger("pipeline")


class PipelineError(Exception):
    pass


@dataclass
class Context:
    cfg: Config
    layout: DatasetLayout
    repo: Repository
    secrets: dict[str, str]
    dry_run: bool = False
    # Optional callback for live progress: reporter(sub=, done=, total=, item=, log=). Never required.
    reporter: Any = None

    def report(self, **kw: Any) -> None:
        """Tell a listener what is happening now. Progress must never break a run."""
        if self.reporter is not None:
            try:
                self.reporter(**kw)
            except Exception:  # noqa: BLE001
                pass

    def tool(self, name: str) -> str:
        path = find_tool(name, getattr(self.cfg.tools, name))
        if not path:
            raise PipelineError(f"{name} was not found; install it or set tools.{name} in the config")
        return path

    def retry_policy(self) -> RetryPolicy:
        r = self.cfg.acquisition.retry
        return RetryPolicy(r.max_attempts, r.base_seconds, r.max_seconds, r.jitter)

    def close(self) -> None:
        self.repo.close()


def open_context(config_path: str | Path, *, dry_run: bool = False, root: str | None = None,
                 env_file: str | Path | None = ".env", verbose: bool = False) -> Context:
    overrides = {"storage": {"root": root}} if root else None
    cfg = load_config(config_path, overrides)
    layout = DatasetLayout(cfg.storage.root)
    if dry_run:
        # A dry run plans in memory and writes nothing to the dataset.
        setup_logging(None, verbose)
        repo = Repository(":memory:")
    else:
        layout.create()
        setup_logging(layout.logs, verbose)
        repo = Repository(layout.db_path)
    return Context(cfg, layout, repo, load_secrets(env_file), dry_run)


def _job(ctx: Context, stage: str):
    """Context manager: start a job, finish it with the stage's summary."""

    class _Job:
        def __enter__(self_inner):
            self_inner.id = ctx.repo.start_job(stage)
            self_inner.summary = {}
            return self_inner

        def __exit__(self_inner, exc_type, exc, tb):
            if exc_type is None:
                ctx.repo.finish_job(self_inner.id, "completed", self_inner.summary)
            elif exc_type is KeyboardInterrupt:
                # Left as "running", exactly as a killed process would leave it.
                # The next job of this stage marks it interrupted and records the resume.
                pass
            else:
                ctx.repo.finish_job(self_inner.id, "failed", {"error": str(exc)[:500]})
            return False

    return _Job()


# --- discovery ------------------------------------------------------------


def api_cache_dir(ctx: Context) -> Path:
    """Quota ledger and search cache live beside the datasets, shared by all of them."""
    return ctx.layout.root.parent / "_api_cache"


# Query groups that only some platforms can answer: stock-footage and federated sources, not the
# general video sites, which would spend search quota on them for nothing.
PLATFORM_ONLY = {"ordinary_hard_negative": {"pixabay", "peertube", "internet_archive", "wikimedia_commons"}}


def youtube_adapter(ctx: Context, client: httpx.Client) -> YouTubeAdapter:
    cfg, base = ctx.cfg, api_cache_dir(ctx)
    return YouTubeAdapter(
        ctx.secrets.get("YOUTUBE_API_KEY"), client, language=cfg.search.language, policy=ctx.retry_policy(),
        ledger=QuotaLedger(base / "youtube_quota.json", cfg.search.youtube_daily_quota_units),
        cache=ApiCache(base / "youtube", cfg.search.cache_days),
        exclude_terms=cfg.search.youtube_exclude_terms,
        exclude_categories=cfg.search.youtube_exclude_categories,
        variants=cfg.search.youtube_variants, channels=cfg.search.youtube_channels,
        channel_videos=cfg.search.youtube_channel_videos)


def check_youtube_key(ctx: Context) -> dict[str, Any]:
    """One live call. On success the adapter's recorded status becomes operational."""
    with httpx.Client(timeout=30, headers={"User-Agent": ctx.cfg.search.user_agent}) as client:
        adapter = youtube_adapter(ctx, client)
        ok, detail = adapter.check_key()
        quota = adapter.ledger.status() if adapter.ledger else {}
    if ok:
        ctx.repo.set_adapter_status(
            "youtube", m.A_OPERATIONAL,
            f"{detail} on {utcnow()}. Verified: search. Not observed: a quota or rate-limit response. "
            "Download is not permitted on this platform.")
    else:
        ctx.repo.record_adapter_result("youtube", m.A_ERROR, detail)
    return {"ok": ok, "detail": detail, "quota": quota}


def build_adapters(ctx: Context, client: httpx.Client) -> dict[str, SearchAdapter]:
    cfg, policy_ = ctx.cfg, ctx.retry_policy()
    adapters: dict[str, SearchAdapter] = {}
    if cfg.platform_enabled("youtube"):
        key = ctx.secrets.get("YOUTUBE_API_KEY")
        if not key and cfg.search.ytdlp_search_fallback:
            adapters["youtube"] = YtDlpSearchAdapter("youtube", enabled=True)
        else:
            adapters["youtube"] = youtube_adapter(ctx, client)
    if cfg.platform_enabled("vimeo"):
        adapters["vimeo"] = VimeoAdapter(
            ctx.secrets.get("VIMEO_ACCESS_TOKEN"), client, license_filter=cfg.search.vimeo_license_filter,
            cache=ApiCache(api_cache_dir(ctx) / "vimeo", cfg.search.cache_days))
    if cfg.platform_enabled("bilibili"):
        adapters["bilibili"] = (YtDlpSearchAdapter("bilibili", enabled=True)
                                if (cfg.search.ytdlp_search_fallback or cfg.search.bilibili_ytdlp_search)
                                else BilibiliAdapter())
    if cfg.platform_enabled("internet_archive"):
        adapters["internet_archive"] = InternetArchiveAdapter(
            client, max_video_mb=cfg.acquisition.max_video_mb, policy=policy_)
    if cfg.platform_enabled("wikimedia_commons"):
        adapters["wikimedia_commons"] = WikimediaCommonsAdapter(client, contact=cfg.search.contact, policy=policy_)
    if cfg.platform_enabled("pixabay"):
        adapters["pixabay"] = PixabayAdapter(
            ctx.secrets.get("PIXABAY_API_KEY"), client, max_video_mb=cfg.acquisition.max_video_mb,
            policy=policy_, cache=ApiCache(api_cache_dir(ctx) / "pixabay", 1))
    if cfg.platform_enabled("peertube"):
        adapters["peertube"] = PeerTubeAdapter(
            client, max_video_mb=cfg.acquisition.max_video_mb, policy=policy_,
            cache=ApiCache(api_cache_dir(ctx) / "peertube", cfg.search.cache_days))
    return adapters


def store_candidates(ctx: Context, result, *, query: str, category: str, search_method: str) -> tuple[int, int]:
    created = merged = 0
    for rank_pos, cand in enumerate(result.candidates, start=1):
        cid, is_new = ctx.repo.upsert_candidate(cand, query=query, category=category,
                                                search_method=search_method, rank_in_query=rank_pos)
        created += is_new
        merged += not is_new
        ev = result.evidence.get(cand["platform_video_id"])
        if ev:
            url = ev["detail"].get("download_url")
            existing = ctx.repo.evidence_for({"candidate_id": cid, "platform": cand["platform"]})
            if not any((e.get("detail") or {}).get("download_url") == url
                       and e["evidence_type"] == ev["evidence_type"] for e in existing):
                ctx.repo.add_evidence({**ev, "candidate_id": cid})
    return created, merged


def discover(ctx: Context, *, platforms: list[str] | None = None, categories: list[str] | None = None,
             max_queries: int | None = None, adapters: dict[str, SearchAdapter] | None = None) -> dict[str, Any]:
    """Search every enabled platform, all of them at once.

    Each platform works through its own queries on its own thread, so the whole search takes as long as
    the slowest platform rather than the sum. Storing results stays on this thread. A query that an
    earlier run showed to be worthless on that platform is skipped.
    """
    import queue
    import threading

    cfg = ctx.cfg
    stats: dict[str, Any] = {"created": 0, "merged": 0, "queries_run": 0, "skipped_low_yield": 0, "platforms": {}}
    with _job(ctx, "discover") as job, httpx.Client(
        timeout=30, headers={"User-Agent": cfg.search.user_agent}, follow_redirects=True
    ) as client:
        adapters = adapters if adapters is not None else build_adapters(ctx, client)
        limit_queries = max_queries or cfg.search.max_queries_per_platform
        yields = (QueryYield(api_cache_dir(ctx) / "query_yield.json", min_rate=cfg.search.min_query_yield,
                             min_results=cfg.search.min_results_to_judge)
                  if cfg.search.skip_low_yield_queries else None)
        plans: dict[str, list[tuple[str, str]]] = {}
        for name, adapter in adapters.items():
            if platforms and name not in platforms:
                continue
            served = getattr(adapter, "categories", None)
            topics_too = getattr(adapter, "serves_topics", False)
            items = [(cat, q) for cat, qs in cfg.queries.items()
                     if (not categories or cat in categories)
                     and (served is None or cat in served or (topics_too and m.is_topic(cat)))
                     and not (cat in PLATFORM_ONLY and name not in PLATFORM_ONLY[cat]) for q in qs]
            if limit_queries is not None:
                items = items[:limit_queries]
            plans[name] = items
            stats["platforms"][name] = {"status": None, "queries": 0, "candidates": 0, "detail": ""}
        total = sum(len(v) for v in plans.values())
        done = 0
        results: "queue.Queue[tuple]" = queue.Queue()
        stop = {name: threading.Event() for name in plans}

        def work(name: str) -> None:
            adapter = adapters[name]
            try:
                for category, query in plans[name]:
                    if stop[name].is_set():
                        break
                    if yields is not None:
                        skip, why = yields.verdict(name, category, query)
                        if skip:
                            results.put((name, category, query, None, why))
                            continue
                    try:
                        result = adapter.search(query, category, cfg.search.results_per_query)
                    except Exception as exc:  # noqa: BLE001 - an adapter must not raise, but a run must go on
                        from .discovery.base import error_result

                        result = error_result(exc)
                    if yields is not None and result.status == m.A_OK and result.candidates:
                        n, hits = count_matches(category, result.candidates, query)
                        yields.record(name, category, query, n, hits)
                    results.put((name, category, query, result, ""))
                    if result.status in (m.A_NOT_CONFIGURED, m.A_UNSUPPORTED) or (
                            result.status == m.A_ERROR and result.error_category in ("quota", "auth")):
                        break
            finally:
                results.put((name, None, None, None, "finished"))

        threads = [threading.Thread(target=work, args=(n,), daemon=True) for n, items in plans.items() if items]
        for n, items in plans.items():
            if items:
                ctx.report(log=f"=== Searching {n}: {len(items)} queries ===")
        for t in threads:
            t.start()
        finished = 0
        while finished < len(threads):
            name, category, query, result, note = results.get()
            if category is None:
                finished += 1
                continue
            pstats = stats["platforms"][name]
            done += 1
            label = f"{name}: {query[:90]}"
            if result is None:
                stats["skipped_low_yield"] += 1
                ctx.report(sub="Searching platforms", done=done, total=total, item=label,
                           log=f"{name} | {query[:60]} -> skipped ({note})")
                continue
            adapter = adapters[name]
            pstats["status"], pstats["detail"] = result.status, result.detail
            ctx.report(sub="Searching platforms", done=done, total=total, item=label)
            if result.status == m.A_OK:
                ctx.report(log=f"{name} | {query[:70]} -> {len(result.candidates)} results"
                               + (f" ({result.detail})" if result.detail else ""))
                for cand in result.candidates[:5]:
                    ctx.report(log=f"      - {(cand.get('title') or cand.get('platform_video_id') or '')[:95]}")
            elif result.status == m.A_ERROR:
                ctx.report(log=f"{name} | {query[:60]} -> error: {result.detail[:100]}")
            else:
                ctx.report(log=f"{name} | skipped: {result.status} {result.detail[:100]}")
            ctx.repo.record_adapter_result(name, result.status, result.detail or None)
            for _ in range(result.retries):
                ctx.repo.add_event(job.id, "retry", item_id=name, category="search")
            if result.status in (m.A_NOT_CONFIGURED, m.A_UNSUPPORTED):
                ctx.repo.add_event(job.id, "skip", item_id=name, category=result.status, detail=result.detail)
                stop[name].set()
                continue
            pstats["queries"] += 1
            stats["queries_run"] += 1
            if result.status == m.A_ERROR:
                ctx.repo.add_event(job.id, "failure", item_id=name, category=result.error_category,
                                   detail=f"{query}: {result.detail}"[:500])
                if result.error_category in ("quota", "auth"):
                    stop[name].set()
                continue
            created, merged = store_candidates(ctx, result, query=query, category=category,
                                               search_method=adapter.search_method)
            stats["created"] += created
            stats["merged"] += merged
            pstats["candidates"] += len(result.candidates)
        if yields is not None:
            yields.save()
        if stats["skipped_low_yield"]:
            ctx.report(log=f"=== {stats['skipped_low_yield']} queries skipped: earlier runs showed they return "
                           f"almost nothing that fits their category ===")
        job.summary = stats
    return stats


def import_urls(ctx: Context, path: str | Path, default_category: str) -> dict[str, Any]:
    candidates, problems = read_url_list(path)
    created = 0
    with _job(ctx, "import_urls") as job:
        for cand in candidates:
            category = cand.pop("category") or default_category
            _cid, is_new = ctx.repo.upsert_candidate(cand, query=MANUAL_QUERY, category=category,
                                                     search_method="manual")
            created += is_new
        job.summary = {"created": created, "problems": problems}
    return {"read": len(candidates), "created": created, "problems": problems}


def record_operator_authorization(ctx: Context, *, platform: str, method: str, reviewer: str,
                                  statement: str) -> str:
    """Record the operator's own decision to accept a platform's terms risk, for private research.

    This is not the platform's permission and is never described as one. It is platform-wide,
    append-only evidence of a specific method on a specific platform; candidates it covers
    become eligible with usage restricted to private research, so they can never be exported
    for redistribution. Login, DRM, private, age and geo restrictions still reject.
    """
    if platform not in ("youtube", "vimeo", "bilibili"):
        raise PipelineError("an operator authorization applies to youtube, vimeo or bilibili")
    if method != "ytdlp":
        raise PipelineError("only the ytdlp method can be authorized this way")
    if not reviewer.strip():
        raise PipelineError("the operator's name is required")
    if len(statement.strip()) < 20:
        raise PipelineError("the statement must say what is authorized and why (at least 20 characters)")
    for ev in ctx.repo.fetchall(
        "SELECT * FROM permission_evidence WHERE evidence_type = 'operator_authorization' AND platform = ?",
        (platform,)):
        detail = json.loads(ev["detail"] or "{}")
        revoked = ctx.repo.scalar("SELECT COUNT(*) FROM permission_evidence WHERE revokes = ?", (ev["evidence_id"],))
        if ev["method"] == method and detail.get("statement") == statement.strip() and not revoked:
            return ev["evidence_id"]
    return ctx.repo.add_evidence({
        "candidate_id": None, "kind": "both", "evidence_type": "operator_authorization", "platform": platform,
        "method": method, "created_by": reviewer.strip(), "issued_at": utcnow(),
        "usage_restriction": "private_research_only",
        "detail": {"statement": statement.strip(), "purpose": "private_research", "frames_only": True,
                   "accepted_risk": f"{platform} terms of service do not permit downloading with {method}"},
    })


def import_local(ctx: Context, file: str | Path, *, category: str, evidence_type: str, reviewer: str,
                 declaration: str | None = None, issuer: str | None = None, artifact: str | None = None,
                 usage_restriction: str = "private_research_only", title: str | None = None) -> str:
    """Register a user-supplied file with its permission evidence. The file is copied at acquisition."""
    file = Path(file).resolve()
    if not file.is_file():
        raise PipelineError(f"file not found: {file}")
    if not is_category(category):
        raise PipelineError(f"unknown category {category!r}")
    if evidence_type not in ("own_content", "rights_holder_supplied_file"):
        raise PipelineError("evidence type must be own_content or rights_holder_supplied_file")
    if not reviewer.strip():
        raise PipelineError("a reviewer identity is required")
    digest = sha256_file(file)
    cand = {
        "platform": "local", "platform_video_id": digest, "url": f"file-import:{file.name}",
        "title": title or file.stem, "uploader": issuer or reviewer, "uploader_id": issuer or reviewer,
        "license_normalized": "unknown", "restrictions": [],
        "raw_metadata": {"source_path": str(file), "file": {"name": file.name}},
    }
    with ctx.repo.tx():
        cid, _ = ctx.repo.upsert_candidate(cand, query="local import", category=category, search_method="manual")
        ev: dict[str, Any] = {
            "candidate_id": cid, "kind": "both", "evidence_type": evidence_type, "platform": "local",
            "method": "local_import", "created_by": reviewer.strip(), "usage_restriction": usage_restriction,
            "issuer": issuer, "issued_at": utcnow(),
            "detail": {"source_path": str(file), "expected_sha256": digest, "video_sha256": digest,
                       "declaration": declaration},
        }
        if artifact:
            src = Path(artifact)
            if not src.is_file():
                raise PipelineError(f"artifact not found: {src}")
            art_hash = sha256_file(src)
            dest = ctx.layout.evidence / f"{art_hash[:16]}_{src.name}"
            if not dest.exists():
                shutil.copyfile(src, dest)
            ev["artifact_path"], ev["artifact_sha256"] = dest.name, art_hash
        already = any(e["evidence_type"] == evidence_type and e["created_by"] == reviewer.strip()
                      for e in ctx.repo.evidence_for({"candidate_id": cid, "platform": "local"}))
        if not already:
            ctx.repo.add_evidence(ev)
    return cid


VIDEO_SUFFIXES = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".ogv", ".avi", ".mpg", ".mpeg")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def import_scan(ctx: Context) -> dict[str, Any]:
    """Register every video in the dataset's import/ folder that has a sidecar entry.

    The sidecar is a JSON file next to the video, named `<video file name>.json`:
      {"category": "...", "evidence": "own_content" | "rights_holder_supplied_file",
       "reviewer": "...", "declaration": "...", "issuer": "...", "artifact": "reply.eml",
       "usage_restriction": "private_research_only", "title": "..."}
    A video without a sidecar is reported and left alone. Originals are never modified.
    """
    folder = ctx.layout.import_dir
    result: dict[str, Any] = {"registered": [], "problems": []}
    for video in sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES):
        sidecar = video.with_name(video.name + ".json")
        if not sidecar.is_file():
            result["problems"].append(f"{video.name}: no sidecar file ({sidecar.name}); not imported")
            continue
        try:
            spec = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(spec, dict):
                raise ValueError("the sidecar must be a JSON object")
            artifact = spec.get("artifact")
            if artifact:
                art = (folder / str(artifact)).resolve()
                if folder.resolve() not in art.parents or not art.is_file():
                    raise ValueError(f"artifact {artifact!r} not found in the import folder")
                artifact = str(art)
            evidence = spec.get("evidence")
            if evidence == "rights_holder_supplied_file" and not (spec.get("issuer") and artifact):
                raise ValueError("rights_holder_supplied_file needs both issuer and artifact")
            if evidence == "own_content" and not str(spec.get("declaration") or "").strip():
                raise ValueError("own_content needs a declaration")
            cid = import_local(
                ctx, video, category=str(spec.get("category")), evidence_type=str(evidence),
                reviewer=str(spec.get("reviewer") or ""), declaration=spec.get("declaration"),
                issuer=spec.get("issuer"), artifact=artifact,
                usage_restriction=spec.get("usage_restriction") or "private_research_only",
                title=spec.get("title"))
            result["registered"].append({"file": video.name, "candidate_id": cid})
        except (ValueError, PipelineError) as exc:
            result["problems"].append(f"{video.name}: {exc}")
    return result


def import_frame_set(ctx: Context, folder: str | Path, *, category: str, license_file: str | Path,
                     reviewer: str, source: str | None = None, title: str | None = None) -> dict[str, Any]:
    """Import an existing set of frames. The stored license text is required as evidence.

    The license is read from the text itself and checked against the license
    table; a no-derivatives or unrecognised license is refused.
    """
    from .eligibility.licenses import detect_license_from_text, terms_for

    folder, license_file = Path(folder).resolve(), Path(license_file).resolve()
    if not is_category(category):
        raise PipelineError(f"unknown category {category!r}")
    if not reviewer.strip():
        raise PipelineError("a reviewer identity is required")
    if not license_file.is_file():
        raise PipelineError("the license text file is required as evidence and was not found")
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if folder.is_dir() else []
    if not images:
        raise PipelineError(f"no .jpg or .png frames found in {folder}")
    key = detect_license_from_text(license_file.read_text(encoding="utf-8", errors="replace"))
    terms = terms_for(key)
    if terms.content_permission != m.GRANTED:
        raise PipelineError(
            f"the license text was read as '{key}', which does not establish that the frames may be used "
            "(no-derivatives and unrecognised licenses are treated as unknown); nothing was imported")
    hashes = [sha256_file(p) for p in images]
    set_id = hashlib.sha256("".join(sorted(hashes)).encode("ascii")).hexdigest()
    cand = {
        "platform": "frame_set", "platform_video_id": set_id, "url": f"frame-set:{folder.name}",
        "title": title or folder.name, "uploader": source, "uploader_id": source,
        "license_raw": license_file.name, "license_normalized": key, "restrictions": [],
        "raw_metadata": {"source_folder": str(folder), "frames": len(images)},
    }
    repo = ctx.repo
    with repo.tx():
        cid, _ = repo.upsert_candidate(cand, query="frame set import", category=category, search_method="manual")
        if repo.get_candidate(cid)["state"] == m.PROCESSED:
            return {"candidate_id": cid, "frames": 0, "license": key, "already_imported": True}
        art_hash = sha256_file(license_file)
        dest = ctx.layout.evidence / f"{art_hash[:16]}_{license_file.name}"
        if not dest.exists():
            shutil.copyfile(license_file, dest)
        row = dict(repo.get_candidate(cid))
        if not any(e["evidence_type"] == "stored_license_text" for e in repo.evidence_for(row)):
            repo.add_evidence({
                "candidate_id": cid, "kind": "both", "evidence_type": "stored_license_text",
                "platform": "frame_set", "method": "local_import", "created_by": reviewer.strip(),
                "artifact_path": dest.name, "artifact_sha256": art_hash, "issued_at": utcnow(),
                "detail": {"license": key, "source": source},
            })
        decision = policy.evaluate(row, repo.evidence_for(row), evidence_root=ctx.layout.evidence)
        decision_id = repo.add_decision(cid, decision, POLICY_VERSION)
        if decision.result != m.ELIGIBLE:
            repo.set_candidate_state(cid, decision.result, "; ".join(decision.reasons)[:500])
            return {"candidate_id": cid, "frames": 0, "license": key, "state": decision.result,
                    "reasons": list(decision.reasons)}
        frame_dir = ctx.layout.frame_dir(category, cid)
        frame_dir.mkdir(parents=True, exist_ok=True)
        for state in (m.ELIGIBLE, m.ACQUISITION_IN_PROGRESS, m.DOWNLOADED):
            repo.set_candidate_state(cid, state, "frame set import")
        repo.upsert_video({
            "video_id": cid, "decision_id": decision_id, "acquisition_method": "frame_set_import",
            "file_path": ctx.layout.rel(frame_dir), "file_size_bytes": sum(p.stat().st_size for p in images),
            "sha256": set_id, "validation_status": "valid", "acquired_at": utcnow(),
        })
        for index, (src, digest) in enumerate(zip(images, hashes)):
            fid = frame_id(cid, index)
            target = frame_dir / f"{fid}{src.suffix.lower()}"
            shutil.copyfile(src, target)                      # the original is left untouched
            repo.upsert_frame({"frame_id": fid, "video_id": cid, "timestamp_ms": index,
                               "sampling_mode": "imported", "image_path": ctx.layout.rel(target),
                               "image_sha256": digest})
        repo.update_video(cid, extraction_status="completed", extraction_seconds=0.0)
        repo.set_candidate_state(cid, m.PROCESSED, "frame set import")
    return {"candidate_id": cid, "frames": len(images), "license": key,
            "usage_restriction": terms.usage_restriction}


def draft_requests(ctx: Context, *, top: int = 10, purpose: str | None = None, sender: str | None = None,
                   share_publicly: bool = False) -> dict[str, Any]:
    from .review.requests import write_request_drafts

    return write_request_drafts(ctx.repo, ctx.layout, top=top, purpose=purpose, sender=sender,
                                share_publicly=share_publicly)


# --- ranking and eligibility ----------------------------------------------


def rank(ctx: Context) -> int:
    with _job(ctx, "rank") as job:
        n = rank_all(ctx.repo, weights=ctx.cfg.ranking.weights,
                     ideal_duration=tuple(ctx.cfg.ranking.ideal_duration_seconds))
        job.summary = {"ranked": n}
    return n


def eligibility(ctx: Context) -> dict[str, int]:
    """Evaluate the permission gate for every candidate that has not been acquired."""
    stats = {m.ELIGIBLE: 0, m.PENDING_REVIEW: 0, m.REJECTED: 0, "unchanged": 0}
    with _job(ctx, "eligibility") as job:
        for row in ctx.repo.list_candidates([m.DISCOVERED, m.PENDING_REVIEW, m.ELIGIBLE]):
            cand = dict(row)
            cid = cand["candidate_id"]
            decision = policy.evaluate(cand, ctx.repo.evidence_for(cand), evidence_root=ctx.layout.evidence)
            latest = ctx.repo.latest_decision(cid)
            same = (
                latest is not None and latest["result"] == decision.result
                and latest["content_permission"] == decision.content_permission
                and latest["method_permission"] == decision.method_permission
                and json.loads(latest["evidence_ids"]) == list(decision.evidence_ids)
                and latest["policy_version"] == POLICY_VERSION
            )
            with ctx.repo.tx():
                if not same:
                    ctx.repo.add_decision(cid, decision, POLICY_VERSION)
                if cand["state"] != decision.result:
                    ctx.repo.set_candidate_state(cid, decision.result, "; ".join(decision.reasons)[:500])
                elif same:
                    stats["unchanged"] += 1
            stats[decision.result] += 1
        job.summary = stats
    ctx.report(log=f"permissions | {stats[m.ELIGIBLE]} eligible, {stats[m.PENDING_REVIEW]} pending review, "
                   f"{stats[m.REJECTED]} rejected")
    return stats


# --- acquisition ----------------------------------------------------------


def acquire(ctx: Context, *, max_videos: int | None = None,
            category_limits: dict[str, int] | None = None) -> dict[str, int]:
    cfg = ctx.cfg
    acq = cfg.acquisition
    limits = category_limits if category_limits is not None else (acq.max_videos_per_category or None)
    ffprobe, ffmpeg = ctx.tool("ffprobe"), ctx.tool("ffmpeg")

    def client_factory() -> httpx.Client:
        return httpx.Client(timeout=httpx.Timeout(acq.timeout_seconds, connect=30),
                            headers={"User-Agent": cfg.search.user_agent})

    backends: dict[str, Any] = {
        "official_direct": DirectBackend(client_factory, max_bytes=acq.max_video_mb * 1024 * 1024),
        "local_import": LocalBackend(),
    }
    if acq.backends.get("ytdlp"):
        backends["ytdlp"] = YtDlpBackend(
            max_bytes=acq.max_video_mb * 1024 * 1024, clip_seconds=acq.ytdlp_clip_seconds,
            max_height=acq.ytdlp_max_height, ffmpeg=ffmpeg)
    manager = AcquisitionManager(
        ctx.repo, ctx.layout, backends=backends, enabled_backends=acq.backends,
        retry_policy=ctx.retry_policy(), rate_limit_per_minute=acq.rate_limit_per_minute,
        concurrency=acq.concurrency, max_total_bytes=cfg.storage.max_total_gb * 1e9,
        min_free_bytes=cfg.storage.min_free_gb * 1e9, min_duration=acq.min_duration_seconds,
        max_duration=acq.max_duration_seconds, ffprobe=ffprobe, ffmpeg=ffmpeg,
        max_videos=max_videos or acq.max_videos_per_run,
        max_per_uploader=acq.max_videos_per_uploader,
        category_limits=limits,
        allow_partial_category_match=acq.allow_partial_category_match,
        reporter=ctx.report,
    )
    with _job(ctx, "acquire") as job:
        stats = manager.run(job.id)
        job.summary = stats
    return stats


# --- frames ---------------------------------------------------------------


def _register_frames(ctx: Context, video_id: str, category: str, mode: str,
                     frames: list[tuple[int, Path]]) -> int:
    dest_dir = ctx.layout.frame_dir(category, video_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with ctx.repo.tx():
        for timestamp_ms, tmp in frames:
            fid = frame_id(video_id, timestamp_ms)
            dest = dest_dir / f"{fid}{tmp.suffix}"
            os.replace(tmp, dest)
            ctx.repo.upsert_frame({
                "frame_id": fid, "video_id": video_id, "timestamp_ms": timestamp_ms, "sampling_mode": mode,
                "image_path": ctx.layout.rel(dest), "image_sha256": sha256_file(dest),
            })
            count += 1
    return count


def extract(ctx: Context, *, stop_after_segments: int | None = None) -> dict[str, Any]:
    """Extract frames from validated videos. Resumes from each video's checkpoint.

    stop_after_segments exists so tests can simulate an interruption.
    """
    ex = ctx.cfg.extraction
    extractor = FrameExtractor(ctx.tool("ffmpeg"), image_format=ex.image_format,
                               jpeg_quality=ex.jpeg_quality, max_side=ex.max_side)
    stats = {"videos": 0, "frames": 0, "failed": 0, "partial": 0, "resumed": 0}
    job_budget = ex.max_frames_per_job
    segments_done = 0
    with _job(ctx, "extract") as job:
        videos = ctx.repo.fetchall(
            """SELECT v.*, c.primary_category FROM videos v JOIN candidates c ON c.candidate_id = v.video_id
               WHERE v.validation_status = 'valid' AND v.extraction_status IN ('not_started','in_progress')
               ORDER BY v.video_id"""
        )
        for index, v in enumerate(videos):
            if job_budget <= 0:
                ctx.repo.add_event(job.id, "skip", item_id=v["video_id"], category="job_frame_limit",
                                   detail="per-job frame limit reached")
                continue
            vid, category = v["video_id"], v["primary_category"]
            cand_row = ctx.repo.get_candidate(vid)
            title = ((cand_row["title"] if cand_row is not None else None) or vid)[:70]
            ctx.report(sub="Extracting frames", done=index, total=len(videos), item=title)
            video_path = ctx.layout.abs(v["file_path"])
            tmp_dir = ctx.layout.frame_tmp / vid
            started = time.monotonic()
            existing = ctx.repo.scalar("SELECT COUNT(*) FROM frames WHERE video_id = ?", (vid,)) or 0
            budget = min(ex.max_frames_per_video - existing, job_budget)
            errors: list[str] = []
            produced = 0
            if v["extraction_status"] == "in_progress":
                stats["resumed"] += 1
                ctx.repo.add_event(job.id, "resume", item_id=vid, category="extraction",
                                   detail=f"resuming from {v['extraction_checkpoint_ms'] or 0} ms")
            ctx.repo.update_video(vid, extraction_status="in_progress")
            interrupted = False
            if ex.mode == "fixed":
                duration = v["duration_seconds"] or 0.0
                position = (v["extraction_checkpoint_ms"] or 0) / 1000.0
                while budget > 0 and (position < duration or duration == 0.0):
                    span = ex.segment_seconds if duration else None
                    seg = extractor.extract_fixed(video_path, tmp_dir, interval=ex.interval_seconds,
                                                  start=position, duration=span, limit=budget)
                    n = _register_frames(ctx, vid, category, "fixed", seg.frames)
                    produced += n
                    budget -= n
                    if seg.error:
                        errors.append(f"at {position:.0f}s: {seg.error}")
                    if duration == 0.0:
                        break
                    position += ex.segment_seconds
                    ctx.report(item=f"{title} | {min(position, duration):.0f}s of {duration:.0f}s, "
                                    f"{produced} frames so far")
                    ctx.repo.update_video(vid, extraction_checkpoint_ms=int(position * 1000))
                    segments_done += 1
                    if stop_after_segments is not None and segments_done >= stop_after_segments:
                        interrupted = True
                        break
            elif ex.mode == "scene":
                seg = extractor.extract_scene(video_path, tmp_dir, threshold=ex.scene_threshold, limit=budget)
                produced += _register_frames(ctx, vid, category, "scene", seg.frames)
                if seg.error:
                    errors.append(seg.error)
            else:
                seg = extractor.extract_motion(video_path, tmp_dir, threshold=ex.motion_threshold,
                                               analysis_fps=ex.motion_analysis_fps,
                                               min_gap_seconds=ex.interval_seconds, limit=budget)
                produced += _register_frames(ctx, vid, category, "motion", seg.frames)
                if seg.error:
                    errors.append(seg.error)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            elapsed = (v["extraction_seconds"] or 0.0) + (time.monotonic() - started)
            job_budget -= produced
            stats["frames"] += produced
            if interrupted:
                ctx.repo.update_video(vid, extraction_seconds=elapsed)
                raise KeyboardInterrupt("extraction stopped by stop_after_segments")
            total = existing + produced
            if total == 0:
                status = "failed"
                stats["failed"] += 1
            elif errors:
                status = "partial"
                stats["partial"] += 1
            else:
                status = "completed"
            ctx.repo.update_video(vid, extraction_status=status, extraction_seconds=elapsed,
                                  extraction_error="; ".join(errors)[:1000] if errors else None)
            if errors:
                ctx.repo.add_event(job.id, "failure", item_id=vid, category="extraction",
                                   detail="; ".join(errors)[:500])
            if status in ("completed", "partial"):
                ctx.repo.set_candidate_state(vid, m.PROCESSED, None)
                if not ctx.cfg.acquisition.retain_source_videos and video_path.is_file():
                    # Frames are extracted, so the source is no longer needed. The checksum, the
                    # frame timestamps and the decision that justified the fetch stay on record.
                    video_path.unlink()
                    ctx.repo.update_video(vid, source_deleted_at=utcnow())
            stats["videos"] += 1
            ctx.report(log=f"frames | {title} -> {produced} frames ({status})")
        job.summary = stats
    return stats


def filter_frames(ctx: Context, *, redo: bool = False) -> dict[str, int]:
    q = ctx.cfg.quality
    where = "" if redo else "WHERE f.quality_outcome = 'not_evaluated'"
    rows = ctx.repo.fetchall(
        f"""SELECT f.frame_id, f.image_path, f.video_id, c.primary_category FROM frames f
            JOIN candidates c ON c.candidate_id = f.video_id {where} ORDER BY f.frame_id"""
    )
    stats = {m.Q_ACCEPTED: 0, m.Q_REJECTED: 0, m.Q_QUARANTINE: 0}
    with _job(ctx, "filter") as job:
        for start in range(0, len(rows), 200):
            ctx.report(sub="Checking image quality", done=start, total=len(rows),
                       item=f"{stats[m.Q_ACCEPTED]} kept, {stats[m.Q_REJECTED]} rejected so far")
            with ctx.repo.tx():
                for r in rows[start:start + 200]:
                    group = category_info(r["primary_category"])[1]
                    path = ctx.layout.abs(r["image_path"])
                    fq = evaluate_frame(path, blur_min=q.blur_min[group], brightness_min=q.brightness_min,
                                        brightness_max=q.brightness_max, contrast_min=q.contrast_min,
                                        min_height=q.min_height[group])
                    new_path = None
                    if fq.outcome == m.Q_QUARANTINE and path.is_file() \
                            and ctx.layout.frame_quarantine not in path.parents:
                        target_dir = ctx.layout.frame_quarantine / r["video_id"]
                        target_dir.mkdir(parents=True, exist_ok=True)
                        target = target_dir / path.name
                        shutil.move(str(path), str(target))
                        new_path = ctx.layout.rel(target)
                    ctx.repo.set_frame_quality(
                        r["frame_id"], outcome=fq.outcome, metrics=fq.metrics,
                        results=[x.as_dict() for x in fq.results], image_path=new_path,
                        width=fq.width, height=fq.height, phash=fq.phash)
                    stats[fq.outcome] += 1
        job.summary = stats
    ctx.report(log=f"quality | {stats[m.Q_ACCEPTED]} frames kept, {stats[m.Q_REJECTED]} rejected, "
                   f"{stats[m.Q_QUARANTINE]} quarantined")
    return stats


def dedup(ctx: Context) -> dict[str, int]:
    d = ctx.cfg.dedup
    embedder = None
    if d.embedding.enabled:
        if d.embedding.backend == "open_clip":
            from .dedup.embedding import OpenClipEmbedder

            embedder = OpenClipEmbedder(d.embedding.model, d.embedding.pretrained)
        else:
            from .dedup.embedding import DescriptorEmbedder

            embedder = DescriptorEmbedder()
    with _job(ctx, "dedup") as job:
        stats = run_dedup(ctx.repo, ctx.layout, phash_max_distance=d.phash_max_distance,
                          temporal_min_gap_seconds=d.temporal_min_gap_seconds,
                          temporal_phash_distance=d.temporal_phash_distance,
                          embedder=embedder, min_cosine=d.embedding.min_cosine)
        job.summary = stats
    ctx.report(log="duplicates | " + ", ".join(f"{k} {v}" for k, v in stats.items() if v))
    return stats


# SQL: the candidate (alias c) is not a free-text topic.
_NOT_TOPIC = "c.primary_category NOT LIKE 'topic!_%' ESCAPE '!'"


def screen(ctx: Context, *, screener=None, only_selected: bool = False) -> dict[str, int]:
    """Optional model screening. Stores detections as evidence and may set candidate_positive."""
    s = ctx.cfg.screening
    if screener is None:
        if not s.enabled:
            return {"screened": 0, "skipped_disabled": 1}
        from .screening.yolo_adapter import YoloScreener

        screener = YoloScreener(s.model_path, confidence=s.confidence, device=s.device)
        if s.veto_model_path is not None and Path(s.veto_model_path).is_file():
            from .screening.veto import VetoScreener

            screener = VetoScreener(screener, s.veto_model_path, confidence=s.veto_confidence,
                                    iou=s.veto_iou, device=s.device)
    where = "f.quality_outcome = 'accepted'"
    if only_selected:
        where += " AND f.in_primary_selection = 1"
    rows = ctx.repo.fetchall(
        f"""SELECT f.frame_id, f.image_path FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
            WHERE {where} AND {_NOT_TOPIC}
            AND NOT EXISTS (SELECT 1 FROM screening_results s WHERE s.frame_id = f.frame_id
                            AND s.model_name = ? AND s.model_version = ?) ORDER BY f.frame_id""",
        (screener.name, screener.version),
    )
    stats = {"screened": 0, "candidate_positive": 0}
    with _job(ctx, "screen") as job:
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            ctx.report(sub="Detecting objects (YOLO)", done=start, total=len(rows),
                       item=f"{stats['candidate_positive']} frames with a weapon-class box so far")
            detections = screener.screen([ctx.layout.abs(r["image_path"]) for r in batch])
            with ctx.repo.tx():
                for r, dets in zip(batch, detections):
                    ctx.repo.add_screening(r["frame_id"], screener.name, screener.version, dets)
                    stats["screened"] += 1
                    if automated_hint(dets) == m.CANDIDATE_POSITIVE:
                        stats["candidate_positive"] += ctx.repo.set_automated_verification(
                            r["frame_id"], m.CANDIDATE_POSITIVE)
        job.summary = stats
    return stats


def second_opinion(ctx: Context, *, screener=None) -> dict[str, int]:
    """Run a different detector over the kept frames and store its boxes apart from the primary ones.

    The agreement between the two is reported per category. It is a cross-check, not ground truth:
    two detectors agreeing raises confidence, and one missing a box proves little.
    """
    s = ctx.cfg.screening
    if screener is None:
        if not s.second_opinion_model_path:
            return {"skipped_not_configured": 1}
        from .screening.yolo_adapter import YoloScreener

        screener = YoloScreener(s.second_opinion_model_path, confidence=0.15, device=s.device)
    rows = ctx.repo.fetchall(
        f"""SELECT f.frame_id, f.image_path FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.in_primary_selection = 1 AND {_NOT_TOPIC}
           AND NOT EXISTS (SELECT 1 FROM second_opinion o WHERE o.frame_id = f.frame_id
                           AND o.model_name = ? AND o.model_version = ?) ORDER BY f.frame_id""",
        (screener.name, screener.version))
    done = 0
    with _job(ctx, "second_opinion") as job:
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            dets = screener.screen([ctx.layout.abs(r["image_path"]) for r in batch])
            with ctx.repo.tx():
                for r, d in zip(batch, dets):
                    ctx.repo.add_second_opinion(r["frame_id"], screener.name, screener.version, d)
                    done += 1
        job.summary = {"checked": done}
    return {"checked": done}


CCTV_CATEGORIES = ("cctv_weapon_positive", "cctv_hard_negative")


def scene_gate(ctx: Context, *, gate=None) -> dict[str, int]:
    """Score kept-quality frames of the CCTV categories for "looks like camera footage"."""
    s = ctx.cfg.screening
    if not s.scene_gate_enabled and gate is None:
        return {"skipped_disabled": 1}
    rows = ctx.repo.fetchall(
        """SELECT f.frame_id, f.image_path FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.quality_outcome = 'accepted' AND c.primary_category IN (?, ?)
             AND NOT EXISTS (SELECT 1 FROM scene_scores x WHERE x.frame_id = f.frame_id AND x.model = ?)
           ORDER BY f.frame_id""",
        (*CCTV_CATEGORIES, (gate.name if gate else f"open_clip:{s.scene_gate_model}:{s.scene_gate_pretrained}")))
    if not rows:
        return {"scored": 0}
    if gate is None:
        from .screening.scene import SceneGate

        gate = SceneGate(s.scene_gate_model, s.scene_gate_pretrained, device=s.device)
    stats = {"scored": 0, "below_threshold": 0}
    with _job(ctx, "scene_gate") as job:
        for start in range(0, len(rows), 64):
            chunk = rows[start:start + 64]
            ctx.report(sub="Camera-footage check (CCTV)", done=start, total=len(rows),
                       item=f"{stats['below_threshold']} frames below the threshold so far")
            probs = gate.score([ctx.layout.abs(r["image_path"]) for r in chunk])
            with ctx.repo.tx():
                for r, p in zip(chunk, probs):
                    ctx.repo.add_scene_score(r["frame_id"], gate.name, p)
                    stats["scored"] += 1
                    stats["below_threshold"] += p < s.scene_gate_threshold
        job.summary = stats
    return stats


def relevance(ctx: Context, *, force: bool = False) -> dict[str, int]:
    """Scene relevance from screening evidence: keep frames that show a person.

    This is a selection aid, not a label. A frame set aside here stays on disk
    and in the manifest with its reason; it is only left out of the selection.
    """
    stats = {"relevant": 0, "not_relevant": 0, "not_evaluated": 0}
    scr = ctx.cfg.screening
    strict = scr.require_weapon_object_in_weapon_categories
    if not (scr.keep_only_frames_with_person or strict or force):
        return {"skipped_disabled": 1}
    rows = ctx.repo.fetchall(
        """SELECT f.frame_id, f.width, f.height, c.primary_category AS category, c.category_match,
                  c.platform,
                  (SELECT x.camera_prob FROM scene_scores x WHERE x.frame_id = f.frame_id
                   ORDER BY x.scored_at DESC LIMIT 1) AS camera_prob,
                  (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                   ORDER BY s.screened_at DESC LIMIT 1) AS detections,
                  (SELECT s.model_version FROM screening_results s WHERE s.frame_id = f.frame_id
                   ORDER BY s.screened_at DESC LIMIT 1) AS model
           FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.quality_outcome = 'accepted'"""
    )
    weapon_categories = {"cctv_weapon_positive", "ordinary_weapon_positive", "auxiliary_movie"}
    with _job(ctx, "relevance") as job:
        with ctx.repo.tx():
            for r in rows:
                if m.is_topic(r["category"]):
                    continue            # no object rule applies to a free-text topic: left not_evaluated
                weak = r["category_match"] == "partial" and strict and r["category"] in weapon_categories
                if (r["category_match"] == "mismatch" or weak) and r["platform"] != "local":
                    ctx.repo.set_frame_relevance(
                        r["frame_id"], "not_relevant",
                        "the source video's title and description do not fit its category (metadata check)")
                    stats["not_relevant"] += 1
                    continue
                if r["detections"] is None:
                    ctx.repo.set_frame_relevance(r["frame_id"], "not_evaluated", "frame was not screened")
                    stats["not_evaluated"] += 1
                    continue
                if (scr.scene_gate_enabled and r["category"] in CCTV_CATEGORIES and r["camera_prob"] is not None
                        and r["camera_prob"] < scr.scene_gate_threshold):
                    ctx.repo.set_frame_relevance(
                        r["frame_id"], "not_relevant",
                        f"does not look like camera footage (CLIP score {r['camera_prob']:.2f} below "
                        f"{scr.scene_gate_threshold})")
                    stats["not_relevant"] += 1
                    continue
                dets = json.loads(r["detections"])
                limit = scr.cctv_max_gun_box_fraction
                if limit and r["category"] == "cctv_weapon_positive" and r["width"] and r["height"]:
                    guns = [d for d in dets if str(d["class"]).lower() in POTENTIAL_WEAPON_CLASSES]
                    persons = [d for d in dets if str(d["class"]).lower() in PERSON_CLASSES]
                    frame_area = r["width"] * r["height"]
                    if guns and not persons and all(
                            (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) > limit * frame_area
                            for d in guns):
                        ctx.repo.set_frame_relevance(
                            r["frame_id"], "not_relevant",
                            f"every gun box covers more than {int(limit * 100)}% of the frame and no person "
                            "is detected: the detector is reacting to the whole scene")
                        stats["not_relevant"] += 1
                        continue
                s = summarize(dets)
                if strict and r["category"] in weapon_categories:
                    # Detectors miss weapons, so this also sets aside frames that do contain one.
                    if s["potential_weapon_objects"]:
                        status = "relevant"
                        reason = f"{', '.join(s['potential_weapon_objects'])} detected by {r['model']}"
                    else:
                        status, reason = "not_relevant", f"no weapon-class object detected by {r['model']}"
                elif r["category"] in ("cctv_hard_negative", "ordinary_hard_negative") and s["potential_weapon_objects"]:
                    # A frame the detector sees a gun in is not a hard negative. This only sets such a
                    # frame aside; a frame with no detection is never labelled negative because of that.
                    status = "not_relevant"
                    reason = f"{', '.join(s['potential_weapon_objects'])} detected by {r['model']}; not a hard negative"
                elif s["persons"]:
                    status, reason = "relevant", f"{s['persons']} person(s) detected by {r['model']}"
                elif s["potential_weapon_objects"]:
                    status, reason = "relevant", "potential-weapon object detected by " + str(r["model"])
                else:
                    status, reason = "not_relevant", f"no person detected by {r['model']}"
                ctx.repo.set_frame_relevance(r["frame_id"], status, reason)
                stats[status] += 1
        job.summary = stats
    ctx.report(log=f"relevance | {stats.get('relevant', 0)} frames kept, {stats.get('not_relevant', 0)} set aside")
    return stats


# --- review, organise, evaluate -------------------------------------------


def review_export(ctx: Context) -> int:
    return export_queue(ctx.repo, ctx.layout.annotations / "review_queue.csv")


def review_import(ctx: Context, csv_path: str | Path) -> dict[str, object]:
    with _job(ctx, "review_import") as job:
        result = import_reviews(ctx.repo, Path(csv_path))
        job.summary = {"applied": result["applied"], "problems": len(result["problems"])}
    return result


def organize(ctx: Context, *, purpose: str = "private_research") -> dict[str, Any]:
    with _job(ctx, "organize") as job:
        summary = exporter.export_all(ctx.repo, ctx.layout, purpose=purpose)
        summary["review_queue"] = review_export(ctx)
        splits = write_splits(ctx.repo, ctx.layout)
        summary["splits"] = {k: len(v["videos"]) for k, v in splits["splits"].items()}
        job.summary = summary
    return summary


def evaluation_targets(ctx: Context) -> dict[str, Any]:
    """The per-category goals the evaluation reports against."""
    acq = ctx.cfg.acquisition
    categories = [c for c, qs in ctx.cfg.queries.items() if qs] or sorted(acq.max_videos_per_category)
    return {"categories": categories, "videos_per_category": dict(acq.max_videos_per_category),
            "min_usable_frames": acq.min_usable_frames_per_category}


def usable_frames_by_category(ctx: Context) -> dict[str, int]:
    return {r[0]: r[1] for r in ctx.repo.fetchall(
        """SELECT c.primary_category, COUNT(*) FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.in_primary_selection = 1 GROUP BY 1""")}


def videos_by_category(ctx: Context) -> dict[str, int]:
    return {r[0]: r[1] for r in ctx.repo.fetchall(
        """SELECT c.primary_category, COUNT(*) FROM videos v JOIN candidates c ON c.candidate_id = v.video_id
           WHERE v.validation_status = 'valid' GROUP BY 1""")}


def topup(ctx: Context, *, categories: list[str], min_frames: int, rounds: int, step: int,
          hard_cap: int | None = None) -> dict[str, Any]:
    """Fetch a few more videos for categories that are short of usable frames.

    Each round raises the video limit of the short categories by `step` and freezes
    the others, then runs the frame stages again. It stops when every category has
    enough, when a round downloads nothing (no eligible candidate is left), or after
    `rounds` rounds. A category stops at `hard_cap` videos, and nothing goes past the storage limits.
    """
    log: list[dict[str, Any]] = []
    for n in range(1, rounds + 1):
        usable = usable_frames_by_category(ctx)
        have = videos_by_category(ctx)
        short = [c for c in categories if usable.get(c, 0) < min_frames
                 and (hard_cap is None or have.get(c, 0) < hard_cap)]
        if not short:
            break
        limits = {}
        # Every category that has videos or a configured limit is frozen unless it is short.
        for c in {*CATEGORIES, *have, *categories, *ctx.cfg.acquisition.max_videos_per_category}:
            want = have.get(c, 0) + (step if c in short else 0)
            limits[c] = min(want, hard_cap) if (hard_cap is not None and c in short) else want
        ctx.report(log=f"=== Top-up round {n}: still short of {min_frames} frames: "
                       + ", ".join(f"{c} ({usable.get(c, 0)})" for c in short) + " ===")
        stats = acquire(ctx, category_limits=limits)
        ctx.report(log=f"top-up | round {n} downloaded {stats['downloaded']} more videos")
        log.append({"round": n, "short_categories": short, "downloaded": stats["downloaded"]})
        if not stats["downloaded"]:
            break
        extract(ctx)
        filter_frames(ctx)
        screen(ctx)
        scene_gate(ctx)
        relevance(ctx)
        dedup(ctx)
    return {"rounds": log, "usable_frames": usable_frames_by_category(ctx),
            "videos": videos_by_category(ctx)}


def audit_frames(ctx: Context) -> dict[str, Any]:
    """Re-check every kept frame on disk before the final version is built.

    The file must exist, still match its recorded checksum and size, decode, and pass the same
    quality filters it passed when it was selected. Predicted boxes must lie inside the image. A frame
    that fails is set aside from the selection with the reason; nothing is deleted. The result is
    measured on the frames themselves; it is not an accuracy figure (these frames have no labels).
    """
    import statistics

    q = ctx.cfg.quality
    rows = ctx.repo.fetchall(
        """SELECT f.frame_id, f.video_id, f.image_path, f.image_sha256, f.width, f.height, f.phash,
                  c.primary_category AS category,
                  (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                   ORDER BY s.screened_at DESC LIMIT 1) AS detections
           FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.in_primary_selection = 1 ORDER BY f.frame_id""")
    failed: list[dict[str, str]] = []
    per: dict[str, dict[str, Any]] = {}
    box_issues = 0
    person_names = {"person", "man", "woman", "boy", "girl"}
    gun_names = ("gun", "handgun", "rifle", "shotgun", "weapon")
    with _job(ctx, "audit") as job:
        for r in rows:
            cat = r["category"]
            e = per.setdefault(cat, {"frames": 0, "passed": 0, "blur": [], "brightness": [], "contrast": [],
                                     "short_side": [], "with_person_box": 0, "with_gun_box": 0,
                                     "with_no_box": 0, "gun_conf": [], "phashes": []})
            e["frames"] += 1
            path = ctx.layout.abs(r["image_path"])
            reason = None
            if not path.is_file():
                reason = "file is missing"
            elif r["image_sha256"] and hashlib.sha256(path.read_bytes()).hexdigest() != r["image_sha256"]:
                reason = "file no longer matches its recorded checksum"
            else:
                group = category_info(cat)[1]
                fq = evaluate_frame(path, blur_min=q.blur_min[group], brightness_min=q.brightness_min,
                                    brightness_max=q.brightness_max, contrast_min=q.contrast_min,
                                    min_height=q.min_height[group])
                if fq.outcome != m.Q_ACCEPTED:
                    names = [x.filter_name for x in fq.results if x.decision != m.Q_ACCEPTED]
                    reason = "fails the quality check: " + ", ".join(names or [fq.outcome])
                elif (r["width"], r["height"]) != (fq.width, fq.height):
                    reason = "image size differs from the recorded size"
                else:
                    for k in ("blur", "brightness", "contrast"):
                        if fq.metrics.get(k) is not None:
                            e[k].append(float(fq.metrics[k]))
                    e["short_side"].append(min(fq.width, fq.height))
            if reason:
                failed.append({"frame_id": r["frame_id"], "category": cat, "reason": reason})
                continue
            e["passed"] += 1
            dets = json.loads(r["detections"]) if r["detections"] else []
            names = {str(d["class"]).lower() for d in dets}
            e["with_person_box"] += bool(names & person_names)
            gun = [d for d in dets if str(d["class"]).lower() in gun_names]
            e["with_gun_box"] += bool(gun)
            e["with_no_box"] += not dets
            e["gun_conf"] += [float(d["confidence"]) for d in gun]
            w, h = r["width"] or 0, r["height"] or 0
            for d in dets:
                x1, y1, x2, y2 = d["box"]
                if not (x2 > x1 and y2 > y1 and x1 >= -1 and y1 >= -1 and x2 <= w + 1 and y2 <= h + 1):
                    box_issues += 1
            if r["phash"]:
                e["phashes"].append(int(r["phash"], 16))
        near_pairs = 0
        for e in per.values():
            ph = e.pop("phashes")
            if len(ph) <= 3000:
                for i in range(len(ph)):
                    for j in range(i + 1, len(ph)):
                        if bin(ph[i] ^ ph[j]).count("1") <= 4:
                            near_pairs += 1
        med = lambda v: round(statistics.median(v), 2) if v else None  # noqa: E731
        categories = {}
        for cat, e in per.items():
            categories[cat] = {
                "frames": e["frames"], "passed": e["passed"],
                "median_sharpness": med(e["blur"]), "median_brightness": med(e["brightness"]),
                "median_contrast": med(e["contrast"]), "median_short_side_px": med(e["short_side"]),
                "frames_with_person_box": e["with_person_box"], "frames_with_gun_box": e["with_gun_box"],
                "frames_with_no_box": e["with_no_box"], "median_gun_confidence": med(e["gun_conf"]),
            }
        result = {
            "status": "evaluated", "date": utcnow(), "kept_frames": len(rows),
            "passed": len(rows) - len(failed), "failed": failed, "box_issues": box_issues,
            "near_duplicate_pairs_in_selection": near_pairs, "categories": categories,
            "basis": "Measured on the kept frames themselves: file integrity, image quality and box geometry. "
                     "These frames have no ground-truth labels, so this is not an accuracy figure.",
        }
        ctx.layout.reports.mkdir(parents=True, exist_ok=True)
        (ctx.layout.reports / "frame_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        job.summary = {"kept": len(rows), "passed": result["passed"], "failed": len(failed)}
    if failed:
        with ctx.repo.tx():
            for f in failed:
                ctx.repo.set_frame_relevance(f["frame_id"], "not_relevant", "failed final audit: " + f["reason"])
        dedup(ctx)
    return {"kept": len(rows), "passed": result["passed"], "failed": len(failed),
            "box_issues": box_issues, "near_duplicate_pairs": near_pairs}


def benchmark_detector(ctx: Context) -> dict[str, Any]:
    """Score the screening model on YouTube-GDD's held-out test split and attach the report."""
    from . import gdd

    s = ctx.cfg.screening
    if s.model_path is None or not Path(s.model_path).is_file():
        return {"status": "not_evaluated", "reason": "no detector model configured"}
    root = s.benchmark_images_root
    if root is None or not (Path(root) / "images").is_dir():
        return {"status": "not_evaluated", "reason": "the YouTube-GDD folder was not found"}
    digest = hashlib.sha256(Path(s.model_path).read_bytes()).hexdigest()[:12]
    out = ctx.layout.reports / "detector_benchmark.json"
    if out.is_file():
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            at = old["classes"]["gun"].get("at_operating_confidence", {})
            if old.get("model", {}).get("sha256_12") == digest and old.get("split") == "test" \
                    and abs(float(at.get("confidence", -1)) - s.confidence) < 1e-9:
                return {"status": "reused", "model": old["model"]["file"], "images": old["images"]}
        except (KeyError, ValueError, OSError):
            pass
    with _job(ctx, "benchmark") as job:
        report = gdd.benchmark(Path(s.model_path), Path(root), split="test", operating_conf=s.confidence)
        ctx.layout.reports.mkdir(parents=True, exist_ok=True)
        gdd.write_report(report, out)
        g = report["classes"]["gun"]
        job.summary = {"images": report["images"], "gun_ap50": g["ap50"]}
    return {"status": "evaluated", "images": report["images"], "gun_ap50": round(g["ap50"], 3),
            "person_ap50": round(report["classes"]["person"]["ap50"], 3)}


def evaluate(ctx: Context) -> dict[str, Any]:
    with _job(ctx, "evaluate"):
        pass
    bench = ctx.cfg.screening.benchmark_report
    if bench and Path(bench).is_file():
        # The measured accuracy of the detector that produced these boxes travels with the dataset.
        ctx.layout.reports.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bench, ctx.layout.reports / "detector_benchmark.json")
    ev = write_reports(ctx.repo, ctx.layout, targets=evaluation_targets(ctx))
    final = ctx.layout.root / "final_dataset"
    if final.is_dir():
        # The evaluation travels with the folder of usable frames.
        (final / "evaluation").mkdir(exist_ok=True)
        for name in ("summary.md", "dataset_evaluation.json", "dataset_summary.csv", "detector_benchmark.json"):
            src = ctx.layout.reports / name
            if src.is_file():
                shutil.copyfile(src, final / "evaluation" / name)
    return ev


def plan(ctx: Context) -> dict[str, Any]:
    """What a real run would do next, from current state. Used by dry runs."""
    repo = ctx.repo
    eligible = repo.list_candidates([m.ELIGIBLE])
    return {
        "candidates": repo.scalar("SELECT COUNT(*) FROM candidates"),
        "by_state": {r[0]: r[1] for r in repo.fetchall("SELECT state, COUNT(*) FROM candidates GROUP BY state")},
        "by_platform": {r[0]: r[1] for r in repo.fetchall(
            "SELECT platform, COUNT(*) FROM candidates GROUP BY platform")},
        "would_download": [
            {"candidate_id": c["candidate_id"], "platform": c["platform"], "title": c["title"],
             "score": c["metadata_score"], "license": c["license_normalized"],
             "duration_seconds": c["duration_seconds"]}
            for c in eligible
        ],
        "adapters": {r["adapter"]: r["last_result"] for r in repo.fetchall("SELECT * FROM adapter_status")},
    }


def run(ctx: Context, *, max_queries: int | None = None, max_videos: int | None = None,
        skip_discovery: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not skip_discovery:
        out["discover"] = discover(ctx, max_queries=max_queries)
    out["rank"] = rank(ctx)
    out["eligibility"] = eligibility(ctx)
    if ctx.dry_run:
        out["plan"] = plan(ctx)
        return out
    out["acquire"] = acquire(ctx, max_videos=max_videos)
    out["extract"] = extract(ctx)
    out["filter"] = filter_frames(ctx)
    out["screen"] = screen(ctx)
    out["relevance"] = relevance(ctx)
    out["dedup"] = dedup(ctx)
    out["organize"] = organize(ctx)
    evaluate(ctx)
    return out
