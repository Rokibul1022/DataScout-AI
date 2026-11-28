"""Local web front end. Standard library only; binds to 127.0.0.1.

One pipeline job runs at a time in a background thread. The page polls for
progress, then shows candidates, kept and set-aside frames, the evaluation,
and a download link for the packaged dataset.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
import threading
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from . import pipeline
from .config import KNOWN_PLATFORMS, find_tool, load_config, load_secrets
from .dataset.organizer import DatasetLayout
from .dataset.package import build_zip
from .discovery.query_planner import clean_query
from .logging_utils import redact
from .models import CATEGORIES, is_category, is_topic, topic_category, utcnow
from .screening.base import summarize

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}

# The four groups from the brief, plus ordinary hard negatives, which stock-footage and federated
# sources (Pixabay, PeerTube) serve.
CATEGORY_LABELS = {
    "cctv_weapon_positive": "A. CCTV weapon-positive footage",
    "ordinary_weapon_positive": "B. Ordinary-camera weapon-positive footage",
    "cctv_hard_negative": "C. Hard negatives (CCTV, no weapon)",
    "auxiliary_movie": "D. Auxiliary movie footage",
    "ordinary_hard_negative": "E. Hard negatives (ordinary and stock footage, no weapon)",
}

PLATFORM_NOTES = {
    "youtube": "Search. YouTube's terms do not permit downloading; results wait in pending review unless you "
               "authorize fetching with yt-dlp below, which accepts that risk for private research.",
    "vimeo": "Search only, and off by default: this token's scope returns no download links, so every "
             "result waits in pending review (649 of 649 in one run) and the search is slow.",
    "bilibili": "No official search API. yt-dlp's search is allowed (search.bilibili_ytdlp_search) but Bilibili "
                "refuses it with HTTP 412 without a browser session, which is never used. Paste Bilibili links "
                "into the video list instead.",
    "internet_archive": "Search and official download for openly licensed items.",
    "wikimedia_commons": "Needs a contact string in the config before it can run.",
    "pixabay": "Stock footage with an official download address; used for your own queries and ordinary hard "
               "negatives. Needs PIXABAY_API_KEY in .env. Private research only.",
    "peertube": "Federated search (SepiaSearch). Only videos with a licence and downloads enabled are "
                "usable. No login is used.",
}


class Job:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.dataset: str | None = None
        self.stage = ""
        self.step = 0
        self.steps = 0
        self.log: list[str] = []
        self.error: str | None = None
        self.started: str | None = None
        self.finished: str | None = None
        self.stage_labels: list[str] = []
        self.sub = {"label": "", "done": 0, "total": 0, "item": ""}

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {"running": self.running, "dataset": self.dataset, "stage": self.stage, "step": self.step,
                    "steps": self.steps, "log": list(self.log[-300:]), "error": self.error,
                    "started": self.started, "finished": self.finished,
                    "stages": list(self.stage_labels), "sub": dict(self.sub)}

    def say(self, text: str) -> None:
        with self.lock:
            self.log.append(redact(text))
            if len(self.log) > 3000:
                del self.log[:500]

    def update(self, *, sub: str | None = None, done: int | None = None, total: int | None = None,
               item: str | None = None, log: str | None = None) -> None:
        """Live progress from inside a stage: the bar under the stage, what it is on now, a log line."""
        with self.lock:
            if sub is not None:
                self.sub["label"] = sub
            if done is not None:
                self.sub["done"] = int(done)
            if total is not None:
                self.sub["total"] = int(total)
            if item is not None:
                self.sub["item"] = redact(str(item))[:240]
            if log is not None:
                self.log.append(redact(str(log)))
                if len(self.log) > 3000:
                    del self.log[:500]

    def reset_sub(self) -> None:
        with self.lock:
            self.sub = {"label": "", "done": 0, "total": 0, "item": ""}


class App:
    def __init__(self, data_base: Path, default_config: Path, env_file: Path | None) -> None:
        self.data_base = data_base
        self.default_config = default_config
        self.env_file = env_file
        self.job = Job()

    # --- helpers ----------------------------------------------------------

    def dataset_root(self, name: str) -> Path:
        if not NAME_RE.match(name or ""):
            raise ValueError("dataset name may use letters, digits, dot, dash and underscore only")
        return self.data_base / name

    def open_db(self, name: str) -> sqlite3.Connection | None:
        db = DatasetLayout(self.dataset_root(name)).db_path
        if not db.is_file():
            return None
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def defaults(self) -> dict[str, Any]:
        secrets = load_secrets(self.env_file)
        cfg = load_config(self.default_config)
        configured = {
            "youtube": bool(secrets.get("YOUTUBE_API_KEY")),
            "vimeo": bool(secrets.get("VIMEO_ACCESS_TOKEN")),
            "bilibili": bool(cfg.search.bilibili_ytdlp_search or cfg.search.ytdlp_search_fallback),
            "internet_archive": True,
            "wikimedia_commons": bool(cfg.search.contact),
            "pixabay": bool(secrets.get("PIXABAY_API_KEY")),
            "peertube": True,
        }
        model = cfg.screening.model_path
        return {
            "platforms": [{"name": p, "ready": configured[p], "note": PLATFORM_NOTES[p],
                           "default_on": p not in ("vimeo", "wikimedia_commons")} for p in KNOWN_PLATFORMS],
            "categories": sorted(CATEGORIES),
            "ui_categories": [{"name": c, "label": label, "queries": cfg.queries.get(c, []),
                               "videos": 5} for c, label in CATEGORY_LABELS.items()],
            "min_usable_frames": cfg.acquisition.min_usable_frames_per_category,
            "model_name": Path(model).name if model else None,
            "second_model_name": (Path(cfg.screening.second_opinion_model_path).name
                                  if cfg.screening.second_opinion_model_path else None),
            "benchmark_attached": bool(cfg.screening.benchmark_report and Path(cfg.screening.benchmark_report).is_file()),
            "ytdlp_installed": _module_available("yt_dlp"),
            "ffmpeg": bool(find_tool("ffmpeg") and find_tool("ffprobe")),
            "yolo_model": str(model) if model and Path(model).is_file() else None,
            "data_base": str(self.data_base),
            "datasets": self.list_datasets(),
        }

    def list_datasets(self) -> list[str]:
        if not self.data_base.is_dir():
            return []
        return sorted(p.name for p in self.data_base.iterdir()
                      if p.is_dir() and NAME_RE.match(p.name) and DatasetLayout(p).db_path.is_file())

    def stored_categories(self, name: str) -> set[str]:
        """The categories an existing dataset already holds."""
        conn = self.open_db(name)
        if conn is None:
            return set()
        try:
            return {r[0] for r in conn.execute("SELECT DISTINCT primary_category FROM candidates")}
        finally:
            conn.close()

    def topic_names(self, name: str) -> dict[str, str]:
        """category id -> the title the operator typed."""
        path = self.dataset_root(name) / "topics.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {k: str(v) for k, v in data.items() if is_topic(k)} if isinstance(data, dict) else {}

    # --- running a job ----------------------------------------------------

    def build_config(self, p: dict[str, Any], *, for_import: bool = False) -> tuple[str, dict[str, Any]]:
        name = str(p.get("name", "")).strip()
        root = self.dataset_root(name)

        def num(key: str, default: float, low: float, high: float) -> float:
            try:
                return min(high, max(low, float(p.get(key, default))))
            except (TypeError, ValueError):
                return default

        queries: dict[str, list[str]] = {}
        per_category: dict[str, int] = {}
        chosen: list[str] = []
        topics: dict[str, str] = {}                  # category id -> title
        blocks = p.get("topics") or []
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            raise ValueError("topics must be a list")
        if len(blocks) > 20:
            raise ValueError("at most 20 topics in one run")

        def read_topic(index: int) -> tuple[str, list[str]]:
            """(title, search queries) of one topic block; ("", []) when it is empty."""
            title = " ".join(str(blocks[index].get("name", "")).split())
            lines = list(dict.fromkeys(
                clean_query(q) for q in str(blocks[index].get("queries", "")).splitlines() if q.strip()))
            title = title or (lines[0] if lines else "")
            if len(title) > 300:
                raise ValueError("a topic name may have at most 300 characters")
            return title, lines

        def listed_category(value: Any) -> str:
            """The category of a video list or a local file: a weapon group, or "topic:<block number>"."""
            match = re.fullmatch(r"topic:(\d{1,2})", str(value))
            if match and int(match.group(1)) < len(blocks):
                title, _lines = read_topic(int(match.group(1)))
                if not title:
                    raise ValueError("name the topic these videos belong to")
                cid = topic_category(title)
                topics[cid] = title
                return cid
            if value in CATEGORIES:
                return str(value)
            raise ValueError("choose an intended category")

        curated = p.get("curated")
        has_list = isinstance(curated, dict) and bool(str(curated.get("text", "")).strip())
        list_category = import_category = None
        if for_import:
            import_category = listed_category(p.get("category"))
        else:
            requested = p.get("categories")
            if requested is None and blocks:
                requested = {}
            if not isinstance(requested, dict):
                raise ValueError("enter a query, or choose at least one category")
            for index in range(len(blocks)):
                title, lines = read_topic(index)
                if not title:
                    continue
                cid = topic_category(title)
                if cid in queries:
                    raise ValueError(f"two topics are both called {title!r}")
                # A topic with a name and no queries searches its name, unless it only holds the video list.
                if not lines and not (has_list and curated.get("category") == f"topic:{index}"):
                    lines = [clean_query(title)]
                if len(lines) > 300 or any(len(q) > 300 for q in lines):
                    raise ValueError(f"{title}: at most 300 queries of at most 300 characters")
                try:
                    count = int(blocks[index].get("videos", 5))
                except (TypeError, ValueError):
                    raise ValueError(f"{title}: videos must be a whole number") from None
                if not 1 <= count <= 50:
                    raise ValueError(f"{title}: videos must be between 1 and 50")
                queries[cid], per_category[cid], topics[cid] = lines, count, title
            for cat, spec in requested.items():
                if cat not in CATEGORY_LABELS or not isinstance(spec, dict) or not spec.get("enabled"):
                    continue
                lines = [q.strip() for q in str(spec.get("queries", "")).splitlines() if q.strip()]
                if not lines:
                    raise ValueError(f"{CATEGORY_LABELS[cat]}: enter at least one search query, or untick it")
                if len(lines) > 300 or any(len(q) > 300 for q in lines):
                    raise ValueError(f"{CATEGORY_LABELS[cat]}: at most 300 queries of at most 300 characters "
                                     f"(you entered {len(lines)})")
                try:
                    count = int(spec.get("videos", 5))
                except (TypeError, ValueError):
                    raise ValueError(f"{CATEGORY_LABELS[cat]}: videos must be a whole number") from None
                if not 1 <= count <= 50:
                    raise ValueError(f"{CATEGORY_LABELS[cat]}: videos must be between 1 and 50")
                queries[cat], per_category[cat] = lines, count
            if has_list:
                try:
                    cat = list_category = listed_category(curated.get("category"))
                except ValueError:
                    raise ValueError("choose the category or topic for your video list") from None
                lines = [x for x in str(curated["text"]).splitlines() if x.strip() and not x.strip().startswith("#")]
                if len(lines) > 200:
                    raise ValueError("at most 200 videos in a list")
                queries.setdefault(cat, [])
                per_category.setdefault(cat, min(50, max(1, len(lines))))
            if not queries:
                raise ValueError("enter a query, choose at least one category, or enter a video list")
            if any(not is_topic(c) for c in queries):
                per_category.setdefault("ambiguous_toy_weapon", 3)
            chosen = [x for x in (p.get("platforms") or []) if x in KNOWN_PLATFORMS]
            if not chosen and not any(queries.values()):
                chosen = ["youtube"]       # a list alone needs no search platform
            if not chosen:
                raise ValueError("choose at least one platform")

        run_categories = [import_category] if for_import else list(queries)
        topic_only = bool(run_categories) and all(is_topic(c) for c in run_categories)
        weapon_only = bool(run_categories) and not any(is_topic(c) for c in run_categories)
        stored = self.stored_categories(name)
        if (topic_only and any(not is_topic(c) for c in stored)) or (weapon_only and any(map(is_topic, stored))):
            raise ValueError(f"dataset {name!r} already holds the other kind of search (your own topics and "
                             "weapon categories use different checks); enter a new dataset name")
        # A topic searched in an earlier run of this dataset, and not asked for now, downloads nothing more.
        for cat in stored:
            if is_topic(cat):
                per_category.setdefault(cat, 0)

        base = load_config(self.default_config)
        # The detector finds guns and people, so a run made only of free-text topics does not use it.
        use_yolo = (not topic_only and bool(p.get("yolo")) and bool(base.screening.model_path)
                    and Path(base.screening.model_path).is_file())
        allow_youtube = bool(p.get("allow_ytdlp")) and not for_import
        allow_bilibili = bool(p.get("allow_ytdlp_bilibili")) and not for_import
        allow_ytdlp = allow_youtube or allow_bilibili
        if allow_ytdlp:
            if not str(p.get("operator_name", "")).strip():
                raise ValueError("enter your name: it is recorded with your authorization")
            if not p.get("accept_terms_risk"):
                raise ValueError("tick the box accepting the platform terms risk to allow fetching with yt-dlp")
        second = base.screening.second_opinion_model_path
        bench = base.screening.benchmark_report
        cfg = {
            "storage": {"root": str(root), "max_total_gb": num("max_total_gb", 10, 0.1, 500), "min_free_gb": 5},
            "platforms": {plat: {"enabled": plat in chosen} for plat in KNOWN_PLATFORMS},
            "search": {"results_per_query": int(num("results_per_query", 20, 1, 50)),
                       "contact": base.search.contact,
                       "vimeo_license_filter": "CC" if p.get("vimeo_cc_only") else None,
                       # Settings the form has no field for come from the default config, so a run made
                       # from the page behaves like one made from the file.
                       "language": base.search.language,
                       "bilibili_ytdlp_search": base.search.bilibili_ytdlp_search,
                       "youtube_exclude_terms": list(base.search.youtube_exclude_terms),
                       "youtube_exclude_categories": list(base.search.youtube_exclude_categories),
                       "youtube_variants": [dict(v) for v in base.search.youtube_variants],
                       "youtube_channels": list(base.search.youtube_channels),
                       "youtube_channel_videos": base.search.youtube_channel_videos,
                       "skip_low_yield_queries": base.search.skip_low_yield_queries,
                       "min_query_yield": base.search.min_query_yield,
                       "min_results_to_judge": base.search.min_results_to_judge},
            "acquisition": {
                "max_video_mb": num("max_video_mb", 80, 1, 2000),
                "min_duration_seconds": 5,
                "max_duration_seconds": num("max_duration_seconds", 900, 10, 7200),
                "max_videos_per_category": per_category,
                "min_usable_frames_per_category": int(num("min_frames", 50, 1, 100000)),
                "topup_rounds": int(num("topup_rounds", 8, 0, 40)),
                "topup_step": int(num("topup_step", 3, 1, 20)),
                "max_videos_hard_cap": int(num("max_per_category", 20, 1, 200)),
                "allow_partial_category_match": bool(p.get("loose_match")),
                "backends": {"official_direct": True, "local_import": True, "ytdlp": allow_ytdlp},
                "retain_source_videos": bool(p.get("keep_videos", False)),
            },
            "extraction": {"interval_seconds": num("interval_seconds", 1.0, 0.2, 60),
                           "max_frames_per_video": int(num("max_frames_per_video", 300, 1, 5000))},
            "screening": {
                "enabled": use_yolo,
                "model_path": str(base.screening.model_path)
                if base.screening.model_path and not topic_only else None,
                "keep_only_frames_with_person": use_yolo and bool(p.get("require_person", True)),
                "require_weapon_object_in_weapon_categories": use_yolo and bool(p.get("strict_weapon")),
                "confidence": float(base.screening.confidence),
                "second_opinion_model_path": str(second) if use_yolo and second and Path(second).is_file() else None,
                "benchmark_report": str(bench) if use_yolo and bench and Path(bench).is_file() else None,
                "benchmark_images_root": str(base.screening.benchmark_images_root)
                if base.screening.benchmark_images_root else None,
                "veto_model_path": str(base.screening.veto_model_path)
                if use_yolo and base.screening.veto_model_path and Path(base.screening.veto_model_path).is_file()
                else None,
                "scene_gate_enabled": bool(use_yolo and base.screening.scene_gate_enabled),
                "scene_gate_threshold": float(base.screening.scene_gate_threshold),
                "cctv_max_gun_box_fraction": base.screening.cctv_max_gun_box_fraction,
                "veto_confidence": float(base.screening.veto_confidence),
                "veto_iou": float(base.screening.veto_iou),
            },
            "queries": queries,
        }
        if allow_bilibili:
            cfg["_operator_authorizations_extra"] = [{
                "platform": "bilibili", "method": "ytdlp", "reviewer": str(p["operator_name"]).strip(),
                "statement": (
                    "The operator authorized fetching Bilibili videos with yt-dlp for private research only: "
                    "frames are kept, nothing is redistributed, and no cookies, logins or bypass options are "
                    "used. The operator accepts that Bilibili's terms of service do not permit this."),
            }]
        if allow_youtube:
            # Carried to the run; not part of the validated config file.
            cfg["_operator_authorization"] = {
                "platform": "youtube", "method": "ytdlp", "reviewer": str(p["operator_name"]).strip(),
                "statement": (
                    "The operator authorized fetching YouTube videos with yt-dlp for private research only: "
                    "frames are kept, nothing is redistributed, and no cookies, logins or bypass options are "
                    "used. The operator accepts that YouTube's terms of service do not permit this."),
            }
        if list_category is not None:
            cfg["_curated"] = {"category": list_category, "text": str(curated["text"])}
        if import_category is not None:
            cfg["_import_category"] = import_category
        if topics:
            cfg["_topics"] = topics
        return name, cfg

    def start_import(self, params: dict[str, Any]) -> dict[str, Any]:
        """Add a file the user holds the rights to. The declaration is recorded as evidence."""
        name, cfg = self.build_config(params, for_import=True)
        file = Path(str(params.get("path", "")).strip().strip('"'))
        if not file.is_file():
            raise ValueError("video file not found; enter the full path to a file on this computer")
        reviewer = str(params.get("reviewer", "")).strip()
        declaration = str(params.get("declaration", "")).strip()
        if not reviewer:
            raise ValueError("enter your name; it is recorded with the evidence")
        if len(declaration) < 10:
            raise ValueError("describe why you may use this file (your own recording, or who supplied it)")
        spec = {"file": str(file), "category": cfg.pop("_import_category"), "reviewer": reviewer,
                "declaration": declaration}
        return self.start(params, prepared=(name, cfg), import_spec=spec)

    def start(self, params: dict[str, Any], *, prepared: tuple[str, dict[str, Any]] | None = None,
              import_spec: dict[str, str] | None = None) -> dict[str, Any]:
        name, cfg = prepared or self.build_config(params)
        job = self.job
        with job.lock:
            if job.running:
                raise ValueError("a run is already in progress")
            job.running, job.dataset, job.error = True, name, None
            job.log, job.stage, job.step = [], "Starting", 0
            job.stage_labels = []
            job.started, job.finished = utcnow(), None
        job.reset_sub()
        threading.Thread(target=self._run, args=(name, cfg, import_spec), daemon=True).start()
        return {"started": name}

    def start_evaluate(self, name: str) -> dict[str, Any]:
        """Re-check the kept frames, score the detector on YouTube-GDD, and rebuild the final version."""
        root = self.dataset_root(name)
        cfg_path = root / "run_config.yaml"
        if not cfg_path.is_file():
            cfg_path = root / "import_config.yaml"
        if not (root / "database").is_dir() or not cfg_path.is_file():
            raise ValueError("this dataset has no saved configuration to evaluate")
        job = self.job
        with job.lock:
            if job.running:
                raise ValueError("a run is already in progress")
            job.running, job.dataset, job.error = True, name, None
            job.log, job.stage, job.step = [], "Starting", 0
            job.stage_labels = []
            job.started, job.finished = utcnow(), None
        job.reset_sub()
        threading.Thread(target=self._evaluate, args=(name, cfg_path), daemon=True).start()
        return {"started": name, "kind": "evaluate"}

    def _evaluate(self, name: str, cfg_path: Path) -> None:
        job = self.job
        ctx = None
        try:
            ctx = pipeline.open_context(cfg_path, env_file=self.env_file)
            ctx.reporter = job.update
            layout = ctx.layout
            # Datasets made before these settings existed get the current defaults for them.
            base = load_config(self.default_config)
            if ctx.cfg.screening.benchmark_images_root is None:
                ctx.cfg.screening.benchmark_images_root = base.screening.benchmark_images_root

            def package(c):
                out = layout.root / "exports" / f"{name}.zip"
                result = build_zip(c.repo, layout, out, name)
                return {"zip": out.name, "frames": result.get("frames")}

            stages = [
                ("Checking every kept frame", pipeline.audit_frames),
                ("Scoring the detector on YouTube-GDD test split", pipeline.benchmark_detector),
                ("Building the dataset", pipeline.organize),
                ("Evaluating", lambda c: {"reports": bool(pipeline.evaluate(c))}),
                ("Packaging the final version", package),
            ]
            with job.lock:
                job.steps = len(stages)
                job.stage_labels = [label for label, _ in stages]
            for i, (label, fn) in enumerate(stages, start=1):
                with job.lock:
                    job.stage, job.step = label, i
                job.reset_sub()
                job.update(log=f"--- Step {i} of {len(stages)}: {label} ---")
                result = fn(ctx)
                job.say(f"{label}: {json.dumps(_compact(result), default=str)}")
            job.say("Done. The final version is ready to download.")
        except BaseException as exc:
            with job.lock:
                job.error = redact(f"{type(exc).__name__}: {exc}")
            job.say("Failed: " + redact(traceback.format_exc(limit=3)))
        finally:
            if ctx is not None:
                ctx.close()
            with job.lock:
                job.running = False
                job.finished = utcnow()
                if not job.error:
                    job.stage = "Finished"

    def _run(self, name: str, cfg: dict[str, Any], import_spec: dict[str, str] | None = None) -> None:
        job = self.job
        ctx = None
        try:
            root = self.dataset_root(name)
            root.mkdir(parents=True, exist_ok=True)
            cfg = dict(cfg)
            authorization = cfg.pop("_operator_authorization", None)
            extra_authorizations = cfg.pop("_operator_authorizations_extra", None) or []
            curated = cfg.pop("_curated", None)
            cfg.pop("_import_category", None)
            topics = cfg.pop("_topics", None)
            if topics:
                (root / "topics.json").write_text(
                    json.dumps({**self.topic_names(name), **topics}, ensure_ascii=False, indent=2), encoding="utf-8")
            cfg_path = root / ("import_config.yaml" if import_spec else "run_config.yaml")
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            ctx = pipeline.open_context(cfg_path, env_file=self.env_file)
            ctx.reporter = job.update
            for auth in ([authorization] if authorization else []) + list(extra_authorizations):
                eid = pipeline.record_operator_authorization(ctx, **auth)
                job.say(f"Operator authorization recorded for {auth['platform']} "
                        f"({auth['method']}, private research only): evidence {eid}")
            def register_list(c):
                path = root / "curated_videos.txt"
                path.write_text(curated["text"], encoding="utf-8")
                return pipeline.import_urls(c, path, curated["category"])

            stages = [
                ("Searching platforms", pipeline.discover),
                ("Ranking candidates", lambda c: {"ranked": pipeline.rank(c)}),
                ("Checking permissions", pipeline.eligibility),
                ("Downloading permitted videos", pipeline.acquire),
                ("Extracting frames", pipeline.extract),
                ("Checking image quality", pipeline.filter_frames),
                ("YOLO object detection", pipeline.screen),
                ("Camera-footage check (CCTV)", pipeline.scene_gate),
                ("Keeping usable frames", pipeline.relevance),
                ("Removing duplicate frames", pipeline.dedup),
                ("Second detector check", pipeline.second_opinion),
                ("Fetching more videos for short categories", lambda c: pipeline.topup(
                    c, categories=[k for k, v in c.cfg.queries.items() if v], min_frames=c.cfg.acquisition.min_usable_frames_per_category,
                    rounds=c.cfg.acquisition.topup_rounds, step=c.cfg.acquisition.topup_step,
                    hard_cap=c.cfg.acquisition.max_videos_hard_cap)),
                ("Building the dataset", pipeline.organize),
                ("Evaluating", lambda c: {"reports": bool(pipeline.evaluate(c))}),
            ]
            if curated:
                stages.insert(1, ("Registering your video list", register_list))
            if import_spec:
                spec = import_spec
                stages[0] = ("Registering your file", lambda c: {"candidate_id": pipeline.import_local(
                    c, spec["file"], category=spec["category"], evidence_type="own_content",
                    reviewer=spec["reviewer"], declaration=spec["declaration"])})
            with job.lock:
                job.steps = len(stages)
                job.stage_labels = [label for label, _ in stages]
            for i, (label, fn) in enumerate(stages, start=1):
                with job.lock:
                    job.stage, job.step = label, i
                job.reset_sub()
                job.update(log=f"--- Step {i} of {len(stages)}: {label} ---")
                result = fn(ctx)
                job.say(f"{label}: {json.dumps(_compact(result), default=str)}")
            job.say("Done.")
        except BaseException as exc:  # report everything to the page, including config errors
            with job.lock:
                job.error = redact(f"{type(exc).__name__}: {exc}")
            job.say("Failed: " + redact(traceback.format_exc(limit=3)))
        finally:
            if ctx is not None:
                ctx.close()
            with job.lock:
                job.running = False
                job.finished = utcnow()
                if not job.error:
                    job.stage = "Finished"

    # --- reading a dataset ------------------------------------------------

    def summary(self, name: str) -> dict[str, Any]:
        conn = self.open_db(name)
        if conn is None:
            return {"exists": False}
        try:
            layout = DatasetLayout(self.dataset_root(name))
            ev_path = layout.reports / "dataset_evaluation.json"
            evaluation = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.is_file() else None
            audit_path = layout.reports / "frame_audit.json"
            audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else None
            count = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
            cols = {r[1] for r in conn.execute("PRAGMA table_info(frames)")}
            removed_irrelevant = (count("SELECT COUNT(*) FROM frames WHERE relevance_status = 'not_relevant'")
                                  if "relevance_status" in cols else 0)
            return {
                "exists": True,
                "counts": {
                    "candidates": count("SELECT COUNT(*) FROM candidates"),
                    "videos": count("SELECT COUNT(*) FROM videos WHERE validation_status = 'valid'"),
                    "frames": count("SELECT COUNT(*) FROM frames"),
                    "kept": count("SELECT COUNT(*) FROM frames WHERE in_primary_selection = 1"),
                    "removed_quality": count("SELECT COUNT(*) FROM frames WHERE quality_outcome IN ('rejected','quarantine')"),
                    "removed_irrelevant": removed_irrelevant,
                    "removed_duplicate": count("SELECT COUNT(*) FROM frames WHERE duplicate_of IS NOT NULL"),
                    "verified": count("SELECT COUNT(*) FROM frames WHERE verification_status LIKE 'verified_%'"),
                },
                "by_state": {r[0]: r[1] for r in conn.execute("SELECT state, COUNT(*) FROM candidates GROUP BY 1")},
                "by_platform_state": [
                    {"platform": r[0], "state": r[1], "n": r[2]} for r in conn.execute(
                        "SELECT platform, state, COUNT(*) FROM candidates GROUP BY 1, 2 ORDER BY 1, 2")],
                "adapters": [dict(r) for r in conn.execute(
                    "SELECT adapter, status, last_result, detail FROM adapter_status ORDER BY adapter")],
                "evaluation": evaluation,
                "frame_audit": audit,
                "topics": self.topic_names(name),
            }
        finally:
            conn.close()

    def candidates(self, name: str) -> list[dict[str, Any]]:
        conn = self.open_db(name)
        if conn is None:
            return []
        try:
            have = {r[1] for r in conn.execute("PRAGMA table_info(candidates)")}
            match = "category_match" if "category_match" in have else "NULL AS category_match"
            rows = conn.execute(
                f"""SELECT candidate_id, platform, title, url, state, state_reason, license_normalized,
                           content_permission, method_permission, metadata_score, duration_seconds, uploader,
                           primary_category, {match}, raw_metadata
                    FROM candidates ORDER BY (state IN ('processed','downloaded')) DESC, metadata_score DESC
                    LIMIT 600""").fetchall()
            # What the detector saw in each downloaded video's frames (evidence, not a label).
            seen: dict[str, dict[str, int]] = {}
            screened = conn.execute(
                """SELECT f.video_id,
                          (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                           ORDER BY s.screened_at DESC LIMIT 1) AS d
                   FROM frames f WHERE f.quality_outcome = 'accepted'""").fetchall()
            for r in screened:
                if r["d"] is None:
                    continue
                s = summarize(json.loads(r["d"]))
                v = seen.setdefault(r["video_id"], {"frames_screened": 0, "with_person": 0, "with_weapon_object": 0})
                v["frames_screened"] += 1
                v["with_person"] += bool(s["persons"])
                v["with_weapon_object"] += bool(s["potential_weapon_objects"])
            out = []
            for r in rows:
                d = dict(r)
                raw = json.loads(d.pop("raw_metadata") or "{}") if d.get("raw_metadata") else {}
                d["uploader_download_enabled"] = raw.get("uploader_download_enabled")
                d["visual"] = seen.get(d["candidate_id"])
                out.append(d)
            return out
        finally:
            conn.close()

    def frames(self, name: str, which: str, offset: int, limit: int, category: str | None = None) -> dict[str, Any]:
        conn = self.open_db(name)
        if conn is None:
            return {"total": 0, "frames": []}
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(frames)")}
            rel = "f.relevance_status, f.relevance_reason" if "relevance_status" in cols else \
                "'not_evaluated' AS relevance_status, NULL AS relevance_reason"
            where = "f.in_primary_selection = 1" if which == "kept" else "f.in_primary_selection = 0"
            args: list[Any] = []
            if is_category(category):
                where += " AND c.primary_category = ?"
                args.append(category)
            total = conn.execute(
                f"SELECT COUNT(*) FROM frames f JOIN candidates c ON c.candidate_id = f.video_id WHERE {where}",
                args).fetchone()[0]
            rows = conn.execute(
                f"""SELECT f.frame_id, f.image_path, f.video_id, f.timestamp_ms, f.width, f.height,
                           f.quality_outcome, f.dedup_status, f.duplicate_of, f.verification_status, {rel},
                           c.title, c.platform, c.primary_category,
                           (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                            ORDER BY s.screened_at DESC LIMIT 1) AS detections,
                           (SELECT group_concat(r.filter_name || ': ' || r.reason, '; ') FROM filter_results r
                            WHERE r.frame_id = f.frame_id AND r.decision IN ('rejected','quarantine')) AS q_reasons
                    FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
                    WHERE {where} ORDER BY f.video_id, f.timestamp_ms LIMIT ? OFFSET ?""",
                (*args, limit, offset)).fetchall()
            out = []
            for r in rows:
                dets = json.loads(r["detections"]) if r["detections"] else None
                if r["quality_outcome"] in ("rejected", "quarantine"):
                    reason = "Quality: " + (r["q_reasons"] or r["quality_outcome"])
                elif r["relevance_status"] == "not_relevant":
                    reason = "Not relevant: " + (r["relevance_reason"] or "")
                elif r["duplicate_of"]:
                    reason = "Duplicate (" + r["dedup_status"].replace("_", " ") + ")"
                elif r["quality_outcome"] == "not_evaluated":
                    reason = "Not processed yet"
                else:
                    reason = ""
                out.append({
                    "frame_id": r["frame_id"], "url": f"/img/{name}/{r['image_path']}", "title": r["title"],
                    "platform": r["platform"], "category": r["primary_category"],
                    "seconds": r["timestamp_ms"] / 1000.0, "width": r["width"], "height": r["height"],
                    "verification": r["verification_status"], "reason": reason, "detections": dets,
                    "summary": summarize(dets) if dets is not None else None,
                })
            return {"total": total, "frames": out}
        finally:
            conn.close()

    def package(self, name: str) -> Path:
        layout = DatasetLayout(self.dataset_root(name))
        if not layout.db_path.is_file():
            raise FileNotFoundError(name)
        if self.job.snapshot()["running"] and self.job.dataset == name:
            raise ValueError("wait for the run to finish before downloading")
        from .db.repository import Repository

        # The eval/ folder of the zip is only worth having if it is current: re-check the kept frames
        # and rebuild the evaluation first. The detector benchmark is reused when its model is unchanged.
        cfg_path = self.dataset_root(name) / "run_config.yaml"
        if not cfg_path.is_file():
            cfg_path = self.dataset_root(name) / "import_config.yaml"
        if cfg_path.is_file():
            ctx = None
            try:
                ctx = pipeline.open_context(cfg_path, env_file=self.env_file)
                base = load_config(self.default_config)
                if ctx.cfg.screening.benchmark_images_root is None:
                    ctx.cfg.screening.benchmark_images_root = base.screening.benchmark_images_root
                pipeline.audit_frames(ctx)
                pipeline.evaluate(ctx)
            except Exception:  # packaging must still work with whatever reports exist
                pass
            finally:
                if ctx is not None:
                    ctx.close()
        repo = Repository(layout.db_path)
        try:
            out = layout.root / "exports" / f"{name}.zip"
            build_zip(repo, layout, out, name)
            return out
        finally:
            repo.close()

    def drafts(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        """Write permission-request drafts for the best pending candidates. Sends nothing."""
        layout = DatasetLayout(self.dataset_root(name))
        if not layout.db_path.is_file():
            raise FileNotFoundError(name)
        from .db.repository import Repository
        from .review.requests import write_request_drafts

        repo = Repository(layout.db_path)
        try:
            top = min(50, max(1, int(params.get("top") or 10)))
            sender = str(params.get("sender") or "").strip()[:200] or None
            return write_request_drafts(repo, layout, top=top, sender=sender)
        finally:
            repo.close()

    def image_path(self, name: str, rel: str) -> Path | None:
        layout = DatasetLayout(self.dataset_root(name))
        target = (layout.root / rel).resolve()
        try:
            target.relative_to(layout.frames.resolve())
        except ValueError:
            return None
        if target.suffix.lower() not in IMAGE_TYPES or not target.is_file():
            return None
        return target

    def training(self, run_name: str = "gdd-yolov8s", *, patience: int = 6, max_epochs: int = 40) -> dict[str, Any]:
        """Progress of the detector fine-tuning, read from the files the trainer writes. Read-only."""
        import csv
        import time

        runs = self.data_base / "_gdd" / "runs"
        results = runs / run_name / "results.csv"
        if not results.is_file():
            return {"exists": False}
        rows: list[dict[str, float]] = []
        try:
            with open(results, newline="", encoding="utf-8") as fh:
                for raw in csv.DictReader(fh):
                    r = {k.strip(): v.strip() for k, v in raw.items() if k and v is not None}
                    try:
                        rows.append({
                            "epoch": int(float(r["epoch"])),
                            "precision": float(r["metrics/precision(B)"]), "recall": float(r["metrics/recall(B)"]),
                            "map50": float(r["metrics/mAP50(B)"]), "map50_95": float(r["metrics/mAP50-95(B)"]),
                            "train_box_loss": float(r["train/box_loss"]), "train_cls_loss": float(r["train/cls_loss"]),
                            "val_box_loss": float(r["val/box_loss"]), "val_cls_loss": float(r["val/cls_loss"]),
                        })
                    except (KeyError, ValueError):
                        continue
        except OSError:
            return {"exists": False}
        for r in rows:
            r["score"] = 0.1 * r["map50"] + 0.9 * r["map50_95"]
        if not rows:
            return {"exists": True, "epochs": [], "state": "starting"}
        best = max(rows, key=lambda r: r["score"])
        since = rows[-1]["epoch"] - best["epoch"]
        logs = [runs / "train_resume_stdout.log", runs / "train_stdout.log"]
        text = ""
        for p in logs:
            if p.is_file():
                text += p.read_bytes()[-20000:].decode("utf-8", "replace")
        finished = "BEST_WEIGHTS" in text
        age = time.time() - results.stat().st_mtime
        state = "finished" if finished else "running" if age < 600 else "stopped"
        stop_line = next((ln.strip() for ln in reversed(text.replace("\r", "\n").splitlines())
                          if ln.startswith("EARLY_STOP")), None)
        first, last = rows[0], rows[-1]
        if len(rows) < 3:
            verdict = "Too early to tell: fewer than 3 epochs are finished."
        elif last["score"] >= best["score"] - 1e-9 or since <= 1:
            verdict = (f"Learning. The validation score went from {first['score']:.3f} at epoch {first['epoch']} to "
                       f"{last['score']:.3f} at epoch {last['epoch']}, and the best epoch is the latest or the one before.")
        elif since < patience:
            verdict = (f"Flattening. The best score {best['score']:.3f} was at epoch {best['epoch']}, "
                       f"{since} epochs ago; training stops after {patience} epochs with no new best.")
        else:
            verdict = (f"Stopped learning. No improvement for {since} epochs since the best score "
                       f"{best['score']:.3f} at epoch {best['epoch']}.")
        return {
            "exists": True, "state": state, "epochs": rows, "best_epoch": best["epoch"], "best_score": best["score"],
            "epochs_since_best": since, "patience": patience, "max_epochs": max_epochs, "verdict": verdict,
            "seconds_since_update": int(age), "stop_reason": stop_line,
            "note": "Validation metrics are on YouTube-GDD's val split (500 images, both classes combined). "
                    "Score = 0.1 * mAP50 + 0.9 * mAP50-95, the value the trainer uses to pick the best epoch. "
                    "The held-out test benchmark is run after training stops.",
        }

    def selftest(self) -> dict[str, Any]:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"],
                              cwd=REPO_ROOT, capture_output=True, text=True, timeout=900)
        tail = (proc.stdout or "").strip().splitlines()[-6:]
        return {"passed": proc.returncode == 0, "output": "\n".join(tail)}


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _compact(value: Any) -> Any:
    """Shorten a stage result for the progress log."""
    if isinstance(value, dict):
        return {k: _compact(v) for k, v in value.items() if k not in ("groups", "plan")}
    if isinstance(value, list) and len(value) > 6:
        return f"[{len(value)} items]"
    return value


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "video-agent"

        def log_message(self, fmt: str, *args: Any) -> None:  # keep the console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, code: int = 200) -> None:
            self._send(code, json.dumps(data, default=str).encode("utf-8"), "application/json; charset=utf-8")

        def _fail(self, exc: Exception) -> None:
            code = 404 if isinstance(exc, FileNotFoundError) else 400
            self._json({"error": redact(str(exc)) or type(exc).__name__}, code)

        def do_GET(self) -> None:  # noqa: N802
            url = urllib.parse.urlparse(self.path)
            parts = [urllib.parse.unquote(p) for p in url.path.split("/") if p]
            query = urllib.parse.parse_qs(url.query)
            try:
                if not parts:
                    return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                if parts == ["api", "defaults"]:
                    return self._json(app.defaults())
                if parts == ["api", "status"]:
                    return self._json(app.job.snapshot())
                if parts == ["api", "training"]:
                    return self._json(app.training())
                if len(parts) == 4 and parts[:2] == ["api", "dataset"]:
                    name, what = parts[2], parts[3]
                    if what == "summary":
                        return self._json(app.summary(name))
                    if what == "candidates":
                        return self._json(app.candidates(name))
                    if what == "frames":
                        which = "kept" if query.get("which", ["kept"])[0] == "kept" else "removed"
                        offset = max(0, int(query.get("offset", ["0"])[0]))
                        category = query.get("category", [""])[0] or None
                        return self._json(app.frames(name, which, offset, 60, category))
                    if what == "download":
                        path = app.package(name)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/zip")
                        self.send_header("Content-Length", str(path.stat().st_size))
                        self.send_header("Content-Disposition", f'attachment; filename="{name}.zip"')
                        self.end_headers()
                        with open(path, "rb") as fh:
                            while chunk := fh.read(1 << 20):
                                self.wfile.write(chunk)
                        return None
                if len(parts) >= 3 and parts[0] == "img":
                    target = app.image_path(parts[1], "/".join(parts[2:]))
                    if target is None:
                        return self._json({"error": "not found"}, 404)
                    return self._send(200, target.read_bytes(), IMAGE_TYPES[target.suffix.lower()],
                                      {"Cache-Control": "max-age=3600"})
                return self._json({"error": "not found"}, 404)
            except (ValueError, FileNotFoundError) as exc:
                return self._fail(exc)
            except (BrokenPipeError, ConnectionError):
                return None

        def do_POST(self) -> None:  # noqa: N802
            # Same-origin only: a page on another site must not be able to start runs.
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin and urllib.parse.urlparse(origin).netloc != host:
                return self._json({"error": "cross-origin request refused"}, 403)
            try:
                length = min(int(self.headers.get("Content-Length") or 0), 1 << 20)
                params = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/run":
                    return self._json(app.start(params))
                if self.path == "/api/import":
                    return self._json(app.start_import(params))
                match = re.fullmatch(r"/api/dataset/([^/]+)/drafts", self.path)
                if match:
                    return self._json(app.drafts(urllib.parse.unquote(match.group(1)), params))
                match = re.fullmatch(r"/api/dataset/([^/]+)/evaluate", self.path)
                if match:
                    return self._json(app.start_evaluate(urllib.parse.unquote(match.group(1))))
                if self.path == "/api/selftest":
                    return self._json(app.selftest())
                return self._json({"error": "not found"}, 404)
            except (ValueError, KeyError) as exc:
                return self._fail(exc)
            except Exception as exc:  # config errors and the like
                return self._fail(exc)

    return Handler


def serve(port: int = 8000, *, data_base: Path | None = None, default_config: Path | None = None,
          env_file: Path | None = None) -> ThreadingHTTPServer:
    default_config = default_config or REPO_ROOT / "config" / "default.yaml"
    if data_base is None:
        data_base = Path(load_config(default_config).storage.root).parent
    if env_file is None and (REPO_ROOT / ".env").is_file():
        env_file = REPO_ROOT / ".env"
    app = App(Path(data_base), default_config, env_file)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    server.app = app  # type: ignore[attr-defined]
    return server


PAGE = (Path(__file__).with_name("webapp.html")).read_text(encoding="utf-8")
