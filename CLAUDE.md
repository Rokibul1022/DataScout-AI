# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A video-to-frame dataset acquisition agent for a weapon-detection computer-vision project: discover candidate videos, acquire only those that may be acquired, extract and clean frames, and report on the result. The output is a raw, provenance-preserving image dataset. It is not labeled.

The earlier design-only brief (`prompt.md`) is not part of the repository. `docs/` is authoritative.

## Commands

Windows, PowerShell. Python 3.10 virtualenv in `.venv` (3.14 is the machine default and is not the target).

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"            # core; add screening,embedding for the GPU extras
.\.venv\Scripts\python.exe -m pytest                             # default suite, no network
.\.venv\Scripts\python.exe -m pytest tests/test_policy.py::test_cc_license_alone_on_youtube_is_pending_review
.\.venv\Scripts\python.exe -m pytest -m benchmark                # pHash search at 10k/100k/1M, slow
python run.py --no-browser                                       # web app on localhost:8000 (re-launches itself in .venv)
.\.venv\Scripts\video-agent.exe validate-config
.\.venv\Scripts\video-agent.exe --config config/sample.yaml run --dry-run   # discovery and planning only
.\.venv\Scripts\video-agent.exe --config config/sample.yaml status
```

- `pytest -m live` is reserved for tests that contact real platforms; none exist yet. Any live platform contact, including a non-dry `run` or `discover`, needs the user's go-ahead each time.
- ffmpeg and ffprobe were installed with winget and are usually not on PATH in a fresh shell. `config.find_tool` locates them under `%LOCALAPPDATA%\Microsoft\WinGet`; tests that need them skip when they are missing.
- No linter or formatter is configured.
- When a PowerShell command needs Python with quotes or braces, write a script file and run it. Inline `python -c` with here-strings loses the quotes.

## Architecture

`src/video_agent/pipeline.py` is orchestration only: each stage function opens a job, calls components, and records a summary. `cli.py` wraps those functions one-to-one. Logic lives in the packages below.

Data flow: `discovery/` adapters return normalized candidate dicts → `ranking/` scores them from metadata → `eligibility/policy.py` decides → `acquisition/manager.py` downloads and validates → `frames/extractor.py` (ffmpeg) → `frames/quality.py` → `dedup/engine.py` → optional `screening/` → `review/queue.py` → `dataset/exporter.py` and `dataset/splits.py` → `evaluation/`.

Things that are not obvious from one file:

- **`db/repository.py` is the only module that writes to SQLite.** Candidate state transitions are checked there against `models.LEGAL_TRANSITIONS`. `db/schema.py` holds triggers that make `permission_evidence`, `eligibility_decisions` and `reviews` append-only and that refuse a review-only frame status without a matching review row. Schema changes go in as a new numbered migration, never by editing `_V1`.
- **The permission gate is three files.** `eligibility/licenses.py` (license table → content permission and usage restriction), `eligibility/method_registry.py` (which platform/method pairs the platform's terms allow; code, not config), and `eligibility/policy.py` (one pure function, `evaluate`, with typed evidence validation). `evaluate` takes no configuration, which is what guarantees that enabling a backend cannot change eligibility. The acquisition manager calls it again right before each download.
- **Adapters never raise for platform failures.** They return an `AdapterResult` with status `ok`, `not_configured`, `unsupported` or `error`. Adapters for sources with an official download also return `platform_official_download` evidence, which only an adapter may create.
- **IDs are derived, not assigned** (`ids.py`): `candidate_id = sha1(platform:video_id)[:16]`, `frame_id = {candidate_id}_{timestamp_ms:010d}`, which is also the frame filename. All writes are upserts on these, so every stage is safe to rerun.
- **Dedup never deletes.** It sets `dedup_status`, `duplicate_of` and `in_primary_selection`. `dedup/phash_index.py` is an exact multi-index Hamming search in numpy; `brute_force_pairs` in the same file is the reference the tests compare against.
- **Search is concept-based.** `discovery/query_planner.py` splits a query into concept groups (footage type, weapon family, carried object, movie) and builds boolean searches with synonyms for the Internet Archive, whose search needs every word to match. The same module's `check_category` compares a result's title, description and tags with what its category needs (CCTV weapon-positive: camera type and weapon; hard negative: camera type and no weapon; movie: movie and weapon; movies never in CCTV categories). `ranking/ranker.py` stores the verdict in `candidates.category_match`, and `AcquisitionManager` downloads only `match` unless `allow_partial_category_match`. It is a text check, never visual verification. Local imports and frame sets are exempt: the category was the user's statement.
- **Free-text topics.** The web app's default mode searches any subject. A topic is a dynamic category `topic_<slug>` (`models.topic_category`, `category_info`, `is_category`; never index `CATEGORIES` with a candidate's category). `query_planner.check_topic` matches the query's words against metadata, so callers of `check_category`, `lucene_variants` and `short_queries` must pass the query/category. Screening, the second detector, the scene gate and relevance skip topics. The web app refuses to mix topics and weapon categories in one dataset. The permission gate is unchanged.
- **More sources (2026-10-15).** `discovery/pixabay.py` (stock footage, ordinary hard negatives only; license `pixabay_license` = private research only) and `discovery/peertube.py` (SepiaSearch plus each instance's own API; per-video licence, honors `downloadEnabled`) return `platform_official_download` evidence. Both are unverified until exercised live. Adapters can serve a subset of categories (`SearchAdapter.categories`), and `pipeline.PLATFORM_ONLY` keeps the stock-footage query group off YouTube. Toy, airsoft and replica guns are routed to the `ambiguous_toy_weapon` category by `toy_weapon_in_text`, for a person to look at; they are never clean negatives or positives. YouTube searches can add `-word` exclusions (CCTV groups only; cached results are filtered locally so it costs no quota), optional variants (region, language, date window) and listed channels' uploads.
- **Categories have video limits and frame goals.** `acquisition.max_videos_per_category` caps videos per category in `AcquisitionManager`; `pipeline.topup` runs extra rounds for categories under `min_usable_frames_per_category`; `evaluation/metrics.category_metrics` reports each category against its goals with a `shortfall_reason`. A category that cannot be filled is reported as short, never padded.
- **The detector for real runs is fine-tuned on YouTube-GDD** (`gdd.py`, `tools/train_gdd.py`; data in the repo's git-ignored `YouTube-GDD/` with `labels/` added beside `images/`; training output under `D:\video_agent_data\_gdd\`). `gdd.evaluate_detections` is the one evaluator for both the pretrained and the fine-tuned model (COCO-style AP, greedy matching), tested on hand-checkable boxes. The shipped `yolov8s-oiv7.pt` scored gun recall 0.29 at conf 0.25 on the test split (0% for small and medium guns), which is why it was replaced. `final_dataset/` is a derived folder (images + prediction files + manifest + evaluation) rebuilt by `organize`.
- **Detector output is predicted boxes.** `screening/base.py` lower-cases class names and holds the sets for COCO and Open Images V7 (Handgun, Rifle, Shotgun, Weapon, Knife, Person/Man/Woman...). Boxes live in `screening_results`, are exported as `predicted_boxes.jsonl` (field `object_name`, never `class`/`label`) and drawn into `annotated/` previews in the zip. They are model predictions and never written as labels.
- **Scene relevance is its own column** (`frames.relevance_status`, migration 2), separate from quality and from verification. `pipeline.relevance` sets it from screening evidence when `screening.keep_only_frames_with_person` is on, and dedup then skips `not_relevant` frames. Stage order is filter → screen → relevance → dedup.
- **The web app** is `webapp.py` plus `webapp.html`, standard library only, started by `run.py`. It runs the same `pipeline` stage functions in one background thread, one job at a time; read endpoints open SQLite read-only. Each dataset is a folder under the parent of `storage.root`, with its generated `run_config.yaml` inside. It binds to 127.0.0.1 and refuses cross-origin POSTs; keep both.
- **The dataset lives outside the repo** at `D:\video_agent_data\raw_dataset` (`dataset/organizer.py` defines the tree). Tests use temp directories and synthetic clips generated by ffmpeg in `tests/conftest.py`.

Design documents: `docs/architecture.md`, `docs/platform_matrix.md` (permission rules and per-platform status), `docs/data_schema.md`, `docs/test_and_acceptance_plan.md`. Field names, state names and license values are shared across them and the code; keep them in step.

## Invariants

- A candidate is `eligible` only with granted content permission **and** a permitted acquisition method, each backed by typed evidence. Anything uncertain is `pending_review`.
- Reviewer approval is not evidence. Rights-holder permission never unlocks a platform backend. Login, cookie, DRM, geo, private and age restrictions are hard rejects. (The one deliberate exception to "a platform's terms are respected" is the operator authorization below.)
- No backend is ever given cookies, a browser session, credentials or a bypass option. Do not imitate a browser or invent contact details to get past a platform refusal; report `not_configured` instead (this is why the Wikimedia adapter is idle).
- A platform's license claim is only a claim. `license_implausible` (a Creative Commons tag on an item whose title carries piracy-rip markers such as DVDrip) is a hard restriction like the others. It was added after a commercial film rip turned up as CC BY on the Internet Archive; it only ever tightens the gate.
- YouTube and Vimeo are discovery-only. Vimeo's API returned no download links for the current token's scope (`private public`, free account); the uploader's `privacy.download` flag is recorded but is not a link and never makes a candidate eligible. Do not scrape download links from web pages.
- A license covers copyright only, not privacy and not platform download rules. NC licenses are private-research-only and excluded from redistribution exports; ND licenses are `unknown`.
- Only human review writes `verified_*`, `ambiguous` or `rejected` on a frame, or records that a person is holding a weapon. Model output is screening evidence; the YOLO model has no firearm class; a missed detection never makes a frame negative.
- Folder names and categories are intentions taken from search metadata, not labels. Unverified exports carry no label fields.
- Source videos and raw frames are never deleted or modified by processing.
- An adapter is described as working only for what was actually exercised live. Its recorded status stays `unverified` until the whole checklist in the test plan passes.
- Report measured results only. An unprocessed stage is `not_evaluated`, not zero.
- **YouTube fetching by yt-dlp is the user's explicit, recorded decision, not a platform permission.** On 2026-10-14 the user chose "Allow yt-dlp, any video" for private research, frames only, after being told it breaks YouTube's terms and their own earlier spec. It lives in the gate as `operator_authorization` evidence (platform-wide, append-only, written by `record_operator_authorization` or the web form's checkbox), which yields `method_permission = permitted_by_operator`, never `permitted`, and forces `usage_restriction = private_research_only` so those frames are excluded from any redistribution export. It does not override hard restrictions. Nothing fetches from YouTube without that evidence; do not widen it to other platforms or methods, and do not add cookies, logins or bypass options.
- The global yt-dlp *search* fallback is still off. The one exception is `search.bilibili_ytdlp_search` (operator's decision, 2026-10-15): Bilibili has no official search API, so it is searched through yt-dlp. Fetching Bilibili frames is a separate `operator_authorization` (platform bilibili), never implied by the search setting. The Internet Archive access keys the operator pasted are not used and not stored: its adapter needs no login, and an account key would only reach restricted items, which are hard-rejected anyway. Source videos are removed after extraction unless `acquisition.retain_source_videos` is on; the record keeps `source_deleted_at` and the checksum.
- Detector accuracy claims come only from `gdd.py` run against YouTube-GDD's human-verified labels (`tools/run_gdd_benchmark.py`). Never state accuracy for the pipeline's own frames; they have no ground truth. The benchmark is attached to each dataset's report, and the second-detector agreement is a cross-check, not accuracy.

## Environment notes

- GPU extras (torch cu121, ultralytics, open_clip) are installed in `.venv`; screening and embedding dedup are off by default and enabled per config (`config/sample.yaml` turns screening on). The detector is `C:\Users\hrrok\Desktop\ultralytics\yolov8s-oiv7.pt` (601 Open Images classes); the user's `yolo11n.pt` (COCO) is still there.
- Search results are cached under `D:\video_agent_data\_api_cache` (YouTube also keeps a daily quota ledger there), shared by all datasets. A repeated query costs nothing; delete the folder to force fresh searches.
- Blur threshold for ordinary and movie footage is 5, not 60; it was lowered after a real run showed 60 rejecting usable frames (see `QualityConfig`). The cctv value (20) has not been recalibrated.
- API credentials go in a git-ignored `.env` (`YOUTUBE_API_KEY`, `VIMEO_ACCESS_TOKEN`, `PIXABAY_API_KEY`); the user supplies them. All are set; never print them or copy them into another file. PeerTube and SepiaSearch search is public and uses no login or token. Without a credential an adapter reports `not_configured`.
- A YouTube search costs 100 quota units of a 10,000 daily default; keep live runs to a handful of queries.
- The remote `origin` is a **public** GitHub repository. Commit and push only when asked, and never add `.env`, `datasets samples/`, model weights or `YouTube-GDD/`.
