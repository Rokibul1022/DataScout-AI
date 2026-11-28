# Architecture

This document describes the system as implemented. Related documents: [platform and permission matrix](platform_matrix.md), [data schema](data_schema.md), [test and acceptance plan](test_and_acceptance_plan.md), [README](../README.md), [user instructions](../instruction/user_instruction.md).

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [Design principles](#2-design-principles)
3. [System overview](#3-system-overview)
4. [Components](#4-components)
5. [Pipeline stages](#5-pipeline-stages)
6. [Categories and free-text topics](#6-categories-and-free-text-topics)
7. [Search and ranking](#7-search-and-ranking)
8. [The permission gate](#8-the-permission-gate)
9. [Acquisition](#9-acquisition)
10. [Frame processing](#10-frame-processing)
11. [Review, export and evaluation](#11-review-export-and-evaluation)
12. [Data model](#12-data-model)
13. [State machines](#13-state-machines)
14. [Web application](#14-web-application)
15. [Command line](#15-command-line)
16. [Configuration](#16-configuration)
17. [Resumability, errors and logging](#17-resumability-errors-and-logging)
18. [Security and privacy](#18-security-and-privacy)
19. [Testing](#19-testing)
20. [Extending the system](#20-extending-the-system)
21. [Decisions](#21-decisions)
22. [Known limitations](#22-known-limitations)

## 1. Purpose and scope

The agent builds a raw, provenance-preserving image dataset from videos. It discovers candidate videos, decides whether each may be acquired, acquires the permitted ones, extracts and cleans frames, and reports on the result.

| Produces | Does not produce |
|---|---|
| Frames, manifests, predicted boxes (weapon mode), review queue, evaluation reports, zip | Labels. Folder names and categories are intentions |

A frame is positive or negative only after a human reviewer says so. No automated stage decides that a person is holding a weapon.

It was designed for weapon detection and also accepts any free-text topic.

## 2. Design principles

1. **Default-deny acquisition.** Download only with content permission and method permission, each backed by typed evidence.
2. **Metadata is not vision.** A title match affects ranking and download selection; it proves nothing about the picture.
3. **Predictions are not labels.** Model output is screening evidence. Verified states come only from review.
4. **Nothing is silently destroyed.** Filtering and dedup set flags. Raw frames are never deleted by processing. The one deliberate removal is the source video after extraction when retention is off; its checksum, frame timestamps and removal time stay on record.
5. **Every record is traceable** from frame to video, candidate, query, evidence and decision.
6. **Resumable by construction.** Derived IDs, transactional upserts and checkpoints.
7. **Deterministic policy.** Eligibility, state changes, filtering and metrics are plain functions. No LLM is in the pipeline.
8. **Unverified means unverified.** An adapter is called operational only for what was exercised live.
9. **A licence covers copyright only,** not privacy or a platform's download rules.
10. **Report measured results only.** A stage that did not run is `not_evaluated`, never zero.

## 3. System overview

```mermaid
flowchart TB
    subgraph Interfaces
        WEB[Web page<br/>webapp.html] --> SRV[webapp.py<br/>local HTTP server]
        CLI[cli.py]
    end
    SRV --> P[pipeline.py<br/>orchestration only]
    CLI --> P

    subgraph Stages
        DISC[discovery/]
        RANK[ranking/]
        ELIG[eligibility/]
        ACQ[acquisition/]
        FR[frames/]
        SCR[screening/]
        DD[dedup/]
        REV[review/]
        DS[dataset/]
        EV[evaluation/]
    end
    P --> DISC & RANK & ELIG & ACQ & FR & SCR & DD & REV & DS & EV

    DISC <--> PLAT[(Video platforms)]
    ACQ <--> PLAT
    Stages --> REPO[db/repository.py]
    REPO --> DB[(SQLite)]
    ACQ & FR --> FS[(Videos and frames on disk)]
    ACQ --> FF[ffmpeg / ffprobe]
    FR --> FF
    SCR --> ML[YOLO / CLIP, optional]
```

### Data flow

```text
queries ─► adapters ─► normalized candidates ─► ranking ─► permission gate
        ─► acquisition + validation ─► frame extraction ─► quality filters
        ─► [weapon mode: detector ─► camera check ─► relevance]
        ─► deduplication ─► [weapon mode: second detector] ─► top-up
        ─► export ─► evaluation ─► zip
```

## 4. Components

Package root: `src/video_agent/`.

| Module | Responsibility |
|---|---|
| `pipeline.py` | Each stage function opens a job, calls components and records a summary. No processing logic of its own beyond wiring and stage rules |
| `cli.py` | click commands, one per stage |
| `webapp.py`, `webapp.html` | Local web app, standard library only |
| `config.py` | YAML loading, pydantic validation (unknown keys rejected), secrets, tool discovery |
| `models.py` | Categories, topic categories, states and constants |
| `ids.py` | URL canonicalisation and derived IDs |
| `logging_utils.py` | JSON logs, secret redaction, sanitising of external text |
| `gdd.py` | Training and evaluation of the detector on YouTube-GDD |
| **discovery/** | |
| `base.py` | `SearchAdapter`, `AdapterResult`, HTTP helper with bounded retries |
| `youtube.py`, `vimeo.py`, `bilibili.py`, `internet_archive.py`, `wikimedia.py`, `pixabay.py`, `peertube.py` | Platform adapters |
| `ytdlp_search.py` | yt-dlp search (global fallback off; Bilibili exception by setting) |
| `manual.py` | Link-list intake |
| `query_planner.py` | Concepts and synonyms, category checks, free-text topic check, boolean search strings |
| `query_yield.py` | Remembers queries that returned almost nothing useful |
| `quota.py` | Search result cache and daily quota ledger |
| **ranking/** | `ranker.py`: weighted metadata score and category choice |
| **eligibility/** | |
| `licenses.py` | Licence table and normalisation |
| `method_registry.py` | In-code table of platform and method permissions |
| `policy.py` | `evaluate`: one pure function from candidate and evidence to a decision |
| **acquisition/** | |
| `manager.py` | Gate re-check, limits, concurrency, storing results |
| `backends.py` | `official_direct`, `local_import`, `ytdlp` |
| `retry.py` | Backoff with jitter and a rate limiter |
| `validator.py` | Size, checksums, ffprobe, tail decode |
| **frames/** | `extractor.py` (ffmpeg sampling), `quality.py` (filters) |
| **dedup/** | `engine.py` (levels), `phash_index.py` (exact Hamming search), `embedding.py`, `benchmark.py` |
| **screening/** | `base.py` (class sets and summaries), `yolo_adapter.py`, `veto.py`, `scene.py` |
| **review/** | `queue.py` (CSV review), `requests.py` (permission-request drafts) |
| **dataset/** | `organizer.py` (folders), `exporter.py`, `splits.py`, `package.py` (zip) |
| **evaluation/** | `metrics.py`, `report.py` |
| **db/** | `schema.py` (migrations and triggers), `repository.py` (the only module that writes) |

Outside the package: `run.py` (web launcher), `tools/` (training and benchmark scripts), `config/`, `tests/`.

## 5. Pipeline stages

| Stage function | Input | Output | In web run | In CLI `run` |
|---|---|---|---|---|
| `discover` | queries | candidates, adapter evidence | yes | yes |
| `import_urls` | link list | candidates | when a list is given | no |
| `rank` | candidates | score, category, metadata verdict | yes | yes |
| `eligibility` | candidates, evidence | decisions, states | yes | yes |
| `acquire` | eligible candidates | validated videos | yes | yes |
| `extract` | videos | frames | yes | yes |
| `filter_frames` | frames | quality outcome, perceptual hash | yes | yes |
| `screen` | accepted frames | detections | yes, weapon | yes, weapon |
| `scene_gate` | CCTV frames | camera-footage score | yes, weapon | no |
| `relevance` | detections, scores | relevance status | yes, weapon | yes, weapon |
| `dedup` | accepted frames | duplicate flags, selection | yes | yes |
| `second_opinion` | selected frames | second detector's boxes | yes, weapon | no |
| `topup` | shortfalls | more videos, stages repeated | yes | no |
| `organize` | database | manifests, selections, splits, final folder | yes | yes |
| `evaluate` | database, files | reports | yes | yes |

A web **file import** replaces discovery with `import_local` and runs the same following stages.

The web "Evaluate" button runs a separate job: `audit_frames`, `benchmark_detector`, `organize`, `evaluate`, package.

## 6. Categories and free-text topics

A **category** decides a candidate's folder, quality thresholds and which rules apply.

### Built-in categories (`models.CATEGORIES`)

| Category | Folder | Quality group |
|---|---|---|
| `cctv_weapon_positive` | `cctv/weapon_positive` | cctv |
| `cctv_hard_negative` | `cctv/hard_negative` | cctv |
| `ordinary_weapon_positive` | `ordinary_video/weapon_positive` | ordinary_video |
| `ordinary_hard_negative` | `ordinary_video/hard_negative` | ordinary_video |
| `auxiliary_movie` | `auxiliary_movie` | auxiliary_movie |
| `ambiguous_toy_weapon` | `ambiguous/toy_weapon` | ordinary_video |

### Topic categories

A free-text topic is a dynamic category `topic_<slug>`.

| Helper (`models.py`) | Use |
|---|---|
| `topic_category(title)` | Stable id from a title. A hash is added for long or non-Latin titles, so titles never share a folder |
| `is_topic(name)`, `is_category(name)` | Validation |
| `category_info(name)` | (folder, quality group). Use this instead of indexing `CATEGORIES` with a candidate's category |

| Aspect | Weapon categories | Topics |
|---|---|---|
| Metadata check | `CATEGORY_RULES`: required and forbidden concepts | `check_topic`: at least 60% of the query's words in title, tags or description start |
| Internet Archive search | Synonym groups | The query's own words (AND, then OR) |
| Vimeo fallback | Short concept queries | First two words |
| Pixabay | `ordinary_hard_negative` only | Yes |
| Detector, camera check, relevance, second opinion | Apply | Skipped; `relevance_status` stays `not_evaluated` |
| Toy-gun rerouting | Applies | Does not apply |
| Evaluation "detector-confirmed" | Counted | `not_evaluated` |

Titles are stored in `topics.json` in the dataset folder. The web app refuses to mix topics and weapon categories in one dataset, because screening settings apply to a whole run, and it sets a download limit of 0 for topics from earlier runs that are not requested again.

## 7. Search and ranking

### Adapter contract

```text
search(query, category, limit) -> AdapterResult
  status:   ok | not_configured | unsupported | error
  candidates: normalized dictionaries
  evidence:   platform_official_download proposals, keyed by video id
```

Adapters **never raise** for platform failures. `categories` restricts an adapter to some categories; `serves_topics` also lets it answer topics.

### Discovery

- Each platform works through its queries on its own thread; results are stored on the main thread.
- A platform stops on `not_configured`, `unsupported`, a quota error or an authentication error.
- The same video found by several queries is one candidate with several `candidate_queries` rows.
- Results are cached in `_api_cache` beside the datasets and shared by all of them.
- YouTube: a quota ledger (a search costs 100 units; default budget 9,000 per day), optional exclusion words, search variants and channel upload lists.
- A query that earlier returned at least 30 results with under 5% fitting is skipped (`query_yield.json`).

### Ranking

`score = Σ weight × component / Σ weight`

| Component | Weight | Meaning |
|---|---|---|
| concepts | 0.30 | Metadata check score |
| relevance | 0.25 | Share of query words found |
| category_fit | 0.10 | Hint words for the footage type (neutral 0.5 for topics) |
| duration | 0.10 | Closeness to the ideal range (10 to 600 s) |
| license | 0.10 | Licence grants use |
| diversity | 0.10 | Penalty for a repeated uploader |
| resolution | 0.05 | Available height |

The category is taken from the query whose rules the result fits best. The breakdown is stored in `candidates.score_breakdown`, the verdict (`match`, `partial`, `mismatch`) in `candidates.category_match`. Manually listed videos count as `match`: the category is the operator's statement.

## 8. The permission gate

Three files, kept apart on purpose:

| File | Role |
|---|---|
| `eligibility/licenses.py` | Licence string → content permission, usage restriction, share-alike |
| `eligibility/method_registry.py` | (platform, method) → permitted with evidence, not permitted, unknown. Code, not configuration |
| `eligibility/policy.py` | `evaluate(candidate, evidence)`: pure; reads no configuration |

```mermaid
flowchart TD
    C[Candidate + evidence] --> H{Hard restriction?}
    H -- yes --> REJ[rejected]
    H -- no --> D{Content denied?}
    D -- yes --> REJ
    D -- no --> B{Content granted AND<br/>method permitted?}
    B -- yes --> EL[eligible]
    B -- no --> PE[pending_review]
```

| Concept | Detail |
|---|---|
| Hard restrictions | login, cookies, DRM, private, password, age, geo, download disabled, implausible licence. Nothing overrides them |
| Evidence types | `platform_official_download` (adapters only), `platform_written_permission`, `rights_holder_supplied_file`, `rights_holder_permission`, `own_content`, `content_denied`, `stored_license_text`, `operator_authorization`; revocations are new records |
| Validation | Mechanical: required fields, artifact hash, scope, expiry. Free-text notes are never read |
| Operator authorization | Platform-wide, for `ytdlp` on YouTube, Vimeo or Bilibili. Gives `permitted_by_operator` (never `permitted`) and forces `private_research_only`. It is not the platform's permission |
| Audit | Every decision is stored with evidence IDs and policy version |
| Re-check | The acquisition manager calls `evaluate` again immediately before each download |

Because `evaluate` takes no configuration, enabling a backend can never change eligibility. Full rules: [platform matrix](platform_matrix.md).

## 9. Acquisition

### Order of checks for each eligible candidate

1. Run maximum reached?
2. Permission gate again.
3. Backend enabled?
4. Metadata verdict (`mismatch` blocked; `partial` blocked unless allowed). Local files and frame sets are exempt.
5. Category video limit.
6. Valid copy already on disk?
7. Duration range.
8. Videos per uploader.
9. Storage cap and free disk space.

Downloads then run in a thread pool with a rate limiter.

### Backends

| Backend | Behaviour |
|---|---|
| `official_direct` | HTTPS only, the link stored in the evidence; range resume; size limit |
| `local_import` | Copies the operator's file; the original is untouched |
| `ytdlp` | Fixed option set; cookie, credential, proxy and bypass options are refused. By default resolves the stream and cuts one clip (240 s, at most 480p) with ffmpeg |

### Validation

File exists, size and checksum match what the platform stated (with a small per-platform tolerance where needed), ffprobe finds a video stream, duration is not short of the advertised value (not applied to clips), and the end of the file decodes. A failure moves the file to `videos/quarantine/` and marks the candidate `failed`. A failed candidate is retried on later runs up to 3 attempts, except when it was refused as restricted.

## 10. Frame processing

### Extraction

| Mode | Behaviour |
|---|---|
| `fixed` (default) | One frame every `interval_seconds`, processed in segments with a checkpoint |
| `scene` | Frames at scene changes |
| `motion` | Frames where motion exceeds a threshold |

Frames are scaled down to at most 1280 pixels on the long side, never up. Limits apply per video and per job.

### Quality filters

| Filter | Rule (defaults) | Outcome |
|---|---|---|
| integrity | The image decodes | quarantine |
| blur | Laplacian variance below 20 (cctv) or 5 (others) | rejected |
| exposure | Mean above 245 rejected; below 10 only flagged | rejected / flagged |
| contrast | Standard deviation below 8 | quarantine |
| graphic | At least half the pixels near white | rejected |
| resolution | Short side below 144 (cctv) or 240 (others) | rejected |

Each filter writes a row with metric, threshold, decision and reason.

### Screening and relevance (weapon categories)

| Step | Behaviour |
|---|---|
| YOLO | Stores detections; a weapon-class box may set `candidate_positive` |
| Veto | A broad detector removes weapon boxes that lie on another recognised object. It never adds a box |
| Second opinion | Another detector's boxes stored separately; agreement is reported, not accuracy |
| Camera check | CLIP zero-shot score for "looks like camera footage"; CCTV categories only |
| Relevance | Sets frames aside with a reason: poor metadata fit, not camera footage, oversized gun box with no person, no weapon box (strict mode), weapon seen in a hard negative, no person |

Relevance is its own column, separate from quality and verification. A missed detection never makes a frame negative.

### Deduplication

Applied in order to accepted frames that were not set aside:

| Level | Method |
|---|---|
| 1. exact | Identical SHA-256 |
| 2. temporal | Same video, closer than 2 s and perceptual distance ≤ 10 |
| 3. perceptual | pHash distance ≤ 6, exact multi-index search in numpy |
| 4. embedding (optional) | Cosine similarity ≥ 0.95 |

The earliest frame represents each group. Others get `dedup_status` and `duplicate_of`; nothing is deleted. `in_primary_selection` marks the final set.

## 11. Review, export and evaluation

### Review

`review export` writes a CSV ordered by screening priority. `review import` is the only way to reach `verified_positive`, `verified_negative`, `ambiguous` or `rejected`, and the only place a "person holding a weapon" judgement is recorded. `verified_negative` requires an attestation that the target is absent. Database triggers enforce this.

### Export

| Output | Content |
|---|---|
| `annotations/frame_manifest.jsonl`, `video_manifest.jsonl` | Full provenance |
| `annotations/predicted_boxes.jsonl` | Detector output, field `object_name`, marked unverified |
| `annotations/verified_labels.jsonl` | Built only from reviews |
| `selections/` | Unverified and verified selections, YOLO-format predictions, splits |
| `final_dataset/` | Derived folder of kept frames per category, rebuilt each time |

A guard raises an error if an unverified record would carry a field named `label`, `class`, `positive` or `negative`. A **redistribution** export drops frames without granted content permission, with `private_research_only` or with unknown usage, and lists share-alike frames.

**Splits** group videos by uploader (or by video), assign them by a hash (80 / 10 / 10), and keep auxiliary movie footage out of the operational splits.

### Evaluation

`evaluation/metrics.py` computes metrics from the database and files: results per category against goals with a shortfall reason, acquisition, extraction, quality, dedup, screening, relevance, diversity, provenance, storage and reliability. Rates carry their formula and denominator. `model_performance` is `not_evaluated`, because the dataset has no verified boxes. Detector accuracy is reported only from `gdd.py` against YouTube-GDD's human-verified labels.

## 12. Data model

SQLite in WAL mode, one database per dataset. Schema changes are numbered forward-only migrations; a populated database is backed up first.

```mermaid
erDiagram
    candidates ||--o{ candidate_queries : "found by"
    candidates ||--o{ permission_evidence : "has"
    candidates ||--o{ eligibility_decisions : "judged"
    candidates ||--o| videos : "acquired as"
    eligibility_decisions ||--o{ videos : "justifies"
    videos ||--o{ frames : "contains"
    frames ||--o{ filter_results : "checked"
    frames ||--o{ screening_results : "screened"
    frames ||--o{ second_opinion : "cross-checked"
    frames ||--o{ scene_scores : "scored"
    frames ||--o{ dedup_records : "compared"
    frames ||--o{ reviews : "reviewed"
    jobs ||--o{ job_events : "logs"
```

| Migration | Adds |
|---|---|
| 1 | Core tables, append-only and review triggers |
| 2 | `frames.relevance_status`, `relevance_reason` |
| 3 | `candidates.category_match` |
| 4 | `videos.source_deleted_at`, `second_opinion` |
| 5 | `scene_scores` |

Guarantees enforced by triggers: `permission_evidence`, `eligibility_decisions` and `reviews` are append-only; a review-only frame status needs a matching review row; a new frame cannot start in such a state.

### Identifiers

```text
candidate_id = sha1("platform:video_id")[:16]
frame_id     = {candidate_id}_{timestamp_ms:010d}     (also the file name)
video_id     = candidate_id
```

For local files the platform video id is the file's SHA-256. Columns and formats are described in the [data schema](data_schema.md).

## 13. State machines

### Candidate

```mermaid
stateDiagram-v2
    [*] --> discovered
    discovered --> eligible
    discovered --> pending_review
    discovered --> rejected
    pending_review --> eligible
    pending_review --> rejected
    eligible --> pending_review
    eligible --> acquisition_in_progress
    eligible --> rejected
    acquisition_in_progress --> downloaded
    acquisition_in_progress --> failed
    acquisition_in_progress --> eligible
    downloaded --> processed
    downloaded --> failed
    failed --> eligible
    failed --> pending_review
    processed --> rejected
```

`acquisition_in_progress`, `downloaded` and `failed` may also move to `rejected`. `db/repository.py` checks every change against `models.LEGAL_TRANSITIONS`.

### Frame fields

| Field | Values | Set by |
|---|---|---|
| `quality_outcome` | not_evaluated, accepted, rejected, quarantine | quality filters |
| `relevance_status` | not_evaluated, relevant, not_relevant | relevance, audit |
| `dedup_status` | not_evaluated, unique, duplicate_exact, duplicate_perceptual, duplicate_embedding, temporal_redundant | dedup |
| `verification_status` | unreviewed, candidate_positive, candidate_negative | automated |
| | verified_positive, verified_negative, ambiguous, rejected | review only |

## 14. Web application

`run.py` starts `webapp.serve` on `127.0.0.1`. Python standard library `ThreadingHTTPServer`; the page is one HTML file with plain JavaScript.

- One job at a time, in a background thread. The page polls `/api/status`.
- Read endpoints open SQLite read-only.
- Each dataset is a folder in the parent of `storage.root`. The server writes `run_config.yaml` (or `import_config.yaml`) from the form plus defaults.
- Operator authorizations and video lists are passed to the run in memory and recorded as evidence; they are not written into the config file.

| Method and path | Purpose |
|---|---|
| `GET /` | The page |
| `GET /api/defaults` | Platforms, categories, defaults, datasets |
| `GET /api/status` | Job progress and log |
| `GET /api/training` | Detector training progress, if any |
| `GET /api/dataset/<name>/summary` | Counts, evaluation, topic titles |
| `GET /api/dataset/<name>/candidates` | Candidate table |
| `GET /api/dataset/<name>/frames` | Kept or removed frames, paged |
| `GET /api/dataset/<name>/download` | Re-audits, evaluates and returns the zip |
| `GET /img/<name>/<path>` | A frame image, only from the frames folder |
| `POST /api/run` | Start a run |
| `POST /api/import` | Process a local file |
| `POST /api/dataset/<name>/evaluate` | Audit, benchmark, rebuild, package |
| `POST /api/dataset/<name>/drafts` | Write permission-request drafts |
| `POST /api/selftest` | Run the test suite |

### Run request (main fields)

```json
{
  "name": "forklifts",
  "topics": [{"name": "", "queries": "forklift accident warehouse", "videos": 5}],
  "categories": {},
  "platforms": ["internet_archive", "peertube"],
  "results_per_query": 50, "min_frames": 50, "interval_seconds": 2,
  "max_per_category": 20, "max_video_mb": 80,
  "loose_match": false, "keep_videos": false,
  "allow_ytdlp": false, "operator_name": "", "accept_terms_risk": false
}
```

In weapon mode `topics` is empty and `categories` maps each category to `{enabled, videos, queries}`.

## 15. Command line

```text
video-agent [--config FILE] [--root DIR] [--verbose] COMMAND
  validate-config | discover | rank | eligibility | acquire | extract | filter
  screen | dedup | organize | evaluate | run | status
  import-urls | import-local | import-scan | import-frames
  authorize | evidence add|list|revoke | review export|import
  draft-requests | check-key | bench-dedup
```

`run --dry-run` plans in memory and writes nothing to the dataset.

## 16. Configuration

[config/default.yaml](../config/default.yaml) lists the settings. Unknown keys are rejected before work starts.

| Section | Controls |
|---|---|
| `storage` | Root folder, size cap, free-space floor |
| `platforms` | Which adapters are enabled |
| `search` | Results per query, language, cache, quota, YouTube extras, contact string |
| `acquisition` | Backends, concurrency, rate limit, sizes, durations, per-category limits, top-up, retention |
| `extraction` | Mode, interval, image format, limits |
| `quality` | Filter thresholds per footage group |
| `dedup` | Distances and optional embedding |
| `screening` | Detector paths, confidence, relevance rules, camera check |
| `ranking` | Weights and ideal duration |
| `tools` | Explicit ffmpeg and ffprobe paths |
| `queries` / `queries_file` | Queries per category |

Secrets come from `.env` or environment variables: `YOUTUBE_API_KEY`, `VIMEO_ACCESS_TOKEN`, `PIXABAY_API_KEY`. ffmpeg is found through the config, `PATH`, then the winget folders.

## 17. Resumability, errors and logging

- IDs come from content, so every write is an upsert and every stage can be run again.
- Videos hold an extraction checkpoint. Completed items are skipped.
- On the next run, candidates left `acquisition_in_progress` return to `eligible`; interrupted jobs are recorded.
- Network failures use bounded exponential backoff with jitter, honouring `Retry-After`.
- `job_events` records retries, skips, failures and resumes.
- Logs are JSON lines with secrets redacted.

## 18. Security and privacy

| Risk | Measure |
|---|---|
| Secret leakage | Only named variables are read; values redacted; `.env` ignored by git |
| Hostile platform text | Control characters removed, length bounded; the page inserts text as text, not HTML |
| Path traversal | Dataset names matched against a strict pattern; images served only from the frames folder; archive and PeerTube identifiers validated |
| Cross-site requests | The server binds to 127.0.0.1 and refuses POSTs whose `Origin` differs from the host |
| Session or credential misuse | No backend receives cookies, logins or bypass options; forbidden yt-dlp options are rejected |
| Unlicensed redistribution | Usage restrictions travel with each frame; redistribution export filters them |
| Disk exhaustion | Storage cap and free-space floor checked before downloads |

The web app has **no authentication** and is for one local user. Privacy of people in the footage is not assessed by the software.

## 19. Testing

`pytest`, no network by default. Adapters use mocked HTTP; video tests generate clips with ffmpeg. Markers: `live` (needs the user's go-ahead; none exist yet), `benchmark`, `ffmpeg`. Dedup is compared against a brute-force reference. The plan is in [test_and_acceptance_plan.md](test_and_acceptance_plan.md).

## 20. Extending the system

### Add a platform

1. Write an adapter in `discovery/` that returns `AdapterResult` and never raises.
2. Add it to `KNOWN_PLATFORMS` (`config.py`) and `build_adapters` (`pipeline.py`).
3. Map its licence strings in `eligibility/licenses.py`.
4. Register permitted methods in `method_registry.py`, only with a stated basis in the platform's terms, and update `POLICY_VERSION`.
5. Add URL handling in `ids.py`, a note in `webapp.PLATFORM_NOTES`, tests with mocked responses, and the platform matrix.

### Add a built-in category

Add it to `models.CATEGORIES`, a rule in `CATEGORY_RULES`, a label in `webapp.CATEGORY_LABELS`, queries in `config/queries.yaml`, and check the stage rules in `pipeline.relevance`. For one-off subjects no code is needed: use a topic.

### Change the database

Add a new numbered migration in `db/schema.py`. Never edit an existing one. Writes go through `db/repository.py`.

### Add a vision model

Implement the screener interface (`name`, `version`, `screen(paths)`) in `screening/`. Store output as evidence only.

## 21. Decisions

| Decision | Outcome |
|---|---|
| yt-dlp search fallback | Off, except the Bilibili search setting |
| Fetching YouTube or Bilibili | Only with a recorded operator authorization, private research only |
| Added sources | Internet Archive, Wikimedia Commons, Pixabay, PeerTube |
| Ultralytics AGPL-3.0 | Accepted for private research; the extra is optional and isolated |
| Free-text topics | Dynamic categories with a text check; no detector |
| Wikimedia contact string | Open: idle until set |

## 22. Known limitations

- Free-text topics have no visual relevance check.
- Metadata checks can be wrong in both directions; English plural and -ing handling is simple.
- The detector misses many small and distant weapons.
- Duplicate thresholds have no reviewed validation sample.
- Every adapter is still `unverified` against the full live checklist; free-text topic search has been tested offline only.
- The command-line `--category` option does not accept topics.
- Default configuration paths refer to the development workstation.
- Designed for one local user on one machine.
