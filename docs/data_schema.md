# Data Schema

Status: **implemented.** The authoritative schema is `src/video_agent/db/schema.py`; this document describes its shape. Columns added during implementation: `candidates.restrictions`, `candidates.category_conflict`, `candidates.attempts`, `permission_evidence.detail`, `permission_evidence.usage_restriction`, `videos.extraction_error`, `videos.extraction_seconds`, `adapter_status.last_result`, `jobs.summary`. `license_normalized` also accepts `public_domain`.

Related documents: [architecture.md](architecture.md), [platform_matrix.md](platform_matrix.md), [test_and_acceptance_plan.md](test_and_acceptance_plan.md).

## 1. Directory tree

Root: `D:\video_agent_data\raw_dataset\` (configurable). Folder names are intended categories. They are not proof of content.

```
raw_dataset/
  import/                          # user-supplied authorized files awaiting intake
  videos/                          # original source videos, never modified
    cctv/
      weapon_positive/
      hard_negative/
    ordinary_video/
      weapon_positive/
      hard_negative/
    auxiliary_movie/               # kept apart from operational footage
    quarantine/                    # corrupt, incomplete or failed validation
  frames/                          # raw extraction output, never deleted by dedup
    cctv/
      weapon_positive/<candidate_id>/
      hard_negative/<candidate_id>/
    ordinary_video/
      weapon_positive/<candidate_id>/
      hard_negative/<candidate_id>/
    auxiliary_movie/<candidate_id>/
    quarantine/<candidate_id>/     # integrity failures and uncertain frames
  selections/                      # cleaned selections as lists, not copies
    unverified/
      primary_selection.jsonl      # post-dedup frames; every line carries verification_status
    verified/
      verified_positive.jsonl      # built only from review records
      verified_negative.jsonl
    splits/                        # source-level train/val/test recommendations
  annotations/
    frame_manifest.jsonl
    video_manifest.jsonl
    verified_labels.jsonl          # verified_* frames only
    review_queue.csv
    evidence/                      # permission artifacts, referenced by sha256
  reports/
    acquisition_report.json
    frame_quality_report.json
    deduplication_report.json
    dataset_evaluation.json
    dataset_summary.csv
    summary.md
  database/
    dataset_manifest.sqlite
  embeddings/                      # memory-mapped vectors for Level 3 dedup
  logs/                            # structured JSON logs, secrets redacted
```

Separation rules:

- Source videos, raw frames, selections and annotations each have their own top-level folder.
- Auxiliary movie footage never shares a folder with CCTV or ordinary-video footage.
- Selections are lists of frame IDs and paths. The cleaned set is never a second copy of the images.
- Candidates in `pending_review` have no file, so they exist only in the database and `review_queue.csv`.
- `ordinary_video/hard_negative` exists in the tree, but the default query list has no queries for it. It fills only through manual URL lists or local import unless you add queries.

## 2. Categories

| Category value | Videos and frames folder | Default query group |
|---|---|---|
| `cctv_weapon_positive` | `cctv/weapon_positive` | A |
| `ordinary_weapon_positive` | `ordinary_video/weapon_positive` | B |
| `cctv_hard_negative` | `cctv/hard_negative` | C |
| `ordinary_hard_negative` | `ordinary_video/hard_negative` | none by default |
| `auxiliary_movie` | `auxiliary_movie` | D |
| `topic_<slug>` | `topic/<slug>` | the operator's own query |

`topic_<slug>` is a free-text topic: lower-case letters, digits and underscores, derived from the topic's title (`models.topic_category`), with a hash suffix when the title is long or uses another script. The titles are kept in `topics.json` at the dataset root. Topics use the `ordinary_video` quality thresholds. No detector, camera-footage or relevance rule applies to them (`relevance_status` stays `not_evaluated`); their results are checked against the words of the query, in title, tags and the start of the description. A dataset holds either topics or weapon categories, not both (enforced by the web app).

A candidate found by queries from more than one category takes the category of its highest-scoring query and is flagged for review of the conflict.

## 3. Stable identifiers

| ID | Formula | Example |
|---|---|---|
| `candidate_id` | first 16 hex chars of `sha1("{platform}:{platform_video_id}")` | `3f9a1c07b2e44d10` |
| `video_id` | same value as `candidate_id`; one source file per candidate | `3f9a1c07b2e44d10` |
| `frame_id` | `"{candidate_id}_{timestamp_ms:010d}"` | `3f9a1c07b2e44d10_0000012000` |
| frame filename | `"{frame_id}.{ext}"` | `3f9a1c07b2e44d10_0000012000.jpg` |
| `evidence_id`, `review_id`, `decision_id` | UUID4 assigned at insert | |

URLs are canonicalised before hashing (tracking parameters removed, short links expanded to the platform video ID), so the same video reached by different URLs yields one candidate.

Local imports use platform `local` and the file's sha256 as the platform video ID.

## 4. SQLite schema

File: `database/dataset_manifest.sqlite`. WAL mode, foreign keys on. All timestamps are UTC ISO 8601.

DDL below is the intended shape. Column lists may gain fields during implementation; nothing listed will be removed without a migration.

```sql
CREATE TABLE schema_version (
  version     INTEGER PRIMARY KEY,
  applied_at  TEXT NOT NULL
);

CREATE TABLE candidates (
  candidate_id        TEXT PRIMARY KEY,
  platform            TEXT NOT NULL,
  platform_video_id   TEXT NOT NULL,
  url                 TEXT NOT NULL,
  title               TEXT,
  description         TEXT,
  uploader            TEXT,
  uploader_id         TEXT,
  published_at        TEXT,
  duration_seconds    REAL,
  max_height          INTEGER,
  license_raw         TEXT,
  license_normalized  TEXT NOT NULL DEFAULT 'unknown',
      -- cc0 | cc_by | cc_by_sa | cc_by_nc | cc_by_nc_sa | cc_by_nd | cc_by_nc_nd
      -- | platform_standard | unknown
  usage_restriction   TEXT,          -- none | share_alike | private_research_only | NULL when not granted
  share_alike         INTEGER NOT NULL DEFAULT 0,   -- 1 for cc_by_sa and cc_by_nc_sa
  primary_category    TEXT NOT NULL,
  metadata_score      REAL,
  score_breakdown     TEXT,          -- JSON
  state               TEXT NOT NULL DEFAULT 'discovered',
  state_reason        TEXT,
  content_permission  TEXT NOT NULL DEFAULT 'unknown',
  method_permission   TEXT NOT NULL DEFAULT 'unknown',
  review_status       TEXT NOT NULL DEFAULT 'unreviewed',
  discovered_at       TEXT NOT NULL,
  updated_at          TEXT NOT NULL,
  raw_metadata        TEXT,          -- JSON, untrusted
  UNIQUE (platform, platform_video_id)
);

CREATE TABLE candidate_queries (
  candidate_id  TEXT NOT NULL REFERENCES candidates,
  query         TEXT NOT NULL,
  category      TEXT NOT NULL,
  search_method TEXT NOT NULL,       -- official_api | ytdlp_search | manual
  rank_in_query INTEGER,
  found_at      TEXT NOT NULL,
  PRIMARY KEY (candidate_id, query, category)
);

CREATE TABLE permission_evidence (
  evidence_id      TEXT PRIMARY KEY,
  candidate_id     TEXT REFERENCES candidates,   -- NULL when scope is a channel
  kind             TEXT NOT NULL,     -- content | method
  evidence_type    TEXT NOT NULL,     -- see platform_matrix.md
  platform         TEXT NOT NULL,
  method           TEXT,              -- official_direct | ytdlp | local_import
  scope            TEXT,              -- JSON: video IDs or channel IDs
  artifact_path    TEXT,
  artifact_sha256  TEXT,
  issuer           TEXT,
  issued_at        TEXT,
  expires_at       TEXT,
  created_by       TEXT NOT NULL,     -- 'adapter:<name>' or reviewer identity
  created_at       TEXT NOT NULL,
  revokes          TEXT REFERENCES permission_evidence,
  notes            TEXT               -- stored, never read by the policy
);

CREATE TABLE eligibility_decisions (
  decision_id         TEXT PRIMARY KEY,
  candidate_id        TEXT NOT NULL REFERENCES candidates,
  result              TEXT NOT NULL,  -- eligible | pending_review | rejected
  content_permission  TEXT NOT NULL,
  method_permission   TEXT NOT NULL,
  method              TEXT,
  evidence_ids        TEXT NOT NULL,  -- JSON array
  reasons             TEXT NOT NULL,  -- JSON array
  policy_version      TEXT NOT NULL,
  decided_at          TEXT NOT NULL
);

CREATE TABLE videos (
  video_id          TEXT PRIMARY KEY REFERENCES candidates (candidate_id),
  decision_id       TEXT NOT NULL REFERENCES eligibility_decisions,
  acquisition_method TEXT NOT NULL,
  file_path         TEXT NOT NULL,
  file_size_bytes   INTEGER NOT NULL,
  sha256            TEXT NOT NULL,
  duration_seconds  REAL,
  width             INTEGER,
  height            INTEGER,
  frame_rate        REAL,
  codec             TEXT,
  container         TEXT,
  probe_json        TEXT,
  validation_status TEXT NOT NULL,    -- valid | quarantined
  validation_reason TEXT,
  extraction_status TEXT NOT NULL DEFAULT 'not_started',
  extraction_checkpoint_ms INTEGER,
  acquired_at       TEXT NOT NULL
);

CREATE TABLE frames (
  frame_id            TEXT PRIMARY KEY,
  video_id            TEXT NOT NULL REFERENCES videos,
  timestamp_ms        INTEGER NOT NULL,
  sampling_mode       TEXT NOT NULL,  -- fixed | scene | motion
  image_path          TEXT NOT NULL,
  width               INTEGER,
  height              INTEGER,
  image_sha256        TEXT,
  phash               TEXT,           -- 16 hex chars
  quality_metrics     TEXT,           -- JSON
  quality_outcome     TEXT NOT NULL DEFAULT 'not_evaluated',
  dedup_status        TEXT NOT NULL DEFAULT 'not_evaluated',
  duplicate_of        TEXT REFERENCES frames,
  in_primary_selection INTEGER NOT NULL DEFAULT 0,
  verification_status TEXT NOT NULL DEFAULT 'unreviewed',
  created_at          TEXT NOT NULL,
  UNIQUE (video_id, timestamp_ms)
);

CREATE TABLE filter_results (
  frame_id    TEXT NOT NULL REFERENCES frames,
  filter_name TEXT NOT NULL,          -- integrity | blur | exposure | contrast | resolution
  metric      REAL,
  threshold   REAL,
  decision    TEXT NOT NULL,          -- accepted | rejected | quarantine | flagged
  reason      TEXT NOT NULL,
  evaluated_at TEXT NOT NULL,
  PRIMARY KEY (frame_id, filter_name)
);

CREATE TABLE dedup_records (
  frame_id     TEXT NOT NULL REFERENCES frames,
  level        TEXT NOT NULL,         -- exact | perceptual | embedding | temporal
  duplicate_of TEXT NOT NULL REFERENCES frames,
  distance     REAL,
  threshold    REAL,
  recorded_at  TEXT NOT NULL,
  PRIMARY KEY (frame_id, level)
);

CREATE TABLE screening_results (
  frame_id      TEXT NOT NULL REFERENCES frames,
  model_name    TEXT NOT NULL,
  model_version TEXT NOT NULL,
  detections    TEXT NOT NULL,        -- JSON: class, confidence, box
  screened_at   TEXT NOT NULL,
  PRIMARY KEY (frame_id, model_name, model_version)
);

CREATE TABLE reviews (
  review_id    TEXT PRIMARY KEY,
  frame_id     TEXT NOT NULL REFERENCES frames,
  reviewer     TEXT NOT NULL,
  decision     TEXT NOT NULL,         -- verified_positive | verified_negative | ambiguous | rejected
  target_absent_attested INTEGER NOT NULL DEFAULT 0,
  person_holding_weapon  INTEGER,     -- reviewer's answer; NULL if not assessed
  notes        TEXT,
  reviewed_at  TEXT NOT NULL
);

CREATE TABLE adapter_status (
  adapter      TEXT PRIMARY KEY,
  status       TEXT NOT NULL DEFAULT 'unverified',
  verified_at  TEXT,
  detail       TEXT
);

CREATE TABLE jobs (
  job_id      TEXT PRIMARY KEY,
  stage       TEXT NOT NULL,
  started_at  TEXT NOT NULL,
  finished_at TEXT,
  status      TEXT NOT NULL,          -- running | completed | interrupted | failed
  resumed_from TEXT REFERENCES jobs
);

CREATE TABLE job_events (
  event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id     TEXT NOT NULL REFERENCES jobs,
  item_id    TEXT,
  event      TEXT NOT NULL,           -- retry | failure | skip | interrupt | resume
  category   TEXT,                    -- network | rate_limit | policy | disk | corrupt | ...
  detail     TEXT,
  at         TEXT NOT NULL
);
```

## 5. Integrity triggers

| Trigger | Effect |
|---|---|
| `evidence_no_update`, `evidence_no_delete` | Any update or delete on `permission_evidence` aborts. Revocation is a new row with `revokes` set. |
| `decisions_no_update`, `decisions_no_delete` | Eligibility decisions are an audit trail and cannot be altered |
| `frames_verified_requires_review` | Setting `verification_status` to `verified_positive` or `verified_negative` aborts unless a `reviews` row exists for that frame with the same decision |
| `reviews_negative_requires_attestation` | A `verified_negative` review aborts unless `target_absent_attested = 1` |
| `reviews_no_update`, `reviews_no_delete` | A changed mind is a new review row; the latest row sets the status |
| `candidates_state_check` | `state` must be one of the eight defined values |

Transition legality between candidate states is enforced in `repository.py`, which is the only module that writes to the database.

## 6. Verified and unverified frames

- `verification_status` is non-null and defaults to `unreviewed`. It appears on every line of every manifest and selection.
- Automated stages can write only `candidate_positive` and `candidate_negative`.
- A missed detection never produces `candidate_negative` in a weapon-positive category.
- `selections/unverified/primary_selection.jsonl` has no field named `label`, `class`, `positive` or `negative`. It has `intended_category` and `verification_status`.
- `selections/verified/*.jsonl` and `annotations/verified_labels.jsonl` are generated only by joining `frames` to `reviews`. A frame without a review row cannot appear in them.
- The exporter raises an error if asked to write a label field for a frame that is not `verified_*`.
- Whether a person is holding a weapon is stored only in `reviews.person_holding_weapon`. No automated stage writes it. Screening output records detected classes and boxes and nothing about relationships between them.
- No bounding-box annotations are produced. The output is an image dataset with reviewer-assigned frame-level states.

## 7. Deduplication records

| Level | Method | Guarantee | `dedup_status` value |
|---|---|---|---|
| 1 | sha256 of file bytes | Exact | `duplicate_exact` |
| 2 | 64-bit perceptual hash, Hamming distance ≤ `k` | Exact for the configured `k` | `duplicate_perceptual` |
| 3 | Embedding cosine similarity ≥ threshold | Exact search over stored vectors | `duplicate_embedding` |
| 4 | Same video, within the minimum time gap, and similar at level 2 or 3 | Exact | `temporal_redundant` |

Frames kept are `unique`. Frames not yet processed are `not_evaluated`.

**Level 2 search.** The search runs in memory with numpy. There is no segment table in SQLite; `frames.phash` is the only stored form, and the index is rebuilt from it when a dedup run starts.

- *Guarantee.* The 64-bit hash is cut into `k + 1` disjoint segments. Two hashes within distance `k` differ in at most `k` bits, so at least one segment is identical. Comparing every pair that shares a segment therefore finds every pair within distance `k`. No true pair can be missed.
- *Storage.* All hashes are loaded into one `uint64` array, 8 MB per million frames, with a parallel array mapping rows to frame IDs.
- *Index.* For each segment, the rows are sorted once by that segment's value. Rows sharing a value form a bucket.
- *All-pairs pass.* Within each bucket, hashes are compared with vectorised XOR and `np.bitwise_count`, in blocks sized to a memory limit. Pairs at distance ≤ `k` are kept. A pair found through more than one segment is recorded once.
- *Incremental pass.* Hashes from a newly extracted video are looked up against the existing sorted arrays with `np.searchsorted` and compared only to the matching buckets, so adding a video does not repeat the all-pairs pass.
- *Memory.* The hash array, one sort order per segment and one block of distances at a time.
- *Changing `k`.* The index records the `k` it was built for and refuses a query with a larger value. Since the index lives in memory, a new `k` simply builds a new one.

Speed is measured, not assumed: a benchmark at 10k, 100k and 1M hashes is specified in [test_and_acceptance_plan.md](test_and_acceptance_plan.md). This document states no timings because none have been measured yet.

**Level 3 search.** Vectors are stored as float16 in a memory-mapped file under `embeddings/`, with a row-to-frame index in the database. Comparison is exhaustive, in blocks that fit in memory, first within each video and then across videos. Any approximate index substituted later must report its recall against this exhaustive result.

The representative kept from a duplicate group is the earliest frame that passed the quality filters. Every removed frame has a `dedup_records` row naming the level, the representative and the distance. No file is deleted.

## 8. Manifest exports

Exports are regenerated from the database; the database is the source of truth.

`annotations/frame_manifest.jsonl`, one line per frame:

```json
{
  "frame_id": "3f9a1c07b2e44d10_0000012000",
  "video_id": "3f9a1c07b2e44d10",
  "platform": "local",
  "source_url": "file-import:example_clip.mp4",
  "timestamp_seconds": 12.0,
  "intended_category": "cctv_weapon_positive",
  "verification_status": "unreviewed",
  "image_path": "frames/cctv/weapon_positive/3f9a1c07b2e44d10/3f9a1c07b2e44d10_0000012000.jpg",
  "width": 1280,
  "height": 720,
  "image_checksum": "sha256:<64 hex>",
  "image_quality_metrics": {"blur": 84.2, "brightness": 97.5, "contrast": 41.3},
  "quality_outcome": "accepted",
  "deduplication_status": "unique",
  "duplicate_of": null,
  "rejection_reasons": [],
  "screening_evidence": null,
  "license_normalized": "unknown",
  "usage_restriction": "none",
  "share_alike": false,
  "license_review_status": "content_granted:own_content",
  "eligibility_decision_id": "<uuid>",
  "created_at": "2026-10-13T10:00:00Z"
}
```

The values above illustrate the format. They are not results.

`annotations/video_manifest.jsonl`, one line per candidate: all candidate fields including `license_raw`, `license_normalized`, `usage_restriction` and `share_alike`, the queries that found it, state and reason, both permission values, evidence IDs, the decision ID, and for acquired videos the path, size, sha256 and probe fields.

### License fields and export purpose

- `license_normalized`, `usage_restriction` and `share_alike` are stored on the candidate and copied onto every frame line at export, so no frame is separated from its usage terms. The mapping is the license table in [platform_matrix.md](platform_matrix.md).
- When content permission comes from reviewer evidence instead of a license (own content, or written permission), the reviewer records the `usage_restriction` with that evidence. If none is recorded it defaults to `private_research_only`.
- Every export takes a purpose. `private_research` is the default and includes all frames. `redistribution` excludes frames with `usage_restriction = private_research_only` and frames with no granted content permission, writes the excluded frame IDs and reasons to the export log, and lists `share_alike` frames with their license in a separate attribution file.
- A license covers copyright only. These fields say nothing about the privacy of people in the frames or about platform download rules.

`annotations/verified_labels.jsonl`: `frame_id`, `verification_status`, `person_holding_weapon`, `reviewer`, `reviewed_at`, `review_id`. Verified frames only.

`annotations/review_queue.csv`: `frame_id`, `image_path`, `intended_category`, `screening_summary`, `priority`, plus empty columns for the reviewer: `decision`, `target_absent_attested`, `person_holding_weapon`, `reviewer`, `notes`.

## 9. Provenance completeness

A frame has complete provenance when all of these resolve: frame → video → candidate → at least one query or import record → eligibility decision → evidence records → existing artifact files with matching hashes. The evaluation report counts frames that pass and lists the missing link for those that fail.

## 10. Migrations

- `schema_version` records every applied migration.
- Migrations are numbered, forward-only scripts run inside a transaction.
- The database file is copied to a timestamped backup before a migration runs.
- IDs never change meaning between versions.
