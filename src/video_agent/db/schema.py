"""Versioned, forward-only SQLite migrations."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

from ..models import utcnow

_V1 = """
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
  usage_restriction   TEXT,
  share_alike         INTEGER NOT NULL DEFAULT 0,
  restrictions        TEXT NOT NULL DEFAULT '[]',
  primary_category    TEXT NOT NULL,
  category_conflict   INTEGER NOT NULL DEFAULT 0,
  metadata_score      REAL,
  score_breakdown     TEXT,
  state               TEXT NOT NULL DEFAULT 'discovered'
      CHECK (state IN ('discovered','rejected','pending_review','eligible',
                       'acquisition_in_progress','downloaded','failed','processed')),
  state_reason        TEXT,
  content_permission  TEXT NOT NULL DEFAULT 'unknown',
  method_permission   TEXT NOT NULL DEFAULT 'unknown',
  review_status       TEXT NOT NULL DEFAULT 'unreviewed',
  attempts            INTEGER NOT NULL DEFAULT 0,
  discovered_at       TEXT NOT NULL,
  updated_at          TEXT NOT NULL,
  raw_metadata        TEXT,
  UNIQUE (platform, platform_video_id)
);

CREATE TABLE candidate_queries (
  candidate_id  TEXT NOT NULL REFERENCES candidates,
  query         TEXT NOT NULL,
  category      TEXT NOT NULL,
  search_method TEXT NOT NULL,
  rank_in_query INTEGER,
  found_at      TEXT NOT NULL,
  PRIMARY KEY (candidate_id, query, category)
);

CREATE TABLE permission_evidence (
  evidence_id       TEXT PRIMARY KEY,
  candidate_id      TEXT REFERENCES candidates,
  kind              TEXT NOT NULL CHECK (kind IN ('content','method','both')),
  evidence_type     TEXT NOT NULL,
  platform          TEXT NOT NULL,
  method            TEXT,
  scope             TEXT,
  artifact_path     TEXT,
  artifact_sha256   TEXT,
  issuer            TEXT,
  issued_at         TEXT,
  expires_at        TEXT,
  usage_restriction TEXT,
  detail            TEXT,
  created_by        TEXT NOT NULL,
  created_at        TEXT NOT NULL,
  revokes           TEXT REFERENCES permission_evidence,
  notes             TEXT
);
CREATE INDEX idx_evidence_candidate ON permission_evidence (candidate_id);

CREATE TRIGGER evidence_no_update BEFORE UPDATE ON permission_evidence
BEGIN SELECT RAISE(ABORT, 'permission_evidence is append-only'); END;
CREATE TRIGGER evidence_no_delete BEFORE DELETE ON permission_evidence
BEGIN SELECT RAISE(ABORT, 'permission_evidence is append-only'); END;

CREATE TABLE eligibility_decisions (
  decision_id         TEXT PRIMARY KEY,
  candidate_id        TEXT NOT NULL REFERENCES candidates,
  result              TEXT NOT NULL,
  content_permission  TEXT NOT NULL,
  method_permission   TEXT NOT NULL,
  method              TEXT,
  evidence_ids        TEXT NOT NULL,
  reasons             TEXT NOT NULL,
  policy_version      TEXT NOT NULL,
  decided_at          TEXT NOT NULL
);
CREATE INDEX idx_decisions_candidate ON eligibility_decisions (candidate_id);

CREATE TRIGGER decisions_no_update BEFORE UPDATE ON eligibility_decisions
BEGIN SELECT RAISE(ABORT, 'eligibility_decisions is append-only'); END;
CREATE TRIGGER decisions_no_delete BEFORE DELETE ON eligibility_decisions
BEGIN SELECT RAISE(ABORT, 'eligibility_decisions is append-only'); END;

CREATE TABLE videos (
  video_id           TEXT PRIMARY KEY REFERENCES candidates (candidate_id),
  decision_id        TEXT NOT NULL REFERENCES eligibility_decisions,
  acquisition_method TEXT NOT NULL,
  file_path          TEXT NOT NULL,
  file_size_bytes    INTEGER NOT NULL,
  sha256             TEXT NOT NULL,
  duration_seconds   REAL,
  width              INTEGER,
  height             INTEGER,
  frame_rate         REAL,
  codec              TEXT,
  container          TEXT,
  probe_json         TEXT,
  validation_status  TEXT NOT NULL,
  validation_reason  TEXT,
  extraction_status  TEXT NOT NULL DEFAULT 'not_started',
  extraction_checkpoint_ms INTEGER,
  extraction_error   TEXT,
  extraction_seconds REAL,
  acquired_at        TEXT NOT NULL
);

CREATE TABLE frames (
  frame_id             TEXT PRIMARY KEY,
  video_id             TEXT NOT NULL REFERENCES videos,
  timestamp_ms         INTEGER NOT NULL,
  sampling_mode        TEXT NOT NULL,
  image_path           TEXT NOT NULL,
  width                INTEGER,
  height               INTEGER,
  image_sha256         TEXT,
  phash                TEXT,
  quality_metrics      TEXT,
  quality_outcome      TEXT NOT NULL DEFAULT 'not_evaluated',
  dedup_status         TEXT NOT NULL DEFAULT 'not_evaluated',
  duplicate_of         TEXT REFERENCES frames,
  in_primary_selection INTEGER NOT NULL DEFAULT 0,
  verification_status  TEXT NOT NULL DEFAULT 'unreviewed'
      CHECK (verification_status IN ('unreviewed','candidate_positive','candidate_negative',
                                     'verified_positive','verified_negative','ambiguous','rejected')),
  created_at           TEXT NOT NULL,
  UNIQUE (video_id, timestamp_ms)
);
CREATE INDEX idx_frames_video ON frames (video_id);

CREATE TABLE reviews (
  review_id    TEXT PRIMARY KEY,
  frame_id     TEXT NOT NULL REFERENCES frames,
  reviewer     TEXT NOT NULL CHECK (length(trim(reviewer)) > 0),
  decision     TEXT NOT NULL
      CHECK (decision IN ('verified_positive','verified_negative','ambiguous','rejected')),
  target_absent_attested INTEGER NOT NULL DEFAULT 0,
  person_holding_weapon  INTEGER,
  notes        TEXT,
  reviewed_at  TEXT NOT NULL
);
CREATE INDEX idx_reviews_frame ON reviews (frame_id);

CREATE TRIGGER reviews_negative_requires_attestation BEFORE INSERT ON reviews
WHEN NEW.decision = 'verified_negative' AND NEW.target_absent_attested != 1
BEGIN SELECT RAISE(ABORT, 'verified_negative requires target_absent_attested'); END;
CREATE TRIGGER reviews_no_update BEFORE UPDATE ON reviews
BEGIN SELECT RAISE(ABORT, 'reviews is append-only'); END;
CREATE TRIGGER reviews_no_delete BEFORE DELETE ON reviews
BEGIN SELECT RAISE(ABORT, 'reviews is append-only'); END;

CREATE TRIGGER frames_review_state_requires_review_upd
BEFORE UPDATE OF verification_status ON frames
WHEN NEW.verification_status IN ('verified_positive','verified_negative','ambiguous','rejected')
 AND NOT EXISTS (SELECT 1 FROM reviews r
                 WHERE r.frame_id = NEW.frame_id AND r.decision = NEW.verification_status)
BEGIN SELECT RAISE(ABORT, 'this verification_status requires a matching review row'); END;
CREATE TRIGGER frames_review_state_requires_review_ins
BEFORE INSERT ON frames
WHEN NEW.verification_status IN ('verified_positive','verified_negative','ambiguous','rejected')
BEGIN SELECT RAISE(ABORT, 'a new frame cannot start in a review-only state'); END;

CREATE TABLE filter_results (
  frame_id     TEXT NOT NULL REFERENCES frames,
  filter_name  TEXT NOT NULL,
  metric       REAL,
  threshold    REAL,
  decision     TEXT NOT NULL,
  reason       TEXT NOT NULL,
  evaluated_at TEXT NOT NULL,
  PRIMARY KEY (frame_id, filter_name)
);

CREATE TABLE dedup_records (
  frame_id     TEXT NOT NULL REFERENCES frames,
  level        TEXT NOT NULL,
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
  detections    TEXT NOT NULL,
  screened_at   TEXT NOT NULL,
  PRIMARY KEY (frame_id, model_name, model_version)
);

CREATE TABLE adapter_status (
  adapter      TEXT PRIMARY KEY,
  status       TEXT NOT NULL DEFAULT 'unverified',
  last_result  TEXT,
  verified_at  TEXT,
  detail       TEXT,
  updated_at   TEXT
);

CREATE TABLE jobs (
  job_id       TEXT PRIMARY KEY,
  stage        TEXT NOT NULL,
  started_at   TEXT NOT NULL,
  finished_at  TEXT,
  status       TEXT NOT NULL,
  resumed_from TEXT REFERENCES jobs,
  summary      TEXT
);

CREATE TABLE job_events (
  event_id  INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id    TEXT NOT NULL REFERENCES jobs,
  item_id   TEXT,
  event     TEXT NOT NULL,
  category  TEXT,
  detail    TEXT,
  at        TEXT NOT NULL
);
"""

# Scene relevance is separate from image quality and from label verification.
_V2 = """
ALTER TABLE frames ADD COLUMN relevance_status TEXT NOT NULL DEFAULT 'not_evaluated';
ALTER TABLE frames ADD COLUMN relevance_reason TEXT;
"""

# Metadata check of a candidate against its category: match | partial | mismatch | not_checked.
_V3 = """
ALTER TABLE candidates ADD COLUMN category_match TEXT;
"""

# A source video can be removed once its frames are extracted; the record says when. A second
# detector's opinion on the kept frames is stored apart from the primary detections.
_V4 = """
ALTER TABLE videos ADD COLUMN source_deleted_at TEXT;

CREATE TABLE second_opinion (
  frame_id      TEXT NOT NULL REFERENCES frames,
  model_name    TEXT NOT NULL,
  model_version TEXT NOT NULL,
  detections    TEXT NOT NULL,
  checked_at    TEXT NOT NULL,
  PRIMARY KEY (frame_id, model_name, model_version)
);
"""

_V5 = """
CREATE TABLE scene_scores (
  frame_id    TEXT NOT NULL REFERENCES frames,
  model       TEXT NOT NULL,
  camera_prob REAL NOT NULL,
  scored_at   TEXT NOT NULL,
  PRIMARY KEY (frame_id, model)
);
"""

MIGRATIONS: list[tuple[int, str]] = [(1, _V1), (2, _V2), (3, _V3), (4, _V4), (5, _V5)]
LATEST_VERSION = MIGRATIONS[-1][0]


def current_version(conn: sqlite3.Connection) -> int:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
    return row[0] or 0


def migrate(conn: sqlite3.Connection, db_path: Path | None = None) -> int:
    """Apply pending migrations. A populated database is backed up first."""
    version = current_version(conn)
    pending = [(v, sql) for v, sql in MIGRATIONS if v > version]
    if not pending:
        return version
    if version > 0 and db_path is not None and Path(db_path).is_file():
        stamp = utcnow().replace(":", "").replace("-", "")
        shutil.copy2(db_path, Path(db_path).with_suffix(f".v{version}.{stamp}.bak"))
    for v, sql in pending:
        # executescript commits implicitly, so the version row is written in the same script.
        conn.executescript(
            "BEGIN;\n" + sql + f"\nINSERT INTO schema_version VALUES ({v}, '{utcnow()}');\nCOMMIT;"
        )
    return pending[-1][0]
