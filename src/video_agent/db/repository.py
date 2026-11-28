"""The persistence layer. All writes go through this module, inside transactions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .. import models as m
from ..ids import candidate_id as make_candidate_id
from ..models import utcnow
from .schema import migrate


class IllegalTransition(Exception):
    pass


_CANDIDATE_META = (
    "url",
    "title",
    "description",
    "uploader",
    "uploader_id",
    "published_at",
    "duration_seconds",
    "max_height",
    "license_raw",
    "license_normalized",
    "raw_metadata",
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


class Repository:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.path = str(db_path)
        self.in_memory = self.path == ":memory:"
        if not self.in_memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if not self.in_memory:
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA synchronous = NORMAL")
        self.schema_version = migrate(self.conn, None if self.in_memory else Path(self.path))
        self._depth = 0

    def close(self) -> None:
        self.conn.close()

    # --- transactions and reads -------------------------------------------

    @contextmanager
    def tx(self) -> Iterator[None]:
        if self._depth == 0:
            self.conn.execute("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self.conn.execute("ROLLBACK")
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                self.conn.execute("COMMIT")

    def fetchall(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchall()

    def fetchone(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        row = self.fetchone(sql, params)
        return row[0] if row else None

    # --- candidates -------------------------------------------------------

    def upsert_candidate(
        self,
        cand: Mapping[str, Any],
        *,
        query: str,
        category: str,
        search_method: str,
        rank_in_query: int | None = None,
    ) -> tuple[str, bool]:
        """Insert or merge a candidate. Returns (candidate_id, created)."""
        if not m.is_category(category):
            raise ValueError(f"unknown category {category!r}")
        cid = make_candidate_id(cand["platform"], cand["platform_video_id"])
        now = utcnow()
        with self.tx():
            existing = self.fetchone("SELECT * FROM candidates WHERE candidate_id = ?", (cid,))
            if existing is None:
                self.conn.execute(
                    """INSERT INTO candidates (candidate_id, platform, platform_video_id, url, title,
                         description, uploader, uploader_id, published_at, duration_seconds, max_height,
                         license_raw, license_normalized, restrictions, primary_category,
                         discovered_at, updated_at, raw_metadata)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        cid,
                        cand["platform"],
                        cand["platform_video_id"],
                        cand["url"],
                        cand.get("title"),
                        cand.get("description"),
                        cand.get("uploader"),
                        cand.get("uploader_id"),
                        cand.get("published_at"),
                        cand.get("duration_seconds"),
                        cand.get("max_height"),
                        cand.get("license_raw"),
                        cand.get("license_normalized") or "unknown",
                        _json(sorted(cand.get("restrictions") or [])),
                        category,
                        now,
                        now,
                        _json(cand.get("raw_metadata")) if cand.get("raw_metadata") is not None else None,
                    ),
                )
            else:
                sets, params = [], []
                for field in _CANDIDATE_META:
                    value = cand.get(field)
                    if value is None:
                        continue
                    if field == "raw_metadata":
                        value = _json(value)
                    if existing[field] != value:
                        sets.append(f"{field} = ?")
                        params.append(value)
                if cand.get("restrictions") is not None:
                    merged = sorted(set(json.loads(existing["restrictions"])) | set(cand["restrictions"]))
                    if _json(merged) != existing["restrictions"]:
                        sets.append("restrictions = ?")
                        params.append(_json(merged))
                known = {
                    r["category"]
                    for r in self.fetchall(
                        "SELECT DISTINCT category FROM candidate_queries WHERE candidate_id = ?", (cid,)
                    )
                } | {existing["primary_category"]}
                if category not in known and not existing["category_conflict"]:
                    sets.append("category_conflict = 1")
                if sets:
                    sets.append("updated_at = ?")
                    params.append(now)
                    self.conn.execute(
                        f"UPDATE candidates SET {', '.join(sets)} WHERE candidate_id = ?", (*params, cid)
                    )
            self.conn.execute(
                """INSERT OR IGNORE INTO candidate_queries
                     (candidate_id, query, category, search_method, rank_in_query, found_at)
                   VALUES (?,?,?,?,?,?)""",
                (cid, query, category, search_method, rank_in_query, now),
            )
        return cid, existing is None

    def get_candidate(self, cid: str) -> sqlite3.Row | None:
        return self.fetchone("SELECT * FROM candidates WHERE candidate_id = ?", (cid,))

    def list_candidates(self, states: Iterable[str] | None = None) -> list[sqlite3.Row]:
        if states is None:
            return self.fetchall("SELECT * FROM candidates ORDER BY candidate_id")
        states = list(states)
        marks = ",".join("?" * len(states))
        return self.fetchall(
            f"SELECT * FROM candidates WHERE state IN ({marks}) "
            "ORDER BY metadata_score DESC, candidate_id",
            states,
        )

    def candidate_queries(self, cid: str) -> list[sqlite3.Row]:
        return self.fetchall(
            "SELECT * FROM candidate_queries WHERE candidate_id = ? ORDER BY found_at, query", (cid,)
        )

    def set_candidate_state(self, cid: str, new_state: str, reason: str | None = None) -> None:
        if new_state not in m.CANDIDATE_STATES:
            raise ValueError(f"unknown state {new_state!r}")
        with self.tx():
            row = self.get_candidate(cid)
            if row is None:
                raise KeyError(cid)
            old = row["state"]
            if old != new_state and new_state not in m.LEGAL_TRANSITIONS[old]:
                raise IllegalTransition(f"{cid}: {old} -> {new_state} is not allowed")
            self.conn.execute(
                "UPDATE candidates SET state = ?, state_reason = ?, updated_at = ? WHERE candidate_id = ?",
                (new_state, reason, utcnow(), cid),
            )

    def update_candidate(self, cid: str, **fields: Any) -> None:
        allowed = {
            "metadata_score",
            "score_breakdown",
            "category_match",
            "primary_category",
            "license_normalized",
            "usage_restriction",
            "share_alike",
            "content_permission",
            "method_permission",
            "attempts",
            "review_status",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"cannot update fields: {sorted(unknown)}")
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.tx():
            self.conn.execute(
                f"UPDATE candidates SET {sets}, updated_at = ? WHERE candidate_id = ?",
                (*fields.values(), utcnow(), cid),
            )

    def reset_stale_in_progress(self) -> list[str]:
        """Return rows left in acquisition_in_progress by a dead process to eligible."""
        rows = self.fetchall(
            "SELECT candidate_id FROM candidates WHERE state = ?", (m.ACQUISITION_IN_PROGRESS,)
        )
        ids = [r["candidate_id"] for r in rows]
        with self.tx():
            for cid in ids:
                self.set_candidate_state(cid, m.ELIGIBLE, "reset after interrupted acquisition")
        return ids

    # --- evidence and decisions -------------------------------------------

    def add_evidence(self, ev: Mapping[str, Any]) -> str:
        evidence_id = ev.get("evidence_id") or str(uuid.uuid4())
        with self.tx():
            self.conn.execute(
                """INSERT INTO permission_evidence (evidence_id, candidate_id, kind, evidence_type,
                     platform, method, scope, artifact_path, artifact_sha256, issuer, issued_at,
                     expires_at, usage_restriction, detail, created_by, created_at, revokes, notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    evidence_id,
                    ev.get("candidate_id"),
                    ev.get("kind") or "method",
                    ev["evidence_type"],
                    ev["platform"],
                    ev.get("method"),
                    _json(ev["scope"]) if ev.get("scope") is not None else None,
                    ev.get("artifact_path"),
                    ev.get("artifact_sha256"),
                    ev.get("issuer"),
                    ev.get("issued_at"),
                    ev.get("expires_at"),
                    ev.get("usage_restriction"),
                    _json(ev["detail"]) if ev.get("detail") is not None else None,
                    ev["created_by"],
                    ev.get("created_at") or utcnow(),
                    ev.get("revokes"),
                    ev.get("notes"),
                ),
            )
        return evidence_id

    def revoke_evidence(self, evidence_id: str, revoked_by: str, notes: str | None = None) -> str:
        original = self.fetchone(
            "SELECT * FROM permission_evidence WHERE evidence_id = ?", (evidence_id,)
        )
        if original is None:
            raise KeyError(evidence_id)
        return self.add_evidence(
            {
                "candidate_id": original["candidate_id"],
                "kind": original["kind"],
                "evidence_type": "revocation",
                "platform": original["platform"],
                "method": original["method"],
                "created_by": revoked_by,
                "revokes": evidence_id,
                "notes": notes,
            }
        )

    def evidence_for(self, cand: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Evidence attached to this candidate, plus channel-scoped evidence for its platform."""
        rows = self.fetchall(
            """SELECT * FROM permission_evidence
               WHERE candidate_id = ? OR (candidate_id IS NULL AND platform = ?)
               ORDER BY created_at, evidence_id""",
            (cand["candidate_id"], cand["platform"]),
        )
        out = []
        for r in rows:
            d = dict(r)
            d["scope"] = json.loads(d["scope"]) if d["scope"] else None
            d["detail"] = json.loads(d["detail"]) if d["detail"] else None
            out.append(d)
        return out

    def has_adapter_evidence(self, cid: str, evidence_type: str, response_sha256: str) -> bool:
        rows = self.fetchall(
            "SELECT detail FROM permission_evidence WHERE candidate_id = ? AND evidence_type = ?",
            (cid, evidence_type),
        )
        return any(json.loads(r["detail"] or "{}").get("response_sha256") == response_sha256 for r in rows)

    def add_decision(self, cid: str, decision: Any, policy_version: str) -> str:
        decision_id = str(uuid.uuid4())
        with self.tx():
            self.conn.execute(
                """INSERT INTO eligibility_decisions (decision_id, candidate_id, result,
                     content_permission, method_permission, method, evidence_ids, reasons,
                     policy_version, decided_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    decision_id,
                    cid,
                    decision.result,
                    decision.content_permission,
                    decision.method_permission,
                    decision.method,
                    _json(list(decision.evidence_ids)),
                    _json(list(decision.reasons)),
                    policy_version,
                    utcnow(),
                ),
            )
            self.update_candidate(
                cid,
                content_permission=decision.content_permission,
                method_permission=decision.method_permission,
                usage_restriction=decision.usage_restriction,
                share_alike=int(decision.share_alike),
            )
        return decision_id

    def latest_decision(self, cid: str) -> sqlite3.Row | None:
        return self.fetchone(
            "SELECT * FROM eligibility_decisions WHERE candidate_id = ? ORDER BY decided_at DESC, rowid DESC",
            (cid,),
        )

    # --- videos -----------------------------------------------------------

    def upsert_video(self, v: Mapping[str, Any]) -> None:
        cols = (
            "video_id",
            "decision_id",
            "acquisition_method",
            "file_path",
            "file_size_bytes",
            "sha256",
            "duration_seconds",
            "width",
            "height",
            "frame_rate",
            "codec",
            "container",
            "probe_json",
            "validation_status",
            "validation_reason",
            "acquired_at",
        )
        values = [v.get(c) for c in cols]
        updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "video_id")
        with self.tx():
            self.conn.execute(
                f"INSERT INTO videos ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                f"ON CONFLICT(video_id) DO UPDATE SET {updates}",
                values,
            )

    def get_video(self, video_id: str) -> sqlite3.Row | None:
        return self.fetchone("SELECT * FROM videos WHERE video_id = ?", (video_id,))

    def update_video(self, video_id: str, **fields: Any) -> None:
        allowed = {
            "extraction_status",
            "extraction_checkpoint_ms",
            "extraction_error",
            "extraction_seconds",
            "validation_status",
            "validation_reason",
            "file_path",
            "source_deleted_at",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"cannot update fields: {sorted(unknown)}")
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.tx():
            self.conn.execute(f"UPDATE videos SET {sets} WHERE video_id = ?", (*fields.values(), video_id))

    def add_second_opinion(self, frame_id: str, model_name: str, model_version: str, detections: list) -> None:
        with self.tx():
            self.conn.execute(
                """INSERT INTO second_opinion (frame_id, model_name, model_version, detections, checked_at)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(frame_id, model_name, model_version) DO UPDATE SET
                     detections = excluded.detections, checked_at = excluded.checked_at""",
                (frame_id, model_name, model_version, _json(detections), utcnow()),
            )

    def add_scene_score(self, frame_id: str, model: str, camera_prob: float) -> None:
        with self.tx():
            self.conn.execute(
                """INSERT INTO scene_scores (frame_id, model, camera_prob, scored_at) VALUES (?,?,?,?)
                   ON CONFLICT(frame_id, model) DO UPDATE SET
                     camera_prob = excluded.camera_prob, scored_at = excluded.scored_at""",
                (frame_id, model, float(camera_prob), utcnow()),
            )

    # --- frames -----------------------------------------------------------

    def upsert_frame(self, f: Mapping[str, Any]) -> None:
        with self.tx():
            self.conn.execute(
                """INSERT INTO frames (frame_id, video_id, timestamp_ms, sampling_mode, image_path,
                     width, height, image_sha256, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(frame_id) DO UPDATE SET
                     image_path = excluded.image_path, width = excluded.width,
                     height = excluded.height, image_sha256 = excluded.image_sha256""",
                (
                    f["frame_id"],
                    f["video_id"],
                    f["timestamp_ms"],
                    f["sampling_mode"],
                    f["image_path"],
                    f.get("width"),
                    f.get("height"),
                    f.get("image_sha256"),
                    utcnow(),
                ),
            )

    def set_frame_quality(
        self,
        frame_id: str,
        *,
        outcome: str,
        metrics: Mapping[str, Any],
        results: Iterable[Mapping[str, Any]],
        image_path: str | None = None,
        width: int | None = None,
        height: int | None = None,
        phash: str | None = None,
    ) -> None:
        now = utcnow()
        with self.tx():
            self.conn.execute(
                """UPDATE frames SET quality_outcome = ?, quality_metrics = ?,
                     image_path = COALESCE(?, image_path), width = COALESCE(?, width),
                     height = COALESCE(?, height), phash = COALESCE(?, phash)
                   WHERE frame_id = ?""",
                (outcome, _json(metrics), image_path, width, height, phash, frame_id),
            )
            for r in results:
                self.conn.execute(
                    """INSERT INTO filter_results (frame_id, filter_name, metric, threshold, decision,
                         reason, evaluated_at) VALUES (?,?,?,?,?,?,?)
                       ON CONFLICT(frame_id, filter_name) DO UPDATE SET metric = excluded.metric,
                         threshold = excluded.threshold, decision = excluded.decision,
                         reason = excluded.reason, evaluated_at = excluded.evaluated_at""",
                    (frame_id, r["filter_name"], r.get("metric"), r.get("threshold"), r["decision"],
                     r["reason"], now),
                )

    def set_frame_dedup(
        self,
        frame_id: str,
        *,
        status: str,
        duplicate_of: str | None,
        selected: bool,
        level: str | None = None,
        distance: float | None = None,
        threshold: float | None = None,
    ) -> None:
        with self.tx():
            self.conn.execute(
                "UPDATE frames SET dedup_status = ?, duplicate_of = ?, in_primary_selection = ? "
                "WHERE frame_id = ?",
                (status, duplicate_of, int(selected), frame_id),
            )
            self.conn.execute("DELETE FROM dedup_records WHERE frame_id = ?", (frame_id,))
            if duplicate_of is not None and level is not None:
                self.conn.execute(
                    "INSERT INTO dedup_records (frame_id, level, duplicate_of, distance, threshold, recorded_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (frame_id, level, duplicate_of, distance, threshold, utcnow()),
                )

    def set_frame_relevance(self, frame_id: str, status: str, reason: str | None) -> None:
        if status not in ("relevant", "not_relevant", "not_evaluated"):
            raise ValueError(f"unknown relevance status {status!r}")
        with self.tx():
            self.conn.execute(
                "UPDATE frames SET relevance_status = ?, relevance_reason = ? WHERE frame_id = ?",
                (status, reason, frame_id),
            )

    def add_screening(self, frame_id: str, model_name: str, model_version: str, detections: list) -> None:
        with self.tx():
            self.conn.execute(
                """INSERT INTO screening_results (frame_id, model_name, model_version, detections, screened_at)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(frame_id, model_name, model_version) DO UPDATE SET
                     detections = excluded.detections, screened_at = excluded.screened_at""",
                (frame_id, model_name, model_version, _json(detections), utcnow()),
            )

    def set_automated_verification(self, frame_id: str, status: str) -> bool:
        """Set a candidate_* hint. Never overwrites a state written by human review."""
        if status not in m.AUTOMATED_STATES:
            raise ValueError("automated stages may only write candidate_positive or candidate_negative")
        with self.tx():
            cur = self.conn.execute(
                "UPDATE frames SET verification_status = ? WHERE frame_id = ? "
                "AND verification_status IN ('unreviewed','candidate_positive','candidate_negative')",
                (status, frame_id),
            )
        return cur.rowcount > 0

    def add_review(
        self,
        frame_id: str,
        *,
        reviewer: str,
        decision: str,
        target_absent_attested: bool = False,
        person_holding_weapon: bool | None = None,
        notes: str | None = None,
    ) -> str:
        """Record a human review and apply it. The only path to a verified state."""
        if decision not in m.REVIEW_ONLY_STATES:
            raise ValueError(f"invalid review decision {decision!r}")
        if not reviewer or not reviewer.strip():
            raise ValueError("reviewer is required")
        review_id = str(uuid.uuid4())
        with self.tx():
            if self.fetchone("SELECT 1 FROM frames WHERE frame_id = ?", (frame_id,)) is None:
                raise KeyError(f"unknown frame {frame_id}")
            self.conn.execute(
                """INSERT INTO reviews (review_id, frame_id, reviewer, decision, target_absent_attested,
                     person_holding_weapon, notes, reviewed_at) VALUES (?,?,?,?,?,?,?,?)""",
                (
                    review_id,
                    frame_id,
                    reviewer.strip(),
                    decision,
                    int(bool(target_absent_attested)),
                    None if person_holding_weapon is None else int(bool(person_holding_weapon)),
                    notes,
                    utcnow(),
                ),
            )
            self.conn.execute(
                "UPDATE frames SET verification_status = ? WHERE frame_id = ?", (decision, frame_id)
            )
        return review_id

    # --- adapters and jobs ------------------------------------------------

    def record_adapter_result(self, adapter: str, last_result: str, detail: str | None = None) -> None:
        """Record what an adapter returned. Does not change its verification status."""
        with self.tx():
            self.conn.execute(
                """INSERT INTO adapter_status (adapter, status, last_result, detail, updated_at)
                   VALUES (?, 'unverified', ?, ?, ?)
                   ON CONFLICT(adapter) DO UPDATE SET last_result = excluded.last_result,
                     detail = excluded.detail, updated_at = excluded.updated_at""",
                (adapter, last_result, detail, utcnow()),
            )

    def set_adapter_status(self, adapter: str, status: str, detail: str | None = None) -> None:
        now = utcnow()
        with self.tx():
            self.conn.execute(
                """INSERT INTO adapter_status (adapter, status, detail, verified_at, updated_at)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(adapter) DO UPDATE SET status = excluded.status, detail = excluded.detail,
                     verified_at = excluded.verified_at, updated_at = excluded.updated_at""",
                (adapter, status, detail, now if status == m.A_OPERATIONAL else None, now),
            )

    def start_job(self, stage: str) -> str:
        """Start a job. A previous unfinished job of the same stage is marked interrupted."""
        job_id = str(uuid.uuid4())
        now = utcnow()
        with self.tx():
            stale = self.fetchall(
                "SELECT job_id FROM jobs WHERE stage = ? AND status = 'running' ORDER BY started_at", (stage,)
            )
            resumed_from = None
            for row in stale:
                self.conn.execute(
                    "UPDATE jobs SET status = 'interrupted', finished_at = ? WHERE job_id = ?",
                    (now, row["job_id"]),
                )
                self.conn.execute(
                    "INSERT INTO job_events (job_id, event, category, detail, at) VALUES (?,?,?,?,?)",
                    (row["job_id"], "interrupt", "process", "job did not finish", now),
                )
                resumed_from = row["job_id"]
            self.conn.execute(
                "INSERT INTO jobs (job_id, stage, started_at, status, resumed_from) VALUES (?,?,?,?,?)",
                (job_id, stage, now, "running", resumed_from),
            )
            if resumed_from:
                self.conn.execute(
                    "INSERT INTO job_events (job_id, event, category, detail, at) VALUES (?,?,?,?,?)",
                    (job_id, "resume", "process", f"resumed from {resumed_from}", now),
                )
        return job_id

    def finish_job(self, job_id: str, status: str = "completed", summary: Mapping[str, Any] | None = None) -> None:
        with self.tx():
            self.conn.execute(
                "UPDATE jobs SET status = ?, finished_at = ?, summary = ? WHERE job_id = ?",
                (status, utcnow(), _json(summary) if summary is not None else None, job_id),
            )

    def add_event(
        self, job_id: str, event: str, *, item_id: str | None = None, category: str | None = None,
        detail: str | None = None,
    ) -> None:
        with self.tx():
            self.conn.execute(
                "INSERT INTO job_events (job_id, item_id, event, category, detail, at) VALUES (?,?,?,?,?,?)",
                (job_id, item_id, event, category, detail, utcnow()),
            )
