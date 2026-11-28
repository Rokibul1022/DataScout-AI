"""Human review workflow: export a queue as CSV, import the reviewer's decisions.

Importing a review is the only way a frame reaches a verified state, and the
only place a judgement that a person is holding a weapon is recorded.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .. import models as m
from ..db.repository import Repository
from ..screening.base import review_priority, summarize

QUEUE_COLUMNS = [
    "frame_id", "image_path", "intended_category", "verification_status", "screening_summary", "priority",
    # filled in by the reviewer:
    "decision", "target_absent_attested", "person_holding_weapon", "reviewer", "notes",
]
_TRUE = {"1", "true", "yes", "y"}
_FALSE = {"0", "false", "no", "n"}


def export_queue(repo: Repository, out_path: Path, *, include_duplicates: bool = False) -> int:
    """Write frames awaiting review, most urgent first. Returns the number of rows."""
    where = "f.verification_status IN ('unreviewed','candidate_positive','candidate_negative') " \
            "AND f.quality_outcome IN ('accepted','quarantine')"
    if not include_duplicates:
        where += " AND (f.in_primary_selection = 1 OR f.quality_outcome = 'quarantine')"
    rows = repo.fetchall(
        f"""SELECT f.frame_id, f.image_path, f.verification_status, f.video_id, f.timestamp_ms,
                   c.primary_category,
                   (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                    ORDER BY s.screened_at DESC LIMIT 1) AS detections
            FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
            WHERE {where}"""
    )
    items = []
    for r in rows:
        detections = json.loads(r["detections"]) if r["detections"] else None
        summary = json.dumps(summarize(detections), sort_keys=True) if detections is not None else ""
        items.append((-review_priority(detections), r["video_id"], r["timestamp_ms"], r, summary))
    items.sort(key=lambda t: t[:3])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(QUEUE_COLUMNS)
        for neg_priority, _v, _t, r, summary in items:
            writer.writerow([r["frame_id"], r["image_path"], r["primary_category"], r["verification_status"],
                             summary, -neg_priority, "", "", "", "", ""])
    return len(items)


def _tristate(value: str | None) -> bool | None:
    text = (value or "").strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return None


def import_reviews(repo: Repository, csv_path: Path) -> dict[str, object]:
    """Apply reviewer decisions. Rows without a decision are ignored; bad rows are reported, not applied."""
    applied, skipped, problems = 0, 0, []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for number, row in enumerate(reader, start=2):
            decision = (row.get("decision") or "").strip().lower()
            if not decision:
                skipped += 1
                continue
            frame_id = (row.get("frame_id") or "").strip()
            reviewer = (row.get("reviewer") or "").strip()
            if decision not in m.REVIEW_ONLY_STATES:
                problems.append(f"line {number}: unknown decision {decision!r}")
                continue
            if not reviewer:
                problems.append(f"line {number}: reviewer is required")
                continue
            attested = _tristate(row.get("target_absent_attested")) is True
            if decision == m.VERIFIED_NEGATIVE and not attested:
                problems.append(
                    f"line {number}: verified_negative requires target_absent_attested to be true"
                )
                continue
            try:
                repo.add_review(
                    frame_id,
                    reviewer=reviewer,
                    decision=decision,
                    target_absent_attested=attested,
                    person_holding_weapon=_tristate(row.get("person_holding_weapon")),
                    notes=(row.get("notes") or "").strip() or None,
                )
                applied += 1
            except KeyError:
                problems.append(f"line {number}: unknown frame {frame_id!r}")
    return {"applied": applied, "skipped_blank": skipped, "problems": problems}
