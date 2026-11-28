"""Manifest and selection export. The database is the source of truth; these files are regenerated.

Unverified frames never carry a label field. Verified selections are built
only from review records.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterable

from .. import models as m
from ..db.repository import Repository
from .organizer import DatasetLayout

LABEL_FIELDS = frozenset({"label", "class", "positive", "negative"})
PURPOSES = ("private_research", "redistribution")


class LabelLeak(Exception):
    """Raised when an export would attach a label to a frame that has not been verified."""


def guard_unverified(record: dict[str, Any]) -> dict[str, Any]:
    if record.get("verification_status") not in m.VERIFIED_STATES:
        leaked = LABEL_FIELDS & set(record)
        if leaked:
            raise LabelLeak(f"unverified frame {record.get('frame_id')} would carry label fields {sorted(leaked)}")
    return record


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    tmp.replace(path)
    return count


_FRAME_SQL = """
SELECT f.*, c.platform, c.url AS source_url, c.primary_category, c.license_normalized, c.usage_restriction,
       c.share_alike, c.content_permission, c.uploader, c.title, v.decision_id,
       (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
        ORDER BY s.screened_at DESC LIMIT 1) AS detections
FROM frames f
JOIN videos v ON v.video_id = f.video_id
JOIN candidates c ON c.candidate_id = f.video_id
ORDER BY f.video_id, f.timestamp_ms
"""


def rejection_reasons(repo: Repository) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in repo.fetchall(
        "SELECT frame_id, filter_name, reason FROM filter_results "
        "WHERE decision IN ('rejected','quarantine') ORDER BY frame_id, filter_name"
    ):
        out.setdefault(r["frame_id"], []).append(f"{r['filter_name']}: {r['reason']}")
    return out


def frame_record(row, reasons: list[str]) -> dict[str, Any]:
    record = {
        "frame_id": row["frame_id"],
        "video_id": row["video_id"],
        "platform": row["platform"],
        "source_url": row["source_url"],
        "timestamp_seconds": row["timestamp_ms"] / 1000.0,
        "sampling_mode": row["sampling_mode"],
        "intended_category": row["primary_category"],
        "verification_status": row["verification_status"],
        "image_path": row["image_path"],
        "width": row["width"],
        "height": row["height"],
        "image_checksum": f"sha256:{row['image_sha256']}" if row["image_sha256"] else None,
        "image_quality_metrics": json.loads(row["quality_metrics"]) if row["quality_metrics"] else None,
        "quality_outcome": row["quality_outcome"],
        "deduplication_status": row["dedup_status"],
        "duplicate_of": row["duplicate_of"],
        "in_primary_selection": bool(row["in_primary_selection"]),
        "relevance_status": row["relevance_status"],
        "relevance_reason": row["relevance_reason"],
        "rejection_reasons": reasons,
        "screening_evidence": json.loads(row["detections"]) if row["detections"] else None,
        # A flag from the screening model that raises review priority. It is not a label,
        # and null means the frame was not screened.
        "person_detected": (any(d.get("class") == "person" for d in json.loads(row["detections"]))
                            if row["detections"] else None),
        "license_normalized": row["license_normalized"],
        "usage_restriction": row["usage_restriction"],
        "share_alike": bool(row["share_alike"]),
        "license_review_status": f"content_{row['content_permission']}",
        "eligibility_decision_id": row["decision_id"],
        "created_at": row["created_at"],
    }
    return guard_unverified(record)


def export_all(repo: Repository, layout: DatasetLayout, *, purpose: str = "private_research") -> dict[str, Any]:
    """Write manifests and selections. A redistribution export excludes restricted frames."""
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}")
    rows = repo.fetchall(_FRAME_SQL)
    reasons = rejection_reasons(repo)
    records = [frame_record(r, reasons.get(r["frame_id"], [])) for r in rows]
    excluded: list[dict[str, str]] = []
    if purpose == "redistribution":
        kept = []
        for rec in records:
            if rec["license_review_status"] != "content_granted":
                excluded.append({"frame_id": rec["frame_id"], "reason": "no granted content permission"})
            elif rec["usage_restriction"] == "private_research_only":
                excluded.append({"frame_id": rec["frame_id"], "reason": "private research only (non-commercial)"})
            elif rec["usage_restriction"] is None:
                excluded.append({"frame_id": rec["frame_id"], "reason": "usage restriction unknown"})
            else:
                kept.append(rec)
        records = kept

    suffix = "" if purpose == "private_research" else f".{purpose}"
    ann, sel = layout.annotations, layout.selections
    summary: dict[str, Any] = {"purpose": purpose}
    summary["frame_manifest"] = _write_jsonl(ann / f"frame_manifest{suffix}.jsonl", records)
    summary["video_manifest"] = _write_jsonl(ann / f"video_manifest{suffix}.jsonl", video_records(repo))

    # Unverified selection: post-dedup frames, no label fields.
    primary = [r for r in records if r["in_primary_selection"]]
    summary["primary_selection"] = _write_jsonl(
        sel / "unverified" / f"primary_selection{suffix}.jsonl",
        ({k: r[k] for k in ("frame_id", "video_id", "image_path", "intended_category",
                             "verification_status", "usage_restriction", "share_alike",
                             "license_normalized")} for r in primary),
    )

    # Verified selections come only from review records.
    allowed = {r["frame_id"] for r in records}
    verified = [dict(r) for r in repo.fetchall(
        """SELECT f.frame_id, f.image_path, f.verification_status, f.video_id, r.review_id, r.reviewer,
                  r.reviewed_at, r.person_holding_weapon, r.target_absent_attested
           FROM frames f JOIN reviews r ON r.frame_id = f.frame_id AND r.decision = f.verification_status
           WHERE f.verification_status IN ('verified_positive','verified_negative')
             AND r.reviewed_at = (SELECT MAX(r2.reviewed_at) FROM reviews r2 WHERE r2.frame_id = f.frame_id)
           GROUP BY f.frame_id ORDER BY f.frame_id"""
    ) if r["frame_id"] in allowed]
    for v in verified:
        v["person_holding_weapon"] = None if v["person_holding_weapon"] is None else bool(v["person_holding_weapon"])
        v["target_absent_attested"] = bool(v["target_absent_attested"])
    summary["verified_labels"] = _write_jsonl(ann / f"verified_labels{suffix}.jsonl", verified)
    summary["verified_positive"] = _write_jsonl(
        sel / "verified" / f"verified_positive{suffix}.jsonl",
        (v for v in verified if v["verification_status"] == m.VERIFIED_POSITIVE))
    summary["verified_negative"] = _write_jsonl(
        sel / "verified" / f"verified_negative{suffix}.jsonl",
        (v for v in verified if v["verification_status"] == m.VERIFIED_NEGATIVE))

    # Predicted boxes: what the detector reported for each selected frame. These are model
    # predictions, not annotations; the field names avoid label vocabulary on purpose.
    predictions = []
    for r in repo.fetchall(
        """SELECT f.frame_id, f.image_path, f.width, f.height, s.model_name, s.model_version, s.detections
           FROM frames f JOIN screening_results s ON s.frame_id = f.frame_id
           WHERE f.in_primary_selection = 1
             AND s.screened_at = (SELECT MAX(s2.screened_at) FROM screening_results s2
                                  WHERE s2.frame_id = f.frame_id)
           ORDER BY f.frame_id"""
    ):
        if r["frame_id"] not in allowed:
            continue
        predictions.append({
            "frame_id": r["frame_id"],
            "image_path": r["image_path"],
            "image_width": r["width"],
            "image_height": r["height"],
            "detector": r["model_name"],
            "detector_version": r["model_version"],
            "predictions": [
                {"object_name": d["class"], "confidence": d["confidence"], "box_xyxy_pixels": d["box"]}
                for d in json.loads(r["detections"])
            ],
            "status": "model prediction, unverified, not ground truth",
        })
    summary["predicted_boxes"] = _write_jsonl(ann / f"predicted_boxes{suffix}.jsonl", predictions)
    summary["predictions_yolo"] = _write_yolo_predictions(sel / f"predictions_yolo{suffix}", predictions)
    if purpose == "private_research":
        summary["final_dataset"] = export_final_folder(repo, layout, predictions)

    if purpose == "redistribution":
        summary["excluded"] = len(excluded)
        _write_jsonl(ann / "export_exclusions.redistribution.jsonl", excluded)
        share_alike = [
            {"frame_id": r["frame_id"], "license": r["license_normalized"], "source_url": r["source_url"]}
            for r in records if r["share_alike"]
        ]
        summary["share_alike"] = _write_jsonl(ann / "attribution_share_alike.redistribution.jsonl", share_alike)
    return summary


FINAL_README = """\
The usable frames of this dataset, one folder per category:

    <category>/images/       the frames that passed the quality filters, the object step and de-duplication
    <category>/predictions/  the detector's predicted boxes for each frame, YOLO text format
                             (class id, x center, y center, width, height, confidence; see classes.txt)
    manifest.csv             one row per frame: source video, time, license, usage, box counts
    evaluation/              the evaluation of this dataset (summary.md is the readable one)

The boxes are model predictions, not annotations. Their accuracy was measured on YouTube-GDD's
human-verified labels, not on these frames; evaluation/summary.md has the numbers and the caveats.
Frames fetched from YouTube are for private research and must not be redistributed.
"""


def export_final_folder(repo: Repository, layout: DatasetLayout, predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """A plain folder of the usable frames and their predicted boxes. Derived, so rebuilt every time."""
    import csv

    final = layout.root / "final_dataset"
    keep_eval = final / "evaluation"
    saved_eval = None
    if keep_eval.is_dir():                                   # the evaluation is written after this step
        saved_eval = {p.name: p.read_bytes() for p in keep_eval.iterdir() if p.is_file()}
    shutil.rmtree(final, ignore_errors=True)
    by_frame = {p["frame_id"]: p for p in predictions}
    rows = repo.fetchall(
        """SELECT f.frame_id, f.image_path, f.timestamp_ms, f.width, f.height, f.verification_status,
                  f.video_id, c.primary_category AS category, c.url, c.title, c.license_normalized,
                  c.usage_restriction, c.platform
           FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.in_primary_selection = 1 ORDER BY c.primary_category, f.video_id, f.timestamp_ms""")
    names: list[str] = []
    for p in predictions:
        for d in p["predictions"]:
            n = str(d["object_name"]).lower()
            if n not in names:
                names.append(n)
    preferred = [n for n in ("person", "gun") if n in names]
    names = preferred + sorted(n for n in names if n not in preferred)
    index = {n: i for i, n in enumerate(names)}
    per_category: dict[str, int] = {}
    final.mkdir(parents=True, exist_ok=True)
    with open(final / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "frame_id", "image", "prediction_file", "seconds", "platform", "source_url", "title",
                    "license", "usage_restriction", "gun_boxes", "person_boxes", "max_gun_confidence",
                    "verification_status"])
        for r in rows:
            src = layout.abs(r["image_path"])
            if not src.is_file():
                continue
            cat = r["category"]
            img_dir, pred_dir = final / cat / "images", final / cat / "predictions"
            img_dir.mkdir(parents=True, exist_ok=True)
            pred_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, img_dir / src.name)
            dets = (by_frame.get(r["frame_id"]) or {}).get("predictions", [])
            lines = []
            for d in dets:
                if not r["width"] or not r["height"]:
                    break
                x1, y1, x2, y2 = d["box_xyxy_pixels"]
                lines.append(f"{index[str(d['object_name']).lower()]} {((x1 + x2) / 2) / r['width']:.6f} "
                             f"{((y1 + y2) / 2) / r['height']:.6f} {(x2 - x1) / r['width']:.6f} "
                             f"{(y2 - y1) / r['height']:.6f} {float(d['confidence']):.4f}")
            (pred_dir / f"{src.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            guns = [d for d in dets if str(d["object_name"]).lower() in ("gun", "handgun", "rifle", "shotgun", "weapon")]
            persons = [d for d in dets if str(d["object_name"]).lower() in ("person", "man", "woman", "boy", "girl")]
            w.writerow([cat, r["frame_id"], f"{cat}/images/{src.name}", f"{cat}/predictions/{src.stem}.txt",
                        r["timestamp_ms"] / 1000.0, r["platform"], r["url"], r["title"], r["license_normalized"],
                        r["usage_restriction"], len(guns), len(persons),
                        max((float(d["confidence"]) for d in guns), default=""), r["verification_status"]])
            per_category[cat] = per_category.get(cat, 0) + 1
    (final / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (final / "README.txt").write_text(FINAL_README, encoding="utf-8")
    if saved_eval:
        keep_eval.mkdir(parents=True, exist_ok=True)
        for name, data in saved_eval.items():
            (keep_eval / name).write_bytes(data)
    return {"folder": str(final), "frames_by_category": per_category}


YOLO_README = """\
These .txt files are the detector's PREDICTED boxes for the selected frames, in YOLO text format:

    <class id> <x center> <y center> <width> <height> <confidence>

Coordinates are normalised to the image size. Class ids are listed in classes.txt.

They are model predictions, not annotations. A person has not checked them, and they contain
misses and false detections. The accuracy of the detector that produced them was measured on
YouTube-GDD's human-verified labels; see reports/detector_benchmark.json and reports/summary.md.
Do not use them as training labels until they have been reviewed.
"""


def _write_yolo_predictions(folder: Path, predictions: list[dict[str, Any]]) -> int:
    """One YOLO-format text file per frame, mirroring the frames folder. Regenerated from the database."""
    shutil.rmtree(folder, ignore_errors=True)          # derived export: rebuilt, never user data
    names: list[str] = []
    for p in predictions:
        for d in p["predictions"]:
            n = str(d["object_name"]).lower()
            if n not in names:
                names.append(n)
    preferred = [n for n in ("person", "gun") if n in names]
    names = preferred + sorted(n for n in names if n not in preferred)
    index = {n: i for i, n in enumerate(names)}
    folder.mkdir(parents=True, exist_ok=True)
    written = 0
    for p in predictions:
        w, h = p.get("image_width"), p.get("image_height")
        if not w or not h:
            continue
        lines = []
        for d in p["predictions"]:
            x1, y1, x2, y2 = d["box_xyxy_pixels"]
            lines.append(f"{index[str(d['object_name']).lower()]} {((x1 + x2) / 2) / w:.6f} {((y1 + y2) / 2) / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f} {float(d['confidence']):.4f}")
        rel = Path(p["image_path"]).relative_to("frames").with_suffix(".txt")
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1
    (folder / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (folder / "README.txt").write_text(YOLO_README, encoding="utf-8")
    return written


def video_records(repo: Repository) -> Iterable[dict[str, Any]]:
    for c in repo.fetchall("SELECT * FROM candidates ORDER BY candidate_id"):
        cid = c["candidate_id"]
        video = repo.get_video(cid)
        decision = repo.latest_decision(cid)
        record = {k: c[k] for k in c.keys() if k not in ("raw_metadata", "score_breakdown", "restrictions")}
        record["share_alike"] = bool(c["share_alike"])
        record["category_conflict"] = bool(c["category_conflict"])
        record["restrictions"] = json.loads(c["restrictions"] or "[]")
        record["intended_category"] = record.pop("primary_category")
        record["queries"] = [
            {"query": q["query"], "category": q["category"], "search_method": q["search_method"]}
            for q in repo.candidate_queries(cid)
        ]
        record["eligibility_decision_id"] = decision["decision_id"] if decision else None
        record["evidence_ids"] = json.loads(decision["evidence_ids"]) if decision else []
        record["decision_reasons"] = json.loads(decision["reasons"]) if decision else []
        if video is not None:
            record["video"] = {k: video[k] for k in video.keys() if k != "probe_json"}
        else:
            record["video"] = None
        yield record
