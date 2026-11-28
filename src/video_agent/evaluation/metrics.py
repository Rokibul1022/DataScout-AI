"""Dataset evaluation, computed from the manifest database and the files on disk.

These are operational metrics about the pipeline and the dataset. They are not
model-performance metrics. Anything that has not been processed is reported as
"not_evaluated", never as zero.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any, Sequence

import numpy as np

from .. import models as m
from ..dataset.organizer import DatasetLayout
from ..db.repository import Repository
from ..screening.base import summarize

NE = "not_evaluated"


def rate(numerator: float, denominator: float, formula: str) -> dict[str, Any]:
    """A rate with its formula and denominator. A zero denominator is not_evaluated."""
    return {
        "value": round(numerator / denominator, 4) if denominator else NE,
        "numerator": numerator,
        "denominator": denominator,
        "formula": formula,
    }


def distribution(values: Sequence[float]) -> dict[str, Any] | str:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return NE
    arr = np.asarray(clean)
    q = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "count": int(arr.size), "min": round(float(arr.min()), 3), "p10": round(float(q[0]), 3),
        "p25": round(float(q[1]), 3), "median": round(float(q[2]), 3), "p75": round(float(q[3]), 3),
        "p90": round(float(q[4]), 3), "max": round(float(arr.max()), 3), "mean": round(float(arr.mean()), 3),
    }


def _counts(repo: Repository, sql: str, params: Sequence[Any] = ()) -> dict[str, int]:
    return {str(r[0]): int(r[1]) for r in repo.fetchall(sql, params)}


# --- sections -------------------------------------------------------------


def acquisition_metrics(repo: Repository) -> dict[str, Any]:
    total = repo.scalar("SELECT COUNT(*) FROM candidates")
    if not total:
        return {"status": NE, "reason": "no candidates have been discovered"}
    states = _counts(repo, "SELECT state, COUNT(*) FROM candidates GROUP BY state")
    valid = repo.scalar("SELECT COUNT(*) FROM videos WHERE validation_status = 'valid'")
    quarantined = repo.scalar("SELECT COUNT(*) FROM videos WHERE validation_status = 'quarantined'")
    attempted = repo.scalar("SELECT COUNT(*) FROM candidates WHERE attempts > 0")
    failed = states.get(m.FAILED, 0)
    return {
        "candidates_discovered": total,
        "candidates_by_state": states,
        "candidates_rejected": states.get(m.REJECTED, 0),
        "candidates_pending_review": states.get(m.PENDING_REVIEW, 0),
        "candidates_eligible_now": states.get(m.ELIGIBLE, 0),
        "candidates_ever_eligible": repo.scalar(
            "SELECT COUNT(DISTINCT candidate_id) FROM eligibility_decisions WHERE result = 'eligible'"),
        "successful_downloads": valid,
        "failed_downloads": failed,
        "quarantined_files": quarantined,
        "acquisition_success_rate": rate(
            valid, attempted,
            "videos that downloaded and passed validation / candidates on which acquisition was attempted"),
        "eligibility_rate": rate(
            repo.scalar("SELECT COUNT(DISTINCT candidate_id) FROM eligibility_decisions WHERE result = 'eligible'"),
            total, "candidates ever judged eligible / candidates discovered"),
        "candidates_by_platform": _counts(repo, "SELECT platform, COUNT(*) FROM candidates GROUP BY platform"),
        "content_permission": _counts(
            repo, "SELECT content_permission, COUNT(*) FROM candidates GROUP BY content_permission"),
        "method_permission": _counts(
            repo, "SELECT method_permission, COUNT(*) FROM candidates GROUP BY method_permission"),
        "licenses": _counts(repo, "SELECT license_normalized, COUNT(*) FROM candidates GROUP BY license_normalized"),
        "adapters": [dict(r) for r in repo.fetchall(
            "SELECT adapter, status, last_result, detail, verified_at FROM adapter_status ORDER BY adapter")],
        "note": "Metadata scores rank candidates; they are not visual verification.",
    }


def extraction_metrics(repo: Repository) -> dict[str, Any]:
    started = repo.scalar("SELECT COUNT(*) FROM videos WHERE extraction_status != 'not_started'")
    if not started:
        return {"status": NE, "reason": "no video has been through frame extraction"}
    statuses = _counts(repo, "SELECT extraction_status, COUNT(*) FROM videos GROUP BY extraction_status")
    frames = repo.scalar("SELECT COUNT(*) FROM frames")
    ok = statuses.get("completed", 0) + statuses.get("partial", 0)
    seconds = repo.scalar("SELECT SUM(extraction_seconds) FROM videos") or 0
    return {
        "videos_by_extraction_status": statuses,
        "videos_processed": ok,
        "videos_failed": statuses.get("failed", 0),
        "total_frames_extracted": frames,
        "average_frames_per_video": rate(frames, ok, "frames extracted / videos with at least a partial extraction"),
        "frames_per_category": _counts(repo, """SELECT c.primary_category, COUNT(*) FROM frames f
            JOIN candidates c ON c.candidate_id = f.video_id GROUP BY c.primary_category"""),
        "frames_by_sampling_mode": _counts(repo, "SELECT sampling_mode, COUNT(*) FROM frames GROUP BY sampling_mode"),
        "extraction_throughput_fps": rate(
            frames, round(seconds, 3), "frames extracted / seconds spent in extraction (wall clock)"),
        "extraction_error_rate": rate(
            statuses.get("failed", 0) + statuses.get("partial", 0), started,
            "videos whose extraction failed or was partial / videos on which extraction was started"),
        "extraction_errors": [dict(r) for r in repo.fetchall(
            "SELECT video_id, extraction_status, extraction_error FROM videos WHERE extraction_error IS NOT NULL")],
    }


def quality_metrics(repo: Repository) -> dict[str, Any]:
    evaluated = repo.scalar("SELECT COUNT(*) FROM frames WHERE quality_outcome != 'not_evaluated'")
    if not evaluated:
        return {"status": NE, "reason": "no frame has been through the quality filters"}
    blur, bright, contrast, heights = [], [], [], []
    for r in repo.fetchall("SELECT quality_metrics, width, height FROM frames WHERE quality_metrics IS NOT NULL"):
        qm = json.loads(r["quality_metrics"])
        blur.append(qm.get("blur"))
        bright.append(qm.get("brightness"))
        contrast.append(qm.get("contrast"))
        if r["height"]:
            heights.append(r["height"])
    outcomes = _counts(repo, "SELECT quality_outcome, COUNT(*) FROM frames GROUP BY quality_outcome")
    by_filter: dict[str, dict[str, int]] = {}
    for r in repo.fetchall("SELECT filter_name, decision, COUNT(*) AS n FROM filter_results GROUP BY 1, 2"):
        by_filter.setdefault(r["filter_name"], {})[r["decision"]] = r["n"]
    return {
        "frames_evaluated": evaluated,
        "frames_by_outcome": outcomes,
        "corrupt_or_unreadable_images": by_filter.get("integrity", {}).get("quarantine", 0),
        "decisions_by_filter": by_filter,
        "frames_rejected_by_filter": {k: v.get("rejected", 0) for k, v in by_filter.items()},
        "frames_flagged_dark": by_filter.get("exposure", {}).get("flagged", 0),
        "frames_requiring_manual_review": outcomes.get("quarantine", 0),
        "rejection_rate": rate(outcomes.get("rejected", 0), evaluated, "frames rejected by any filter / frames evaluated"),
        "blur_score_distribution": distribution(blur),
        "brightness_distribution": distribution(bright),
        "contrast_distribution": distribution(contrast),
        "height_distribution": distribution(heights),
        "resolutions": _counts(repo, """SELECT width || 'x' || height, COUNT(*) FROM frames
            WHERE width IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 20"""),
        "note": "Quality is separate from scene relevance and from label verification.",
    }


def dedup_metrics(repo: Repository) -> dict[str, Any]:
    evaluated = repo.scalar("SELECT COUNT(*) FROM frames WHERE dedup_status != 'not_evaluated'")
    if not evaluated:
        return {"status": NE, "reason": "deduplication has not run"}
    statuses = _counts(repo, "SELECT dedup_status, COUNT(*) FROM frames GROUP BY dedup_status")
    removed = sum(statuses.get(s, 0) for s in m.DUPLICATE_STATUSES)
    near = statuses.get(m.D_PERCEPTUAL, 0) + statuses.get(m.D_EMBEDDING, 0)
    return {
        "frames_evaluated": evaluated,
        "frames_by_dedup_status": statuses,
        "exact_duplicates": statuses.get(m.D_EXACT, 0),
        "near_duplicates": near,
        "temporally_redundant": statuses.get(m.D_TEMPORAL, 0),
        "frames_retained": statuses.get(m.D_UNIQUE, 0),
        "redundancy_rate": rate(removed, evaluated,
                                "frames marked as any kind of duplicate / frames evaluated by deduplication"),
        "duplicates_by_source_video": _counts(repo, """SELECT video_id, COUNT(*) FROM frames
            WHERE dedup_status IN ('duplicate_exact','duplicate_perceptual','duplicate_embedding',
                                   'temporal_redundant') GROUP BY video_id"""),
        "retained_by_source_video": _counts(
            repo, "SELECT video_id, COUNT(*) FROM frames WHERE in_primary_selection = 1 GROUP BY video_id"),
        "threshold_evaluation": NE,
        "threshold_evaluation_note": "No manually reviewed duplicate sample exists, so precision and "
                                     "missed-duplicate rate of the thresholds have not been measured.",
        "note": "No file is deleted by deduplication; removed frames keep a pointer to their representative.",
    }


def diversity_metrics(repo: Repository, sample_size: int = 2000, seed: int = 0) -> dict[str, Any]:
    videos = repo.scalar("SELECT COUNT(DISTINCT video_id) FROM frames")
    if not videos:
        return {"status": NE, "reason": "no frames exist"}
    durations = [r[0] for r in repo.fetchall(
        "SELECT duration_seconds FROM videos WHERE validation_status = 'valid'")]
    coverage = []
    for r in repo.fetchall(
        """SELECT v.duration_seconds AS dur, MIN(f.timestamp_ms) AS lo, MAX(f.timestamp_ms) AS hi
           FROM videos v JOIN frames f ON f.video_id = v.video_id GROUP BY v.video_id"""):
        if r["dur"]:
            coverage.append(min(1.0, (r["hi"] - r["lo"]) / 1000.0 / r["dur"]))
    hashes = [int(r[0], 16) for r in repo.fetchall(
        "SELECT phash FROM frames WHERE in_primary_selection = 1 AND phash IS NOT NULL ORDER BY frame_id")]
    visual: dict[str, Any] | str = NE
    if len(hashes) >= 2:
        rng = random.Random(seed)
        sample = hashes if len(hashes) <= sample_size else rng.sample(hashes, sample_size)
        arr = np.array(sample, dtype=np.uint64)
        xor = arr[:, None] ^ arr[None, :]
        dist = np.bitwise_count(xor) if hasattr(np, "bitwise_count") else np.vectorize(lambda v: bin(v).count("1"))(xor)
        upper = dist[np.triu_indices(len(arr), k=1)]
        visual = {
            "selected_frames_sampled": len(sample),
            "mean_pairwise_phash_distance": round(float(upper.mean()), 3),
            "median_pairwise_phash_distance": round(float(np.median(upper)), 3),
            "unique_phash_ratio": rate(len(set(hashes)), len(hashes),
                                       "distinct perceptual hashes / selected frames with a hash"),
            "interpretation": "64-bit hashes; unrelated images average about 32. Low values mean the "
                              "selection is visually repetitive.",
        }
    return {
        "unique_source_videos": videos,
        "unique_uploaders": repo.scalar(
            """SELECT COUNT(DISTINCT COALESCE(c.uploader_id, c.uploader)) FROM candidates c
               WHERE c.candidate_id IN (SELECT DISTINCT video_id FROM frames)
                 AND COALESCE(c.uploader_id, c.uploader) IS NOT NULL"""),
        "frames_by_platform": _counts(repo, """SELECT c.platform, COUNT(*) FROM frames f
            JOIN candidates c ON c.candidate_id = f.video_id GROUP BY c.platform"""),
        "videos_by_category": _counts(repo, """SELECT c.primary_category, COUNT(*) FROM videos v
            JOIN candidates c ON c.candidate_id = v.video_id WHERE v.validation_status = 'valid'
            GROUP BY c.primary_category"""),
        "selected_frames_by_category": _counts(repo, """SELECT c.primary_category, COUNT(*) FROM frames f
            JOIN candidates c ON c.candidate_id = f.video_id WHERE f.in_primary_selection = 1
            GROUP BY c.primary_category"""),
        "video_duration_seconds": distribution(durations),
        "temporal_coverage": {
            "per_video_fraction": distribution(coverage),
            "formula": "(last frame timestamp - first frame timestamp) / video duration, per video",
        },
        "visual_diversity": visual,
        "caveat": "A large number of frames does not make a dataset diverse or representative.",
    }


def provenance_metrics(repo: Repository, layout: DatasetLayout) -> dict[str, Any]:
    total = repo.scalar("SELECT COUNT(*) FROM frames")
    if not total:
        return {"status": NE, "reason": "no frames exist"}
    missing: Counter[str] = Counter()
    video_ok: dict[str, list[str]] = {}
    for v in repo.fetchall("SELECT * FROM videos"):
        problems = []
        cand = repo.get_candidate(v["video_id"])
        if cand is None:
            problems.append("candidate")
        else:
            if not repo.candidate_queries(v["video_id"]):
                problems.append("discovery_record")
            decision = repo.fetchone("SELECT * FROM eligibility_decisions WHERE decision_id = ?", (v["decision_id"],))
            if decision is None:
                problems.append("eligibility_decision")
            else:
                ids = json.loads(decision["evidence_ids"])
                if decision["result"] != "eligible":
                    problems.append("eligible_decision")
                for eid in ids:
                    ev = repo.fetchone("SELECT * FROM permission_evidence WHERE evidence_id = ?", (eid,))
                    if ev is None:
                        problems.append("evidence_record")
                    elif ev["artifact_path"]:
                        path = layout.evidence / ev["artifact_path"]
                        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != ev["artifact_sha256"]:
                            problems.append("evidence_artifact")
            # A file, or a folder for an imported frame set. A source removed on purpose after
            # extraction is recorded with the time it was removed and is not a missing link.
            if not v["source_deleted_at"] and not layout.abs(v["file_path"]).exists():
                problems.append("source_video_file")
        video_ok[v["video_id"]] = problems
    complete = 0
    files_missing = 0
    for f in repo.fetchall("SELECT frame_id, video_id, image_path, image_sha256 FROM frames"):
        problems = list(video_ok.get(f["video_id"], ["video"]))
        if not f["image_sha256"]:
            problems.append("image_checksum")
        if not layout.abs(f["image_path"]).is_file():
            problems.append("image_file")
            files_missing += 1
        if problems:
            missing.update(set(problems))
        else:
            complete += 1
    verification = _counts(repo, "SELECT verification_status, COUNT(*) FROM frames GROUP BY verification_status")
    verified = sum(verification.get(s, 0) for s in m.VERIFIED_STATES)
    return {
        "frames_total": total,
        "frames_with_complete_provenance": complete,
        "provenance_completeness": rate(
            complete, total,
            "frames whose chain frame -> video -> candidate -> discovery record -> eligibility decision -> "
            "evidence (and artifact files) fully resolves / all frames"),
        "missing_links": dict(missing),
        "image_files_missing_on_disk": files_missing,
        "frames_by_verification_status": verification,
        "verified_frames": verified,
        "unverified_frames": total - verified,
        "verified_fraction": rate(verified, total, "frames with a verified_* status / all frames"),
        "usage_restrictions": _counts(repo, """SELECT COALESCE(c.usage_restriction, 'unknown'), COUNT(*)
            FROM frames f JOIN candidates c ON c.candidate_id = f.video_id GROUP BY 1"""),
        "annotation_type": "frame-level review states only; no bounding boxes exist, so this is an "
                           "image dataset and not an annotated object-detection dataset",
    }


def storage_metrics(layout: DatasetLayout) -> dict[str, Any]:
    if not layout.root.exists():
        return {"status": NE, "reason": "the dataset directory does not exist"}
    size = layout.dir_size
    return {
        "video_bytes": size(layout.videos),
        "frame_bytes": size(layout.frames),
        "database_bytes": size(layout.database),
        "report_bytes": size(layout.reports),
        "annotation_bytes": size(layout.annotations),
        "total_bytes": layout.total_size(),
        "disk_free_bytes": layout.free_bytes(),
    }


def reliability_metrics(repo: Repository) -> dict[str, Any]:
    jobs = repo.scalar("SELECT COUNT(*) FROM jobs")
    if not jobs:
        return {"status": NE, "reason": "no job has run"}
    events = _counts(repo, "SELECT event, COUNT(*) FROM job_events GROUP BY event")
    return {
        "jobs_by_status": _counts(repo, "SELECT status, COUNT(*) FROM jobs GROUP BY status"),
        "jobs_by_stage": _counts(repo, "SELECT stage, COUNT(*) FROM jobs GROUP BY stage"),
        "retry_count": events.get("retry", 0),
        "failure_count": events.get("failure", 0),
        "failure_categories": _counts(repo, """SELECT COALESCE(category, 'uncategorised'), COUNT(*)
            FROM job_events WHERE event = 'failure' GROUP BY 1"""),
        "skipped_items": events.get("skip", 0),
        "skip_categories": _counts(repo, """SELECT COALESCE(category, 'uncategorised'), COUNT(*)
            FROM job_events WHERE event = 'skip' GROUP BY 1"""),
        "interrupted_jobs": repo.scalar("SELECT COUNT(*) FROM jobs WHERE status = 'interrupted'"),
        "successfully_resumed_jobs": repo.scalar(
            "SELECT COUNT(*) FROM jobs WHERE resumed_from IS NOT NULL AND status = 'completed'"),
        "interrupted_downloads_recovered": repo.scalar(
            "SELECT COUNT(*) FROM job_events WHERE event = 'resume' AND category = 'interrupted_download'"),
    }


def screening_metrics(repo: Repository) -> dict[str, Any]:
    screened = repo.scalar("SELECT COUNT(DISTINCT frame_id) FROM screening_results")
    if not screened:
        return {"status": NE, "reason": "optional screening has not run"}
    classes: Counter[str] = Counter()
    with_person = 0
    for r in repo.fetchall("SELECT detections FROM screening_results"):
        found = {d["class"] for d in json.loads(r["detections"])}
        classes.update(found)
        with_person += "person" in found
    return {
        "frames_screened": screened,
        "models": [dict(r) for r in repo.fetchall(
            "SELECT model_name, model_version, COUNT(*) AS frames FROM screening_results GROUP BY 1, 2")],
        "frames_with_person_detected": with_person,
        "frames_by_detected_class": dict(classes.most_common(25)),
        "note": "Screening evidence only. The model has no firearm class, does not establish that a "
                "person is holding an object, and a frame without detections is not a negative example.",
    }


def relevance_metrics(repo: Repository) -> dict[str, Any]:
    statuses = _counts(repo, "SELECT relevance_status, COUNT(*) FROM frames GROUP BY relevance_status")
    judged = statuses.get("relevant", 0) + statuses.get("not_relevant", 0)
    if not judged:
        return {"status": NE, "reason": "the scene-relevance step has not run"}
    return {
        "frames_by_relevance": statuses,
        "frames_kept_as_relevant": statuses.get("relevant", 0),
        "frames_set_aside": statuses.get("not_relevant", 0),
        "set_aside_rate": rate(statuses.get("not_relevant", 0), judged,
                               "frames set aside as not relevant / frames judged for relevance"),
        "note": "Relevance means the screening model saw a person. It is a selection aid, not a label; "
                "a missed detection can set aside a useful frame. Set-aside frames stay on disk.",
    }


def category_metrics(repo: Repository, targets: dict[str, Any] | None) -> dict[str, Any]:
    """Per-category results against the goals: videos, usable frames, and why a goal was missed."""
    targets = targets or {}
    categories = list(targets.get("categories") or [])
    if not categories:
        categories = [r[0] for r in repo.fetchall("SELECT DISTINCT primary_category FROM candidates ORDER BY 1")]
    if not categories:
        return {"status": NE, "reason": "no category was searched"}
    min_frames = targets.get("min_usable_frames")
    video_goal = targets.get("videos_per_category") or {}
    out: dict[str, Any] = {}
    for cat in categories:
        states = _counts(repo, "SELECT state, COUNT(*) FROM candidates WHERE primary_category = ? GROUP BY 1", (cat,))
        match = _counts(repo, "SELECT COALESCE(category_match,'not_checked'), COUNT(*) FROM candidates "
                              "WHERE primary_category = ? GROUP BY 1", (cat,))
        by_platform = _counts(repo, "SELECT platform, COUNT(*) FROM candidates WHERE primary_category = ? "
                                    "GROUP BY 1", (cat,))
        videos = repo.scalar("""SELECT COUNT(*) FROM videos v JOIN candidates c ON c.candidate_id = v.video_id
                                WHERE c.primary_category = ? AND v.validation_status = 'valid'""", (cat,))
        frames = _counts(repo, """SELECT f.quality_outcome || '/' || f.relevance_status || '/' || f.dedup_status, COUNT(*)
                                  FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
                                  WHERE c.primary_category = ? GROUP BY 1""", (cat,))
        total = sum(frames.values())
        usable = repo.scalar("""SELECT COUNT(*) FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
                                WHERE c.primary_category = ? AND f.in_primary_selection = 1""", (cat,))
        removed = {
            "quality": repo.scalar("""SELECT COUNT(*) FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
                WHERE c.primary_category = ? AND f.quality_outcome IN ('rejected','quarantine')""", (cat,)),
            "no_relevant_object": repo.scalar("""SELECT COUNT(*) FROM frames f JOIN candidates c
                ON c.candidate_id = f.video_id WHERE c.primary_category = ? AND f.relevance_status = 'not_relevant'
                AND f.quality_outcome = 'accepted'""", (cat,)),
            "duplicate": repo.scalar("""SELECT COUNT(*) FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
                WHERE c.primary_category = ? AND f.duplicate_of IS NOT NULL""", (cat,)),
        }
        person = weapon = screened = person_no_weapon = 0
        for r in repo.fetchall(
                """SELECT (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                           ORDER BY s.screened_at DESC LIMIT 1) AS d
                   FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
                   WHERE c.primary_category = ? AND f.in_primary_selection = 1""", (cat,)):
            if r["d"] is None:
                continue
            screened += 1
            s = summarize(json.loads(r["d"]))
            person += bool(s["persons"])
            weapon += bool(s["potential_weapon_objects"])
            person_no_weapon += bool(s["persons"]) and not s["potential_weapon_objects"]
        entry: dict[str, Any] = {
            "candidates_found": sum(states.values()),
            "candidates_by_platform": by_platform,
            "candidates_by_state": states,
            "metadata_category_check": match,
            "downloadable_candidates": states.get(m.ELIGIBLE, 0) + states.get(m.DOWNLOADED, 0)
            + states.get(m.PROCESSED, 0),
            "videos_downloaded": videos,
            "video_goal": video_goal.get(cat),
            "frames_extracted": total,
            "usable_frames": usable,
            "frames_removed": removed,
            "usable_frames_with_person_detected": person if screened else NE,
            "usable_frames_with_weapon_object_detected": weapon if screened else NE,
            "usable_frames_screened": screened,
            "min_usable_frames_goal": min_frames,
        }
        # What the detector actually confirms. A weapon category is confirmed by a weapon-class box; a
        # hard negative by a person with no weapon-class box. The detector misses pistols and small or
        # distant weapons, so "not confirmed" is not evidence of absence; it is reported next to the goal.
        weapon_cat = cat in ("cctv_weapon_positive", "ordinary_weapon_positive", "auxiliary_movie")
        topic = m.is_topic(cat)
        if topic or not screened:
            confirmed: Any = NE
        else:
            confirmed = weapon if weapon_cat else person_no_weapon
        entry["detector_confirmed_frames"] = confirmed
        entry["detector_confirmation_basis"] = (
            "none: no detector check applies to a free-text topic; its videos were chosen by title, tags "
            "and description" if topic else
            "usable frames with a weapon-class box (Handgun, Rifle, Shotgun, Weapon, Knife, Dagger, Sword)"
            if weapon_cat else "usable frames with a person box and no weapon-class box")
        if min_frames:
            entry["goal_met"] = usable >= min_frames
            if usable < min_frames:
                entry["shortfall_reason"] = _shortfall(entry)
            elif isinstance(confirmed, int) and confirmed < min_frames:
                entry["caveat"] = (
                    f"the goal is met on frames from videos whose metadata fits the category, but the "
                    f"detector confirms only {confirmed} of them; it misses pistols and small or distant "
                    f"weapons, so review the frames before relying on them")
        out[cat] = entry
    return out


def _shortfall(e: dict[str, Any]) -> str:
    states, plat = e["candidates_by_state"], e["candidates_by_platform"]
    pending = states.get(m.PENDING_REVIEW, 0)
    if e["candidates_found"] == 0:
        return "no candidate was found for this category's queries"
    if e["videos_downloaded"] == 0 and pending == e["candidates_found"]:
        return (f"all {pending} candidates are waiting in pending review: none has both permissions, "
                f"so none can be downloaded automatically (found on: {', '.join(sorted(plat))})")
    notes = []
    if e["videos_downloaded"] == 0:
        notes.append("no video was downloaded")
    fit = e["metadata_category_check"]
    skipped = fit.get("partial", 0) + fit.get("mismatch", 0)
    if skipped:
        notes.append(f"{skipped} candidates only partly or not at all matched the category in their metadata")
    if pending:
        notes.append(f"{pending} candidates are pending review")
    removed = e["frames_removed"]
    notes.append(f"{e['frames_extracted']} frames extracted, {removed['quality']} failed quality, "
                 f"{removed['no_relevant_object']} had no detected person or object, "
                 f"{removed['duplicate']} were duplicates")
    return "; ".join(notes)


def second_opinion_metrics(repo: Repository) -> dict[str, Any]:
    """Agreement between the primary detector and a second one on the kept frames, per category."""
    from ..gdd import iou_one_to_many

    rows = repo.fetchall(
        """SELECT c.primary_category AS cat, f.frame_id,
                  (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                   ORDER BY s.screened_at DESC LIMIT 1) AS primary_d,
                  (SELECT o.detections FROM second_opinion o WHERE o.frame_id = f.frame_id
                   ORDER BY o.checked_at DESC LIMIT 1) AS second_d,
                  (SELECT o.model_name FROM second_opinion o WHERE o.frame_id = f.frame_id
                   ORDER BY o.checked_at DESC LIMIT 1) AS second_model
           FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.in_primary_selection = 1""")
    checked = [r for r in rows if r["second_d"] is not None and r["primary_d"] is not None]
    if not checked:
        return {"status": NE, "reason": "no second detector was run on the kept frames"}
    persons = {"person", "man", "woman", "boy", "girl", "human body"}
    guns = {"gun", "handgun", "rifle", "shotgun", "weapon"}

    def boxes(detections: str, names: set[str]) -> np.ndarray:
        return np.array([d["box"] for d in json.loads(detections) if str(d["class"]).lower() in names],
                        dtype=float).reshape(-1, 4)

    out: dict[str, Any] = {"second_model": checked[0]["second_model"], "categories": {}}
    for cat in sorted({r["cat"] for r in checked}):
        group = [r for r in checked if r["cat"] == cat]
        tally = {"gun": [0, 0], "person": [0, 0]}      # [primary boxes, corroborated boxes]
        for r in group:
            for kind, names, thr in (("gun", guns, 0.3), ("person", persons, 0.5)):
                prim, sec = boxes(r["primary_d"], names), boxes(r["second_d"], names)
                for b in prim:
                    tally[kind][0] += 1
                    tally[kind][1] += bool(len(sec) and iou_one_to_many(tuple(b), sec).max() >= thr)
        out["categories"][cat] = {
            "frames_checked": len(group),
            "gun_boxes_corroborated": rate(tally["gun"][1], tally["gun"][0],
                                           "primary gun boxes overlapping a second-detector gun box at IoU >= 0.3 "
                                           "/ primary gun boxes"),
            "person_boxes_corroborated": rate(tally["person"][1], tally["person"][0],
                                              "primary person boxes overlapping a second-detector person box at "
                                              "IoU >= 0.5 / primary person boxes"),
        }
    out["note"] = ("Agreement raises confidence in a box; a box the second detector lacks proves little, because "
                   "that detector has low gun recall (see detector_benchmark).")
    return out


def benchmark_metrics(layout: DatasetLayout) -> dict[str, Any]:
    path = layout.reports / "detector_benchmark.json"
    if not path.is_file():
        return {"status": NE, "reason": "no benchmark report is attached to this dataset"}
    rep = json.loads(path.read_text(encoding="utf-8"))
    g, p = rep["classes"]["gun"], rep["classes"]["person"]
    return {
        "benchmark": rep.get("benchmark"), "split": rep.get("split"), "images": rep.get("images"),
        "date": rep.get("date"), "model": rep.get("model"),
        "gun": {"ground_truth_boxes": g["ground_truth_boxes"], "ap50": g["ap50"], "ap50_95": g["ap50_95"],
                "at_operating_confidence": g.get("at_operating_confidence"), "best_f1": g.get("best_f1"),
                "recall_by_size": g.get("recall_by_size")},
        "person": {"ground_truth_boxes": p["ground_truth_boxes"], "ap50": p["ap50"], "ap50_95": p["ap50_95"],
                   "at_operating_confidence": p.get("at_operating_confidence"), "best_f1": p.get("best_f1")},
        "gun_image_level": rep.get("gun_image_level"),
        "note": rep.get("note"),
    }


def evaluate_all(repo: Repository, layout: DatasetLayout, targets: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "generated_at": m.utcnow(),
        "metric_type": "operational metrics; no model-performance metrics are reported because no "
                       "verified bounding-box annotations exist",
        "category_results": category_metrics(repo, targets),
        "detector_benchmark": benchmark_metrics(layout),
        "second_opinion": second_opinion_metrics(repo),
        "acquisition": acquisition_metrics(repo),
        "extraction": extraction_metrics(repo),
        "quality": quality_metrics(repo),
        "deduplication": dedup_metrics(repo),
        "screening": screening_metrics(repo),
        "relevance": relevance_metrics(repo),
        "diversity": diversity_metrics(repo),
        "provenance": provenance_metrics(repo, layout),
        "storage": storage_metrics(layout),
        "reliability": reliability_metrics(repo),
        "model_performance": NE,
    }
