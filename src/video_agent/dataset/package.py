"""Package the selected frames, manifests and reports of a dataset into one zip for download."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..db.repository import Repository
from ..models import utcnow
from .organizer import DatasetLayout

NOTICE = """\
{name}: raw image dataset
Generated {when}

WHAT THIS IS
  frames/        the selected frames: they passed the quality filters, were kept by the
                 person/object step if it ran, and survived deduplication
  annotated/     the same frames with the detector's predicted boxes drawn on, for viewing
  annotations/   frame and video manifests, predicted_boxes.jsonl, review queue, verified labels
  selections/    selection lists, source-level split recommendations, and predictions_yolo/
                 (the predicted boxes as YOLO-format text files, one per frame)
  eval/          everything about how good this dataset is, in one place: start with
                 README_EVAL.txt (detector accuracy on YouTube-GDD, frame checks, per-frame table)
  reports/       the same evaluation reports as they are stored in the dataset folder

WHAT THIS IS NOT
  The frames are NOT labeled. Folder names are intended categories taken from search
  metadata. {verified} of {selected} selected frames have been verified by a human reviewer.

ABOUT THE BOXES
  The boxes in annotated/ and annotations/predicted_boxes.jsonl are predictions from
  the object detector named in each record. They have not been checked by a person.
  They will contain misses and false detections, so they are not ground truth and
  should not be used as training labels until a reviewer has verified them.

USE
  Each frame's license and usage restriction are in annotations/frame_manifest.jsonl.
  A license covers copyright only, not the privacy of people shown.
"""

EVAL_NOTICE = """\
Evaluation of {name}
Generated {when}

FILES
  summary.md               readable evaluation of the dataset, per category
  dataset_evaluation.json  the same figures as data
  dataset_summary.csv      one row per category
  detector_benchmark.json  the detector scored on YouTube-GDD's held-out test split against
                           human-verified labels. THIS is the accuracy figure. It describes the model on
                           that benchmark's footage, not on the frames in this dataset.
  frame_audit.json         every kept frame re-opened and re-checked: file present, checksum unchanged,
                           decodes, passes the quality filters, boxes inside the image
  frames_eval.csv          one row per frame: size, sharpness, brightness, contrast, and how many
                           person and gun boxes the detector predicted, with the highest gun confidence

WHAT IS NOT HERE
  An accuracy figure for the frames themselves. They have no ground-truth labels, so any such number
  would be invented. frame_audit.json and frames_eval.csv are measurements of the frames, not accuracy.
"""

_EVAL_FILES = ("summary.md", "dataset_evaluation.json", "dataset_summary.csv", "detector_benchmark.json",
               "frame_audit.json")
_COLORS = {"person": (60, 200, 90), "weapon": (235, 60, 60), "other": (240, 190, 0)}
_PERSON = {"person", "man", "woman", "boy", "girl", "human body"}
_WEAPON = {"handgun", "rifle", "shotgun", "weapon", "knife", "kitchen knife", "dagger", "sword"}


def draw_boxes(image_path: Path, detections: list[dict[str, Any]]) -> bytes:
    """A copy of the frame with the predicted boxes drawn on it. The original is not touched."""
    with Image.open(image_path) as src:
        img = src.convert("RGB")
    draw = ImageDraw.Draw(img)
    width = max(2, img.width // 320)
    for d in detections:
        name = str(d["class"])
        kind = "person" if name.lower() in _PERSON else "weapon" if name.lower() in _WEAPON else "other"
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=_COLORS[kind], width=width)
        label = f"{name} {round(float(d['confidence']) * 100)}%"
        draw.rectangle([x1, max(0, y1 - 14), x1 + 7 * len(label) + 4, max(14, y1)], fill=_COLORS[kind])
        draw.text((x1 + 2, max(0, y1 - 13)), label, fill=(0, 0, 0))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88)
    return out.getvalue()


def _frames_eval_csv(repo: Repository) -> str:
    """One row per kept frame, from stored measurements only."""
    import csv

    rows = repo.fetchall(
        """SELECT f.frame_id, c.primary_category AS category, f.width, f.height, f.quality_metrics,
                  f.timestamp_ms,
                  (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                   ORDER BY s.screened_at DESC LIMIT 1) AS detections
           FROM frames f JOIN candidates c ON c.candidate_id = f.video_id
           WHERE f.in_primary_selection = 1 ORDER BY f.video_id, f.timestamp_ms""")
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["frame_id", "category", "seconds", "width", "height", "sharpness", "brightness", "contrast",
                "person_boxes", "gun_boxes", "max_gun_confidence", "screened"])
    for r in rows:
        metrics = json.loads(r["quality_metrics"]) if r["quality_metrics"] else {}
        dets = json.loads(r["detections"]) if r["detections"] is not None else None
        persons = guns = 0
        top = None
        for d in dets or []:
            name = str(d["class"]).lower()
            if name in _PERSON:
                persons += 1
            elif name in _WEAPON or name == "gun":
                guns += 1
                top = max(top or 0.0, float(d["confidence"]))
        w.writerow([r["frame_id"], r["category"], round((r["timestamp_ms"] or 0) / 1000, 1), r["width"],
                    r["height"], metrics.get("blur"), metrics.get("brightness"), metrics.get("contrast"),
                    persons if dets is not None else "", guns if dets is not None else "",
                    "" if top is None else round(top, 4), "yes" if dets is not None else "no"])
    return out.getvalue()


def build_zip(repo: Repository, layout: DatasetLayout, out_path: Path, name: str) -> dict[str, Any]:
    """Write the downloadable dataset. Source videos and set-aside frames are not included."""
    rows = repo.fetchall(
        """SELECT f.frame_id, f.image_path, f.verification_status,
                  (SELECT s.detections FROM screening_results s WHERE s.frame_id = f.frame_id
                   ORDER BY s.screened_at DESC LIMIT 1) AS detections
           FROM frames f WHERE f.in_primary_selection = 1 ORDER BY f.video_id, f.timestamp_ms"""
    )
    verified = sum(1 for r in rows if r["verification_status"] in ("verified_positive", "verified_negative"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".zip.tmp")
    frames = missing = other = annotated = 0
    selected_ids = {r["frame_id"] for r in rows}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("DATASET_README.txt",
                    NOTICE.format(name=name, when=utcnow(), verified=verified, selected=len(rows)))
        for r in rows:
            path = layout.abs(r["image_path"])
            if not path.is_file():
                missing += 1
                continue
            zf.write(path, r["image_path"], compress_type=zipfile.ZIP_STORED)
            frames += 1
            if r["detections"]:
                dets = json.loads(r["detections"])
                if dets:
                    rel = Path(r["image_path"]).relative_to("frames")
                    zf.writestr(f"annotated/{rel.with_suffix('.jpg').as_posix()}", draw_boxes(path, dets))
                    annotated += 1
        # One folder with everything about how good the dataset is.
        zf.writestr("eval/README_EVAL.txt", EVAL_NOTICE.format(name=name, when=utcnow()))
        for fname in _EVAL_FILES:
            src = layout.reports / fname
            if src.is_file():
                zf.write(src, f"eval/{fname}")
        zf.writestr("eval/frames_eval.csv", _frames_eval_csv(repo))
        manifest = layout.annotations / "frame_manifest.jsonl"
        if manifest.is_file():
            # The packaged frame manifest lists only the frames that are in the zip.
            lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines()
                     if ln and json.loads(ln)["frame_id"] in selected_ids]
            zf.writestr("annotations/frame_manifest.jsonl", "\n".join(lines) + ("\n" if lines else ""))
        for folder in (layout.annotations, layout.selections, layout.reports):
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or layout.evidence in path.parents or path == manifest:
                    continue
                if "permission_requests" in path.parts:
                    continue                      # drafts to third parties stay local
                if path.suffix.lower() not in (".jsonl", ".json", ".csv", ".md", ".txt"):
                    continue
                zf.write(path, layout.rel(path))
                other += 1
    tmp.replace(out_path)
    return {"zip": str(out_path), "frames": frames, "annotated_previews": annotated, "missing_frames": missing,
            "other_files": other, "bytes": out_path.stat().st_size, "verified_frames": verified}
