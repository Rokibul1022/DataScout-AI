"""Write machine-readable reports and a human-readable summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from ..dataset.organizer import DatasetLayout
from ..db.repository import Repository
from .metrics import NE, evaluate_all


def _dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")


def flatten(prefix: str, value: Any, out: list[tuple[str, Any]]) -> None:
    """Flatten nested metrics to (name, value) rows. A rate contributes its value and its formula."""
    if isinstance(value, dict):
        if set(value) >= {"value", "numerator", "denominator", "formula"}:
            out.append((prefix, value["value"]))
            out.append((prefix + ".numerator", value["numerator"]))
            out.append((prefix + ".denominator", value["denominator"]))
            out.append((prefix + ".formula", value["formula"]))
            return
        for key, sub in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), sub, out)
    elif isinstance(value, list):
        out.append((prefix, json.dumps(value, default=str) if value else "[]"))
    else:
        out.append((prefix, value))


def _fmt(value: Any) -> str:
    if isinstance(value, dict) and "value" in value and "formula" in value:
        v = value["value"]
        return f"{v} ({value['numerator']} / {value['denominator']})"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _gb(n: Any) -> str:
    return f"{n / 1e9:.3f} GB" if isinstance(n, (int, float)) else str(n)


def _section(lines: list[str], title: str, data: dict[str, Any], keys: list[tuple[str, str]]) -> None:
    lines.append(f"## {title}")
    lines.append("")
    if data.get("status") == NE:
        lines.append(f"Not evaluated: {data.get('reason')}.")
        lines.append("")
        return
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for key, label in keys:
        if key in data:
            lines.append(f"| {label} | {_fmt(data[key])} |")
    lines.append("")


def render_summary(ev: dict[str, Any]) -> str:
    lines = ["# Dataset summary", "", f"Generated {ev['generated_at']}.", "",
             "These are operational metrics computed from the manifest and the files on disk. "
             "They are not model-performance metrics. Folder names are intended categories; a frame "
             "is positive or negative only after human review.", ""]
    cats = ev.get("category_results") or {}
    lines.append("## Results per category")
    lines.append("")
    if cats.get("status") == NE:
        lines.append(f"Not evaluated: {cats.get('reason')}.")
    else:
        lines.append("| Category | Found | Downloadable | Videos | Frames | Usable | Goal | Detector-confirmed | "
                     "With person | With weapon object |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for cat, e in cats.items():
            goal = e.get("min_usable_frames_goal")
            status = "" if goal is None else f"{goal} ({'met' if e.get('goal_met') else 'NOT met'})"
            lines.append(
                f"| {cat.replace('_', ' ')} | {e['candidates_found']} | {e['downloadable_candidates']} | "
                f"{e['videos_downloaded']} | {e['frames_extracted']} | {e['usable_frames']} | {status} | "
                f"{e['detector_confirmed_frames']} | {e['usable_frames_with_person_detected']} | "
                f"{e['usable_frames_with_weapon_object_detected']} |")
        lines.append("")
        for cat, e in cats.items():
            if e.get("shortfall_reason"):
                lines.append(f"- **{cat.replace('_', ' ')}**: {e['shortfall_reason']}.")
            if e.get("caveat"):
                lines.append(f"- **{cat.replace('_', ' ')}** (caveat): {e['caveat']}.")
        lines.append("")
        lines.append("Usable frames passed the quality filters, were kept by the person/object step, and "
                     "survived deduplication. The person and weapon-object counts are detector evidence, "
                     "not labels.")
        lines.append("")
    lines.append("## Detector accuracy (measured on YouTube-GDD's human-verified labels)")
    lines.append("")
    bench = ev.get("detector_benchmark") or {}
    if bench.get("status") == NE:
        lines.append(f"Not evaluated: {bench.get('reason')}.")
    else:
        g, p = bench["gun"], bench["person"]
        og, op = g.get("at_operating_confidence") or {}, p.get("at_operating_confidence") or {}
        lines.append(f"Model `{(bench.get('model') or {}).get('file')}` on the {bench.get('split')} split "
                     f"({bench.get('images')} images, {bench.get('date')}).")
        lines.append("")
        lines.append("| Class | Boxes | AP50 | AP50-95 | Precision | Recall | at confidence |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, c, o in (("gun", g, og), ("person", p, op)):
            f3 = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
            lines.append(f"| {name} | {c['ground_truth_boxes']} | {f3(c['ap50'])} | {f3(c['ap50_95'])} | "
                         f"{f3(o.get('precision'))} | {f3(o.get('recall'))} | {o.get('confidence')} |")
        sizes = g.get("recall_by_size") or {}
        if sizes:
            lines.append("")
            lines.append("Gun recall by box size: " + ", ".join(
                f"{k} {('n/a' if v['recall'] is None else format(v['recall'], '.2f'))} ({v['ground_truth']} boxes)"
                for k, v in sizes.items()) + ".")
        lines.append("")
        lines.append(bench.get("note") or "")
    lines.append("")
    so = ev.get("second_opinion") or {}
    lines.append("## Second-detector agreement on the kept frames")
    lines.append("")
    if so.get("status") == NE:
        lines.append(f"Not evaluated: {so.get('reason')}.")
    else:
        lines.append(f"Second detector: `{so.get('second_model')}`. {so.get('note')}")
        lines.append("")
        lines.append("| Category | Frames | Gun boxes corroborated | Person boxes corroborated |")
        lines.append("|---|---|---|---|")
        for cat, e in so["categories"].items():
            lines.append(f"| {cat.replace('_', ' ')} | {e['frames_checked']} | {_fmt(e['gun_boxes_corroborated'])} | "
                         f"{_fmt(e['person_boxes_corroborated'])} |")
    lines.append("")
    _section(lines, "Acquisition", ev["acquisition"], [
        ("candidates_discovered", "Candidates discovered"),
        ("candidates_rejected", "Rejected"),
        ("candidates_pending_review", "Pending review"),
        ("candidates_ever_eligible", "Ever judged eligible"),
        ("successful_downloads", "Successful downloads"),
        ("failed_downloads", "Failed downloads"),
        ("acquisition_success_rate", "Acquisition success rate"),
        ("candidates_by_platform", "By platform"),
        ("licenses", "Licenses"),
    ])
    _section(lines, "Extraction", ev["extraction"], [
        ("videos_processed", "Videos processed"),
        ("videos_failed", "Videos failed"),
        ("total_frames_extracted", "Frames extracted"),
        ("average_frames_per_video", "Average frames per video"),
        ("frames_per_category", "Frames per category"),
        ("extraction_throughput_fps", "Throughput (frames per second)"),
        ("extraction_error_rate", "Extraction error rate"),
    ])
    _section(lines, "Frame quality", ev["quality"], [
        ("frames_evaluated", "Frames evaluated"),
        ("frames_by_outcome", "By outcome"),
        ("corrupt_or_unreadable_images", "Corrupt or unreadable"),
        ("frames_rejected_by_filter", "Rejected, by filter"),
        ("frames_flagged_dark", "Flagged dark (kept)"),
        ("frames_requiring_manual_review", "Quarantined for manual review"),
        ("rejection_rate", "Rejection rate"),
    ])
    _section(lines, "Deduplication", ev["deduplication"], [
        ("frames_evaluated", "Frames evaluated"),
        ("exact_duplicates", "Exact duplicates"),
        ("near_duplicates", "Near duplicates"),
        ("temporally_redundant", "Temporally redundant"),
        ("frames_retained", "Frames retained"),
        ("redundancy_rate", "Redundancy rate"),
        ("threshold_evaluation", "Threshold evaluation against a reviewed sample"),
    ])
    _section(lines, "Screening (evidence only)", ev["screening"], [
        ("frames_screened", "Frames screened"),
        ("frames_with_person_detected", "Frames with a person detected"),
        ("frames_by_detected_class", "Frames by detected class"),
    ])
    _section(lines, "Scene relevance (selection aid, not a label)", ev["relevance"], [
        ("frames_kept_as_relevant", "Kept: a person was detected"),
        ("frames_set_aside", "Set aside: no person detected"),
        ("set_aside_rate", "Set-aside rate"),
    ])
    _section(lines, "Diversity", ev["diversity"], [
        ("unique_source_videos", "Source videos"),
        ("unique_uploaders", "Uploaders"),
        ("frames_by_platform", "Frames by platform"),
        ("selected_frames_by_category", "Selected frames by category"),
    ])
    div = ev["diversity"]
    if isinstance(div.get("visual_diversity"), dict):
        vd = div["visual_diversity"]
        lines.append(f"Mean pairwise perceptual-hash distance among selected frames: "
                     f"{vd['mean_pairwise_phash_distance']} of 64 (unrelated images average about 32).")
        lines.append("")
    _section(lines, "Provenance and verification", ev["provenance"], [
        ("frames_total", "Frames"),
        ("provenance_completeness", "Complete provenance"),
        ("missing_links", "Missing links"),
        ("verified_frames", "Verified frames"),
        ("unverified_frames", "Unverified frames"),
        ("usage_restrictions", "Usage restrictions"),
    ])
    storage = ev["storage"]
    lines.append("## Storage")
    lines.append("")
    if storage.get("status") == NE:
        lines.append(f"Not evaluated: {storage.get('reason')}.")
    else:
        lines.append("| Item | Size |")
        lines.append("|---|---|")
        for key, label in (("video_bytes", "Videos"), ("frame_bytes", "Frames"),
                           ("database_bytes", "Database"), ("report_bytes", "Reports"),
                           ("total_bytes", "Total"), ("disk_free_bytes", "Disk free")):
            lines.append(f"| {label} | {_gb(storage[key])} |")
    lines.append("")
    _section(lines, "Reliability", ev["reliability"], [
        ("jobs_by_status", "Jobs by status"),
        ("retry_count", "Retries"),
        ("failure_count", "Failures"),
        ("failure_categories", "Failure categories"),
        ("skipped_items", "Skipped items"),
        ("interrupted_jobs", "Interrupted jobs"),
        ("successfully_resumed_jobs", "Successfully resumed jobs"),
    ])
    lines += ["## Model performance", "", "Not evaluated. No verified bounding-box annotations exist, "
              "so no detection accuracy is reported.", ""]
    return "\n".join(lines)


def write_reports(repo: Repository, layout: DatasetLayout, targets: dict[str, Any] | None = None) -> dict[str, Any]:
    ev = evaluate_all(repo, layout, targets)
    reports = layout.reports
    _dump(reports / "acquisition_report.json", {"generated_at": ev["generated_at"],
                                                "acquisition": ev["acquisition"],
                                                "reliability": ev["reliability"]})
    _dump(reports / "frame_quality_report.json", {"generated_at": ev["generated_at"],
                                                  "extraction": ev["extraction"], "quality": ev["quality"],
                                                  "screening": ev["screening"]})
    _dump(reports / "deduplication_report.json", {"generated_at": ev["generated_at"],
                                                  "deduplication": ev["deduplication"]})
    _dump(reports / "dataset_evaluation.json", ev)
    rows: list[tuple[str, Any]] = []
    flatten("", {k: v for k, v in ev.items() if isinstance(v, dict)}, rows)
    with open(reports / "dataset_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerows(rows)
    (reports / "summary.md").write_text(render_summary(ev), encoding="utf-8")
    return ev
