"""Source-level split recommendations.

Frames from one video never cross splits, and videos from one uploader stay
together, to limit leakage. Auxiliary movie footage is kept out of the
operational splits entirely.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from .. import models as m
from ..db.repository import Repository
from .organizer import DatasetLayout


def assign_split(group_key: str, *, val_pct: int = 10, test_pct: int = 10, seed: str = "v1") -> str:
    bucket = int(hashlib.sha256(f"{seed}:{group_key}".encode("utf-8")).hexdigest(), 16) % 100
    if bucket < test_pct:
        return "test"
    if bucket < test_pct + val_pct:
        return "val"
    return "train"


def recommend_splits(repo: Repository, *, val_pct: int = 10, test_pct: int = 10, seed: str = "v1"
                     ) -> dict[str, Any]:
    rows = repo.fetchall(
        """SELECT c.candidate_id, c.platform, c.uploader_id, c.uploader, c.primary_category,
                  SUM(f.in_primary_selection) AS selected,
                  SUM(CASE WHEN f.in_primary_selection = 1 AND f.verification_status IN
                           ('verified_positive','verified_negative') THEN 1 ELSE 0 END) AS verified
           FROM candidates c JOIN videos v ON v.video_id = c.candidate_id
           JOIN frames f ON f.video_id = v.video_id
           GROUP BY c.candidate_id ORDER BY c.candidate_id"""
    )
    splits: dict[str, dict[str, Any]] = defaultdict(lambda: {"videos": [], "selected_frames": 0,
                                                             "verified_frames": 0, "unverified_frames": 0})
    groups: dict[str, str] = {}
    for r in rows:
        uploader = r["uploader_id"] or r["uploader"]
        group = f"{r['platform']}:{uploader}" if uploader else f"video:{r['candidate_id']}"
        if r["primary_category"] == "auxiliary_movie":
            split = "auxiliary_only"
        else:
            split = assign_split(group, val_pct=val_pct, test_pct=test_pct, seed=seed)
        groups[r["candidate_id"]] = group
        entry = splits[split]
        entry["videos"].append(r["candidate_id"])
        selected, verified = int(r["selected"] or 0), int(r["verified"] or 0)
        entry["selected_frames"] += selected
        entry["verified_frames"] += verified
        entry["unverified_frames"] += selected - verified
    return {
        "strategy": "grouped by uploader (or by video when the uploader is unknown), assigned by "
                    "sha256 of the group key; auxiliary movie footage is excluded from operational splits",
        "seed": seed,
        "val_pct": val_pct,
        "test_pct": test_pct,
        "splits": dict(splits),
        "groups": groups,
        "note": "Frame counts say nothing about diversity or representativeness. Unverified frames "
                "have no labels and must be reviewed before training.",
    }


def write_splits(repo: Repository, layout: DatasetLayout) -> dict[str, Any]:
    result = recommend_splits(repo)
    out = layout.selections / "splits" / "split_recommendation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result
