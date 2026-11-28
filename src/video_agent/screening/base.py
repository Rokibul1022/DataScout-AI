"""Optional vision-model screening.

Model output is screening evidence, never ground truth. A screener reports
what it detected. It does not decide that a person is holding anything, and a
frame with no detection is not a negative example.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, Sequence

# Class names worth surfacing to a reviewer, lower-cased. They cover COCO names and Open
# Images V7 names (601 classes, including Handgun, Rifle, Shotgun, Weapon). A name the
# loaded model does not have simply never appears. COCO itself has no firearm class.
PERSON_CLASSES = frozenset({"person", "man", "woman", "boy", "girl", "human body"})
_PERSON_GROUPS = (frozenset({"person"}), frozenset({"man", "woman", "boy", "girl"}), frozenset({"human body"}))
POTENTIAL_WEAPON_CLASSES = frozenset(
    {"knife", "kitchen knife", "dagger", "sword", "handgun", "rifle", "shotgun", "weapon", "gun"})
LONG_OBJECT_CLASSES = frozenset({
    "baseball bat", "umbrella", "skis", "ski", "tennis racket", "racket", "table tennis racket",
    "snowboard", "tripod", "sports equipment"})
HANDHELD_NEGATIVE_CLASSES = frozenset({
    "cell phone", "mobile phone", "telephone", "corded phone", "handbag", "backpack", "suitcase",
    "briefcase", "luggage and bags", "plastic bag", "bottle", "tool", "hammer", "wrench", "screwdriver",
    "drill (tool)", "chainsaw"})


class Screener(Protocol):
    name: str
    version: str

    def screen(self, paths: Sequence[Path]) -> list[list[dict[str, Any]]]:
        """Return detections per image: [{'class': str, 'confidence': float, 'box': [x1,y1,x2,y2]}]."""


def summarize(detections: list[dict[str, Any]]) -> dict[str, Any]:
    classes = [str(d["class"]).lower() for d in detections]
    # One figure can be boxed as "Person" and as "Man"; take the largest group, not the sum.
    persons = max((sum(c in group for c in classes) for group in _PERSON_GROUPS), default=0)
    return {
        "persons": persons,
        "potential_weapon_objects": sorted({c for c in classes if c in POTENTIAL_WEAPON_CLASSES}),
        "long_objects": sorted({c for c in classes if c in LONG_OBJECT_CLASSES}),
        "other_handheld": sorted({c for c in classes if c in HANDHELD_NEGATIVE_CLASSES}),
    }


def review_priority(detections: list[dict[str, Any]] | None) -> int:
    """Higher means look sooner. Only orders the review queue; it labels nothing."""
    if detections is None:
        return 1
    s = summarize(detections)
    if s["potential_weapon_objects"]:
        return 4
    if s["persons"] and s["long_objects"]:
        return 3
    if s["persons"]:
        return 2
    return 1


def automated_hint(detections: list[dict[str, Any]]) -> str | None:
    """The only automated status a screener may suggest.

    A detected potential-weapon object gives candidate_positive. Nothing ever
    gives candidate_negative: absence of a detection is not evidence of absence.
    """
    if summarize(detections)["potential_weapon_objects"]:
        return "candidate_positive"
    return None
