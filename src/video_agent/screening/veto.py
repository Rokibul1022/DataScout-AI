"""A second detector that vetoes weapon boxes sitting on something it recognises as another object.

The primary detector is fine-tuned only on person and gun images, so it names fighter jets, camera
bodies, hats and huts "gun" with high confidence. A broad detector (601 Open Images classes) knows
those objects. A primary weapon-class box that overlaps a confident non-weapon, non-person box from
the broad detector is dropped. This only removes weapon boxes; it never adds one or makes a frame a
negative. On YouTube-GDD's test split it changed gun recall from 0.637 to 0.636 at confidence 0.7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .base import POTENTIAL_WEAPON_CLASSES

# Broad-detector class names that never veto: people, body parts, clothing and weapons themselves.
_NO_VETO = frozenset({
    "person", "man", "woman", "boy", "girl", "handgun", "rifle", "shotgun", "weapon", "knife", "dagger",
    "sword", "glove", "jacket", "coat", "clothing", "shirt", "suit", "sleeve", "footwear", "trousers",
    "jeans", "shorts", "gun"})


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def vetoes(name: str) -> bool:
    n = name.lower()
    return n not in _NO_VETO and not n.startswith("human")


def apply_veto(dets: list[dict[str, Any]], broad: list[dict[str, Any]], *, confidence: float, iou: float
               ) -> list[dict[str, Any]]:
    blockers = [d["box"] for d in broad if d["confidence"] >= confidence and vetoes(str(d["class"]))]
    out = []
    for d in dets:
        if str(d["class"]).lower() in POTENTIAL_WEAPON_CLASSES and any(_iou(d["box"], b) >= iou for b in blockers):
            continue
        out.append(d)
    return out


class VetoScreener:
    name = "ultralytics-yolo+veto"

    def __init__(self, primary, veto_model_path: Path, *, confidence: float = 0.5, iou: float = 0.5,
                 device: str = "auto", broad=None) -> None:
        from .yolo_adapter import YoloScreener

        self.primary = primary
        self.broad = broad or YoloScreener(veto_model_path, confidence=0.3, device=device)
        self.confidence, self.iou = confidence, iou
        self.version = f"{primary.version}+veto({self.broad.version},conf={confidence},iou={iou})"

    def screen(self, paths):
        main = self.primary.screen(paths)
        wide = self.broad.screen(paths)
        return [apply_veto(m, w, confidence=self.confidence, iou=self.iou) for m, w in zip(main, wide)]
