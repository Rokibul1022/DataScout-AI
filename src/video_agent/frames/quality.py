"""Independent image-quality filters. Each records a decision and a reason.

Quality is not relevance and not a label. Dark frames are flagged, not
rejected, and low-resolution CCTV is kept: thresholds are per footage group.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image

from ..models import Q_ACCEPTED, Q_FLAGGED, Q_QUARANTINE, Q_REJECTED


@dataclass
class FilterResult:
    filter_name: str
    decision: str  # accepted | rejected | quarantine | flagged
    reason: str
    metric: float | None = None
    threshold: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"filter_name": self.filter_name, "decision": self.decision, "reason": self.reason,
                "metric": self.metric, "threshold": self.threshold}


@dataclass
class FrameQuality:
    outcome: str
    metrics: dict[str, Any]
    results: list[FilterResult]
    width: int | None = None
    height: int | None = None
    phash: str | None = None


def check_integrity(path: Path) -> tuple[FilterResult, np.ndarray | None, Image.Image | None]:
    """Decode the image fully. Truncated and corrupt files are caught here."""
    name = "integrity"
    if not path.is_file():
        return FilterResult(name, Q_QUARANTINE, "file not found"), None, None
    if path.stat().st_size == 0:
        return FilterResult(name, Q_QUARANTINE, "empty file"), None, None
    try:
        with Image.open(path) as probe:
            probe.verify()
        pil = Image.open(path)
        pil.load()
    except Exception as exc:  # PIL raises many types for corrupt data
        return FilterResult(name, Q_QUARANTINE, f"image does not decode: {type(exc).__name__}"), None, None
    if pil.width <= 0 or pil.height <= 0:
        return FilterResult(name, Q_QUARANTINE, "invalid dimensions"), None, None
    gray = np.asarray(pil.convert("L"))
    return FilterResult(name, Q_ACCEPTED, "decoded"), gray, pil


def check_blur(gray: np.ndarray, threshold: float) -> FilterResult:
    value = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if value < threshold:
        return FilterResult("blur", Q_REJECTED, "sharpness below the threshold for this footage group",
                            value, threshold)
    return FilterResult("blur", Q_ACCEPTED, "sharp enough", value, threshold)


def check_exposure(gray: np.ndarray, low: float, high: float) -> FilterResult:
    value = float(gray.mean())
    if value < low:
        # Night and infrared footage is legitimately dark, so this is a flag only.
        return FilterResult("exposure", Q_FLAGGED, "very dark; kept because night footage is in scope",
                            value, low)
    if value > high:
        return FilterResult("exposure", Q_REJECTED, "overexposed", value, high)
    return FilterResult("exposure", Q_ACCEPTED, "within range", value, None)


def check_contrast(gray: np.ndarray, minimum: float) -> FilterResult:
    value = float(gray.std())
    if value < minimum:
        return FilterResult("contrast", Q_QUARANTINE, "very low contrast; needs a manual look", value, minimum)
    return FilterResult("contrast", Q_ACCEPTED, "sufficient contrast", value, minimum)


def check_graphic(gray: np.ndarray, white_fraction: float = 0.5) -> FilterResult:
    """Title cards, logo slides and text overlays are not camera footage: mostly near-white pixels."""
    value = float((gray >= 250).mean())
    if value >= white_fraction:
        return FilterResult("graphic", Q_REJECTED, "mostly white; a slide or title card, not footage",
                            value, white_fraction)
    return FilterResult("graphic", Q_ACCEPTED, "looks like footage", value, white_fraction)


def check_resolution(width: int, height: int, min_height: int) -> FilterResult:
    short = min(width, height)
    if short < min_height:
        return FilterResult("resolution", Q_REJECTED, "below the minimum for this footage group",
                            float(short), float(min_height))
    return FilterResult("resolution", Q_ACCEPTED, "meets the minimum", float(short), float(min_height))


def combine(results: list[FilterResult]) -> str:
    """Integrity failure and uncertainty quarantine; any rejection rejects; otherwise accepted."""
    decisions = {r.filter_name: r.decision for r in results}
    if decisions.get("integrity") == Q_QUARANTINE:
        return Q_QUARANTINE
    if Q_REJECTED in decisions.values():
        return Q_REJECTED
    if Q_QUARANTINE in decisions.values():
        return Q_QUARANTINE
    return Q_ACCEPTED


def evaluate_frame(
    path: Path,
    *,
    blur_min: float,
    brightness_min: float,
    brightness_max: float,
    contrast_min: float,
    min_height: int,
) -> FrameQuality:
    integrity, gray, pil = check_integrity(path)
    if gray is None or pil is None:
        return FrameQuality(Q_QUARANTINE, {}, [integrity])
    results = [
        integrity,
        check_blur(gray, blur_min),
        check_exposure(gray, brightness_min, brightness_max),
        check_contrast(gray, contrast_min),
        check_graphic(gray),
        check_resolution(pil.width, pil.height, min_height),
    ]
    metrics = {r.filter_name: round(r.metric, 3) for r in results if r.metric is not None}
    metrics = {"blur": metrics.get("blur"), "brightness": metrics.get("exposure"),
               "contrast": metrics.get("contrast")}
    phash = str(imagehash.phash(pil))
    width, height = pil.width, pil.height
    pil.close()
    return FrameQuality(combine(results), metrics, results, width, height, phash)
