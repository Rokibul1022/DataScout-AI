"""Shared constants and state definitions."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- categories -----------------------------------------------------------

# category -> (relative folder under videos/ and frames/, quality-threshold group)
CATEGORIES: dict[str, tuple[str, str]] = {
    "cctv_weapon_positive": ("cctv/weapon_positive", "cctv"),
    "cctv_hard_negative": ("cctv/hard_negative", "cctv"),
    "ordinary_weapon_positive": ("ordinary_video/weapon_positive", "ordinary_video"),
    "ordinary_hard_negative": ("ordinary_video/hard_negative", "ordinary_video"),
    "auxiliary_movie": ("auxiliary_movie", "auxiliary_movie"),
    # Toy, airsoft and replica guns look like weapons to a detector. They are kept apart for a human to
    # look at, never in the clean hard negatives or the weapon positives.
    "ambiguous_toy_weapon": ("ambiguous/toy_weapon", "ordinary_video"),
}
WEAPON_POSITIVE_CATEGORIES = frozenset({"cctv_weapon_positive", "ordinary_weapon_positive"})

# A free-text topic the operator typed is its own category, named topic_<slug>. The weapon rules and the
# gun detector do not apply to it; its results are checked against the words of its queries.
TOPIC_PREFIX = "topic_"
_TOPIC_RE = re.compile(r"^topic_[a-z0-9_]{1,60}$")


def is_topic(name: str | None) -> bool:
    return bool(name) and bool(_TOPIC_RE.match(name))


def is_category(name: str | None) -> bool:
    return name in CATEGORIES or is_topic(name)


def category_info(name: str) -> tuple[str, str]:
    """(relative folder under videos/ and frames/, quality-threshold group). KeyError if unknown."""
    if is_topic(name):
        return f"topic/{name[len(TOPIC_PREFIX):]}", "ordinary_video"
    return CATEGORIES[name]


def topic_category(title: str) -> str:
    """The category id of a topic title. The same title always gives the same id.

    A hash is added when the slug cannot carry the whole title (another script, or very long), so two
    different titles never share a folder.
    """
    text = " ".join((title or "").split()).casefold()
    if not text:
        raise ValueError("a topic needs a name or a query")
    slug = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    lossy = len(slug) > 40 or any(c.isalnum() and not c.isascii() for c in text)
    if lossy or not slug:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        slug = f"{slug[:40].strip('_')}_{digest}".strip("_")
    return TOPIC_PREFIX + slug

# --- candidate states -----------------------------------------------------

DISCOVERED = "discovered"
REJECTED = "rejected"
PENDING_REVIEW = "pending_review"
ELIGIBLE = "eligible"
ACQUISITION_IN_PROGRESS = "acquisition_in_progress"
DOWNLOADED = "downloaded"
FAILED = "failed"
PROCESSED = "processed"

CANDIDATE_STATES = (
    DISCOVERED,
    REJECTED,
    PENDING_REVIEW,
    ELIGIBLE,
    ACQUISITION_IN_PROGRESS,
    DOWNLOADED,
    FAILED,
    PROCESSED,
)

LEGAL_TRANSITIONS: dict[str, frozenset[str]] = {
    DISCOVERED: frozenset({REJECTED, PENDING_REVIEW, ELIGIBLE}),
    PENDING_REVIEW: frozenset({ELIGIBLE, REJECTED}),
    ELIGIBLE: frozenset({PENDING_REVIEW, ACQUISITION_IN_PROGRESS, REJECTED}),
    ACQUISITION_IN_PROGRESS: frozenset({DOWNLOADED, FAILED, ELIGIBLE, REJECTED}),
    DOWNLOADED: frozenset({PROCESSED, FAILED, REJECTED}),
    FAILED: frozenset({ELIGIBLE, PENDING_REVIEW, REJECTED}),
    PROCESSED: frozenset({REJECTED}),
    REJECTED: frozenset(),
}

# --- frame verification ---------------------------------------------------

UNREVIEWED = "unreviewed"
CANDIDATE_POSITIVE = "candidate_positive"
CANDIDATE_NEGATIVE = "candidate_negative"
VERIFIED_POSITIVE = "verified_positive"
VERIFIED_NEGATIVE = "verified_negative"
AMBIGUOUS = "ambiguous"
FRAME_REJECTED = "rejected"

VERIFICATION_STATES = (
    UNREVIEWED,
    CANDIDATE_POSITIVE,
    CANDIDATE_NEGATIVE,
    VERIFIED_POSITIVE,
    VERIFIED_NEGATIVE,
    AMBIGUOUS,
    FRAME_REJECTED,
)
VERIFIED_STATES = frozenset({VERIFIED_POSITIVE, VERIFIED_NEGATIVE})
# States that only a human review may set.
REVIEW_ONLY_STATES = frozenset({VERIFIED_POSITIVE, VERIFIED_NEGATIVE, AMBIGUOUS, FRAME_REJECTED})
# States an automated stage may set.
AUTOMATED_STATES = frozenset({CANDIDATE_POSITIVE, CANDIDATE_NEGATIVE})

# --- quality / dedup ------------------------------------------------------

NOT_EVALUATED = "not_evaluated"
Q_ACCEPTED = "accepted"
Q_REJECTED = "rejected"
Q_QUARANTINE = "quarantine"
Q_FLAGGED = "flagged"  # per-filter only: kept, but noted

D_UNIQUE = "unique"
D_EXACT = "duplicate_exact"
D_PERCEPTUAL = "duplicate_perceptual"
D_EMBEDDING = "duplicate_embedding"
D_TEMPORAL = "temporal_redundant"
DUPLICATE_STATUSES = (D_EXACT, D_PERCEPTUAL, D_EMBEDDING, D_TEMPORAL)

# --- permissions ----------------------------------------------------------

GRANTED = "granted"
DENIED = "denied"
UNKNOWN = "unknown"
PERMITTED = "permitted"
NOT_PERMITTED = "not_permitted"
# The platform's terms do not permit the method, and the operator has recorded a statement accepting
# that risk for private research. Kept as a distinct value so it is never read as platform permission.
PERMITTED_BY_OPERATOR = "permitted_by_operator"

HARD_RESTRICTIONS = frozenset(
    {
        "login_required",
        "cookies_required",
        "drm",
        "private",
        "password_protected",
        "age_gated",
        "geo_restricted",
        "download_disabled",
        # The platform shows a license that is implausible for the content, for example a
        # Creative Commons tag on a commercial film rip. The claim cannot be relied on.
        "license_implausible",
    }
)

# --- adapters -------------------------------------------------------------

A_OK = "ok"
A_NOT_CONFIGURED = "not_configured"
A_UNSUPPORTED = "unsupported"
A_ERROR = "error"
A_UNVERIFIED = "unverified"
A_OPERATIONAL = "operational"
A_DEGRADED = "degraded"
