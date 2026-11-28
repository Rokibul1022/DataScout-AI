"""Metadata-only candidate ranking.

The score orders candidates for review and acquisition. It is derived from
titles, descriptions, tags and other metadata, and is never visual verification.
Each result is also checked against what its category requires (for example a
CCTV weapon-positive result should mention both a camera type and a weapon, and
a hard negative should mention no weapon).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Mapping, Sequence

from ..discovery.manual import MANUAL_QUERY
from ..discovery.query_planner import check_category, strong_text, topic_terms, toy_weapon_in_text
from ..eligibility.licenses import terms_for
from ..models import GRANTED, is_topic

_STOP = frozenset(
    "a an the of in on at with and or for to footage video person people full body view side".split()
)
_CATEGORY_HINTS = {
    "cctv": ("cctv", "surveillance", "security camera", "security cam", "camera footage", "caught on camera"),
    "ordinary_video": ("handheld", "outdoors", "walking", "vlog", "range", "hunting"),
    "auxiliary_movie": ("movie", "film", "scene", "trailer", "clip", "cinema"),
}
_GROUP = {
    "cctv_weapon_positive": "cctv",
    "cctv_hard_negative": "cctv",
    "ordinary_weapon_positive": "ordinary_video",
    "ordinary_hard_negative": "ordinary_video",
    "auxiliary_movie": "auxiliary_movie",
    "ambiguous_toy_weapon": "ordinary_video",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


def relevance(query: str, text: str) -> float:
    """Fraction of the query's meaningful tokens that appear in the text."""
    wanted = set(_tokens(query))
    if not wanted:
        return 0.0
    have = set(_tokens(text))
    return len(wanted & have) / len(wanted)


def duration_score(seconds: float | None, ideal: tuple[float, float]) -> float:
    if seconds is None:
        return 0.5
    low, high = ideal
    if seconds <= 0:
        return 0.0
    if seconds < low:
        return seconds / low
    if seconds <= high:
        return 1.0
    return max(0.0, 1.0 - (seconds - high) / (4 * high))


class CuratedCheck:
    verdict, score = "match", 1.0

    @staticmethod
    def describe() -> str:
        return "listed by the operator; the category is their statement, not a metadata check"


class ToyCheck:
    verdict, score = "match", 0.6

    @staticmethod
    def describe() -> str:
        return "names a toy, airsoft or replica gun; kept apart for a person to look at"


def score_candidate(
    cand: Mapping[str, Any],
    queries: Sequence[Mapping[str, Any]],
    *,
    weights: Mapping[str, float],
    ideal_duration: tuple[float, float],
    prior_same_uploader: int = 0,
) -> tuple[float, dict[str, Any], str]:
    """Return (score in 0..1, breakdown, best category).

    The category is the one whose query and category requirements the result fits
    best, so the same video found by a CCTV query and a movie query lands in the
    category its own metadata supports.
    """
    curated = [q for q in queries if q.get("query") == MANUAL_QUERY]
    text = f"{cand.get('title') or ''} {cand.get('description') or ''}"
    strong = strong_text(cand.get("title"), cand.get("description"))
    lead = f"{cand.get('title') or ''} {(cand.get('description') or '').partition('Tags:')[0][:120]}"
    best: tuple[float, float, str, Any] | None = None
    for q in queries:
        check = check_category(q["category"], text, strong, lead, q["query"])
        if is_topic(q["category"]):
            # Any script, plurals included: the share of the query's words the result mentions.
            rel = len(check.found) / max(1, len(topic_terms(q["query"])))
        else:
            rel = relevance(q["query"], text)
        combined = 0.5 * rel + 0.5 * check.score
        if best is None or combined > best[0]:
            best = (combined, rel, q["category"], check)
    if best is None:
        category = cand.get("primary_category") or ""
        best = (0.0, 0.0, category, check_category(category, text, strong, lead))
    _combined, best_rel, best_category, check = best
    if curated:
        # A video the operator listed by hand: the category is their statement, as for a local file.
        best_category = curated[0]["category"]
        check = CuratedCheck()
    elif (best_category != "auxiliary_movie" and not is_topic(best_category)
          and toy_weapon_in_text(strong)):
        # A toy, airsoft or replica gun is neither a clean negative nor a weapon positive.
        best_category = "ambiguous_toy_weapon"
        check = ToyCheck()
    if is_topic(best_category):
        category_fit = 0.5      # there are no hint words for a free-text topic, so it is neutral
    else:
        lowered = text.lower()
        hints = _CATEGORY_HINTS[_GROUP.get(best_category or "", "cctv")]
        category_fit = min(1.0, sum(1 for h in hints if h in lowered) / 2)
    height = cand.get("max_height")
    components = {
        "relevance": best_rel,
        "concepts": check.score,
        "category_fit": category_fit,
        "duration": duration_score(cand.get("duration_seconds"), ideal_duration),
        "resolution": 0.5 if not height else min(1.0, height / 720),
        "license": 1.0 if terms_for(cand.get("license_normalized")).content_permission == GRANTED else 0.3,
        "diversity": 1.0 / (1 + prior_same_uploader),
    }
    total_weight = sum(weights.get(k, 0.0) for k in components) or 1.0
    score = sum(components[k] * weights.get(k, 0.0) for k in components) / total_weight
    breakdown = {
        "components": {k: round(v, 4) for k, v in components.items()},
        "weights": dict(weights),
        "category": best_category,
        "category_match": check.verdict,
        "category_check": check.describe(),
        "basis": "metadata only; not visual verification",
    }
    return round(score, 4), breakdown, best_category


def rank_all(repo, *, weights: Mapping[str, float], ideal_duration: tuple[float, float]) -> int:
    """Score every candidate. Source diversity penalises repeated uploaders."""
    rows = repo.fetchall("SELECT * FROM candidates ORDER BY discovered_at, candidate_id")
    seen: Counter[str] = Counter()
    with repo.tx():
        for row in rows:
            cand = dict(row)
            uploader = cand.get("uploader_id") or cand.get("uploader") or f"?{cand['candidate_id']}"
            score, breakdown, category = score_candidate(
                cand,
                [dict(q) for q in repo.candidate_queries(cand["candidate_id"])],
                weights=weights,
                ideal_duration=ideal_duration,
                prior_same_uploader=seen[(cand["platform"], uploader)],
            )
            seen[(cand["platform"], uploader)] += 1
            repo.update_candidate(
                cand["candidate_id"],
                metadata_score=score,
                score_breakdown=json.dumps(breakdown, sort_keys=True),
                category_match=breakdown["category_match"],
                primary_category=category or cand["primary_category"],
            )
    return len(rows)
