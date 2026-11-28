"""The permission gate: one pure function from candidate and evidence to a decision.

Eligible requires content permission AND method permission, each backed by
typed evidence. Nothing here reads configuration, so enabling a download
backend can never change the outcome.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..models import (
    DENIED,
    ELIGIBLE,
    GRANTED,
    HARD_RESTRICTIONS,
    NOT_PERMITTED,
    PENDING_REVIEW,
    PERMITTED,
    PERMITTED_BY_OPERATOR,
    REJECTED,
    UNKNOWN,
)
from .licenses import detect_license_from_text, terms_for
from .method_registry import PERMITTED_WITH_EVIDENCE, methods_for

# Evidence a reviewer may create. platform_official_download is adapter-only.
REVIEWER_EVIDENCE_TYPES = (
    "platform_written_permission",
    "rights_holder_supplied_file",
    "rights_holder_permission",
    "own_content",
    "content_denied",
    "stored_license_text",
    "operator_authorization",
)
ADAPTER_EVIDENCE_TYPES = ("platform_official_download",)
# Types that can establish content permission.
_CONTENT_TYPES = ("rights_holder_supplied_file", "rights_holder_permission", "own_content")
USAGE_RESTRICTIONS = ("none", "share_alike", "private_research_only")


@dataclass(frozen=True)
class Decision:
    result: str
    content_permission: str
    method_permission: str
    method: str | None
    evidence_ids: tuple[str, ...]
    reasons: tuple[str, ...]
    usage_restriction: str | None
    share_alike: bool


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_ok(ev: Mapping[str, Any], evidence_root: Path | None) -> str | None:
    """Return None when the artifact exists and matches its hash, else a reason."""
    rel, expected = ev.get("artifact_path"), ev.get("artifact_sha256")
    if not rel or not expected:
        return "artifact path or hash missing"
    if evidence_root is None:
        return "no evidence directory to check the artifact against"
    path = (evidence_root / rel).resolve()
    try:
        path.relative_to(evidence_root.resolve())
    except ValueError:
        return "artifact path escapes the evidence directory"
    if not path.is_file():
        return "artifact file not found"
    if _sha256_file(path) != expected.lower():
        return "artifact hash mismatch"
    return None


def _scope_covers(ev: Mapping[str, Any], cand: Mapping[str, Any]) -> bool:
    scope = ev.get("scope") or {}
    if not isinstance(scope, dict):
        return False
    if cand.get("platform_video_id") in (scope.get("video_ids") or []):
        return True
    uploader_id = cand.get("uploader_id")
    return bool(uploader_id) and uploader_id in (scope.get("channel_ids") or [])


def validate_evidence(
    ev: Mapping[str, Any], cand: Mapping[str, Any], *, now: datetime, evidence_root: Path | None
) -> str | None:
    """Return None when the evidence is valid for this candidate, else the reason it is not.

    Free-text notes are never read.
    """
    etype = ev.get("evidence_type")
    created_by = ev.get("created_by") or ""
    if ev.get("platform") != cand.get("platform"):
        return "evidence is for a different platform"
    expires = _parse_time(ev.get("expires_at"))
    if ev.get("expires_at") and expires is None:
        return "unreadable expiry date"
    if expires is not None and expires <= now:
        return "evidence has expired"

    if etype == "platform_official_download":
        if not created_by.startswith("adapter:"):
            return "platform_official_download can only be created by a platform adapter"
        if ev.get("candidate_id") != cand.get("candidate_id"):
            return "evidence is for a different candidate"
        if ev.get("method") != "official_direct":
            return "method must be official_direct"
        detail = ev.get("detail") or {}
        for field in ("endpoint", "response_field", "response_sha256", "download_url", "retrieved_at"):
            if not detail.get(field):
                return f"missing field: {field}"
        return None

    if created_by.startswith("adapter:") or not created_by.strip():
        return "reviewer identity missing"

    if etype == "platform_written_permission":
        if (ev.get("issuer") or "").strip().lower() != str(cand.get("platform")).lower():
            return "permission must be issued by the platform itself"
        if not ev.get("method"):
            return "permitted method not stated"
        if not ev.get("issued_at") or _parse_time(ev.get("issued_at")) is None:
            return "issue date missing"
        if expires is None:
            return "expiry date missing"
        if not _scope_covers(ev, cand):
            return "scope does not cover this candidate"
        return _artifact_ok(ev, evidence_root)

    if etype == "rights_holder_supplied_file":
        if ev.get("candidate_id") != cand.get("candidate_id"):
            return "evidence is for a different candidate"
        if not (ev.get("issuer") or "").strip():
            return "rights-holder identity missing"
        if not ev.get("issued_at") or _parse_time(ev.get("issued_at")) is None:
            return "date missing"
        if (ev.get("detail") or {}).get("video_sha256") != cand.get("platform_video_id"):
            return "supplied video checksum does not match the candidate"
        return _artifact_ok(ev, evidence_root)

    if etype == "rights_holder_permission":
        if not (ev.get("issuer") or "").strip():
            return "rights-holder identity missing"
        if ev.get("candidate_id") != cand.get("candidate_id") and not _scope_covers(ev, cand):
            return "scope does not cover this candidate"
        return _artifact_ok(ev, evidence_root)

    if etype == "own_content":
        if ev.get("candidate_id") != cand.get("candidate_id"):
            return "evidence is for a different candidate"
        if not ((ev.get("detail") or {}).get("declaration") or "").strip():
            return "declaration missing"
        return None

    if etype == "content_denied":
        if ev.get("candidate_id") != cand.get("candidate_id"):
            return "evidence is for a different candidate"
        return None

    if etype == "operator_authorization":
        # The operator's own decision to accept a platform's terms risk for private research. It is not
        # the platform's permission, so it is never described as one and it carries a usage restriction.
        detail = ev.get("detail") or {}
        if len(str(detail.get("statement") or "").strip()) < 20:
            return "a statement of at least 20 characters is required"
        if detail.get("purpose") != "private_research":
            return "purpose must be private_research"
        if not ev.get("method"):
            return "the authorized method is not stated"
        return None

    if etype == "stored_license_text":
        # For an imported frame set: the license file itself is the artifact, and what
        # it says must match the license recorded on the candidate.
        if ev.get("candidate_id") != cand.get("candidate_id"):
            return "evidence is for a different candidate"
        problem = _artifact_ok(ev, evidence_root)
        if problem:
            return problem
        text = (evidence_root / ev["artifact_path"]).read_text(encoding="utf-8", errors="replace")
        found = detect_license_from_text(text)
        if found == "unknown":
            return "the stored license text names no recognised license"
        if found != cand.get("license_normalized"):
            return f"the stored license text says {found}, not {cand.get('license_normalized')}"
        return None

    return f"unknown evidence type: {etype}"


def evaluate(
    cand: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
    *,
    now: datetime | None = None,
    evidence_root: Path | None = None,
) -> Decision:
    """Decide eligibility for one candidate."""
    now = now or datetime.now(timezone.utc)
    reasons: list[str] = []
    used: list[str] = []

    revoked = {ev["revokes"] for ev in evidence if ev.get("revokes")}
    valid: list[Mapping[str, Any]] = []
    for ev in evidence:
        if ev.get("evidence_type") == "revocation":
            continue
        if ev.get("evidence_id") in revoked:
            reasons.append(f"evidence {ev.get('evidence_id')} was revoked")
            continue
        problem = validate_evidence(ev, cand, now=now, evidence_root=evidence_root)
        if problem is None:
            valid.append(ev)
        else:
            reasons.append(f"evidence {ev.get('evidence_id')} ({ev.get('evidence_type')}) not valid: {problem}")

    # 1. Hard restrictions: nothing overrides these.
    restrictions = cand.get("restrictions") or []
    if isinstance(restrictions, str):
        try:
            restrictions = json.loads(restrictions)
        except ValueError:
            restrictions = []
    hard = sorted(set(restrictions) & HARD_RESTRICTIONS)

    # 2. Content permission.
    terms = terms_for(cand.get("license_normalized"))
    content = terms.content_permission
    usage, share_alike = terms.usage_restriction, terms.share_alike
    if content == GRANTED:
        reasons.append(f"license {cand.get('license_normalized')} grants content use")
    else:
        reasons.append(f"license {cand.get('license_normalized') or 'unknown'} does not establish content use")
    for ev in valid:
        if ev["evidence_type"] in _CONTENT_TYPES and content != GRANTED:
            content = GRANTED
            usage = ev.get("usage_restriction")
            if usage not in USAGE_RESTRICTIONS:
                usage = "private_research_only"
            share_alike = usage == "share_alike"
            used.append(ev["evidence_id"])
            reasons.append(f"content use established by {ev['evidence_type']}")
    operator_auths = [ev for ev in valid if ev["evidence_type"] == "operator_authorization"]
    if operator_auths and content != GRANTED:
        auth = operator_auths[0]
        content, usage, share_alike = GRANTED, "private_research_only", False
        used.append(auth["evidence_id"])
        reasons.append("content use authorized by the operator for private research only "
                       "(platform terms risk accepted, not a license)")
    if any(ev["evidence_type"] == "content_denied" for ev in valid):
        content = DENIED
        usage, share_alike = None, False
        used.extend(ev["evidence_id"] for ev in valid if ev["evidence_type"] == "content_denied")
        reasons.append("content use denied by recorded evidence")
    if content != GRANTED:
        usage, share_alike = None, False

    # 3. Method permission.
    method_permission, method = NOT_PERMITTED, None
    entries = methods_for(str(cand.get("platform")))
    if not entries:
        method_permission = UNKNOWN
        reasons.append("no acquisition method is registered for this platform")
    saw_unknown = False
    for name, entry in entries:
        granted_by = None
        if entry.status == PERMITTED_WITH_EVIDENCE:
            granted_by = next(
                (
                    ev
                    for ev in valid
                    if ev["evidence_type"] in entry.requires
                    and (ev.get("method") in (None, name) or ev["evidence_type"] != "platform_official_download")
                ),
                None,
            )
            if granted_by is None:
                saw_unknown = True
                reasons.append(f"{name}: permitted by platform terms but the required evidence is absent")
        else:
            granted_by = next(
                (
                    ev
                    for ev in valid
                    if ev["evidence_type"] == "platform_written_permission" and ev.get("method") == name
                ),
                None,
            )
            if granted_by is None:
                # The operator's own authorization, matched on this exact platform and method.
                granted_by = next(
                    (ev for ev in operator_auths if ev.get("method") == name and entry.status != PERMITTED_WITH_EVIDENCE),
                    None,
                )
                if granted_by is not None:
                    method_permission, method = PERMITTED_BY_OPERATOR, name
                    used.append(granted_by["evidence_id"])
                    reasons.append(f"{name}: not permitted by platform terms; the operator recorded that they "
                                   f"accept that risk for private research (evidence {granted_by['evidence_id']})")
                    break
            if granted_by is None:
                if entry.status == UNKNOWN:
                    saw_unknown = True
                    reasons.append(f"{name}: permission under platform terms is unverified")
                else:
                    reasons.append(f"{name}: not permitted by platform terms")
        if granted_by is not None:
            method_permission, method = PERMITTED, name
            used.append(granted_by["evidence_id"])
            reasons.append(f"{name}: permitted, established by {granted_by['evidence_type']}")
            break
    if method is None and saw_unknown:
        method_permission = UNKNOWN

    # 4. Result.
    if hard:
        result = REJECTED
        reasons.insert(0, "hard restriction: " + ", ".join(hard))
    elif content == DENIED:
        result = REJECTED
    elif content == GRANTED and method_permission in (PERMITTED, PERMITTED_BY_OPERATOR):
        result = ELIGIBLE
    else:
        result = PENDING_REVIEW

    return Decision(
        result=result,
        content_permission=content,
        method_permission=method_permission,
        method=method if result == ELIGIBLE else None,
        evidence_ids=tuple(dict.fromkeys(used)),
        reasons=tuple(reasons),
        usage_restriction=usage,
        share_alike=share_alike,
    )
