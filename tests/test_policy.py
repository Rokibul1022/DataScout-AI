"""The permission gate, license table, evidence rules and candidate state transitions."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from video_agent import models as m
from video_agent.acquisition.backends import FORBIDDEN_YTDLP_OPTIONS, YtDlpBackend
from video_agent.config import ConfigError, load_config
from video_agent.db.repository import IllegalTransition
from video_agent.eligibility import policy
from video_agent.eligibility.licenses import LICENSE_TABLE, normalize_license, terms_for
from video_agent.eligibility.method_registry import POLICY_VERSION, REGISTRY
from video_agent.ids import candidate_id

from conftest import make_candidate

NOW = datetime(2026, 10, 13, tzinfo=timezone.utc)


def cand(platform="youtube", vid="abcdefghijk", **extra):
    c = make_candidate(platform, vid, **extra)
    c["candidate_id"] = candidate_id(platform, vid)
    return c


def official(c, eid="ev-official", **over):
    ev = {
        "evidence_id": eid, "candidate_id": c["candidate_id"], "evidence_type": "platform_official_download",
        "platform": c["platform"], "method": "official_direct", "created_by": f"adapter:{c['platform']}",
        "detail": {"endpoint": "https://api", "response_field": "files[].name", "response_sha256": "aa",
                   "download_url": "https://dl/file.mp4", "retrieved_at": "2026-10-13T00:00:00Z"},
    }
    ev.update(over)
    return ev


def written_permission(c, root, eid="ev-written", **over):
    artifact = root / "letter.pdf"
    artifact.write_bytes(b"signed permission letter")
    ev = {
        "evidence_id": eid, "candidate_id": c["candidate_id"], "evidence_type": "platform_written_permission",
        "platform": c["platform"], "method": "ytdlp", "issuer": c["platform"], "created_by": "reviewer-a",
        "issued_at": "2026-01-01T00:00:00Z", "expires_at": "2027-01-01T00:00:00Z",
        "scope": {"video_ids": [c["platform_video_id"]]},
        "artifact_path": "letter.pdf", "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    ev.update(over)
    return ev


def decide(c, evidence=(), root=None):
    return policy.evaluate(c, list(evidence), now=NOW, evidence_root=root)


# --- license table --------------------------------------------------------


@pytest.mark.parametrize("key,content,usage,share", [
    ("cc0", "granted", "none", False),
    ("cc_by", "granted", "none", False),
    ("cc_by_sa", "granted", "share_alike", True),
    ("cc_by_nc", "granted", "private_research_only", False),
    ("cc_by_nc_sa", "granted", "private_research_only", True),
    ("cc_by_nd", "unknown", None, False),
    ("cc_by_nc_nd", "unknown", None, False),
    ("platform_standard", "unknown", None, False),
    ("unknown", "unknown", None, False),
])
def test_license_table_rows(key, content, usage, share):
    t = LICENSE_TABLE[key]
    assert (t.content_permission, t.usage_restriction, t.share_alike) == (content, usage, share)


def test_license_normalisation_is_exact():
    assert normalize_license("vimeo", "by-nc-nd") == "cc_by_nc_nd"
    assert normalize_license("vimeo", "BY") == "unknown"            # not an exact match
    assert normalize_license("vimeo", "cc-by") == "unknown"
    assert normalize_license("vimeo", None) == "platform_standard"
    assert normalize_license("youtube", "creativeCommon") == "unknown"
    assert normalize_license("youtube", "youtube") == "platform_standard"
    assert normalize_license("wikimedia_commons", "cc-by-sa-4.0") == "cc_by_sa"
    assert normalize_license("wikimedia_commons", "cc-by-nc-nd-3.0-de") == "cc_by_nc_nd"
    assert normalize_license("wikimedia_commons", "cc0") == "cc0"
    assert normalize_license("somewhere", "cc-by-4.0") == "unknown"
    assert terms_for("made_up").content_permission == "unknown"
    assert terms_for(None).content_permission == "unknown"


def test_license_claimed_in_title_has_no_effect():
    c = cand(title="Free to use! Creative Commons CC0 public domain", description="CC BY 4.0")
    assert decide(c).content_permission == m.UNKNOWN


# --- the gate -------------------------------------------------------------


def test_cc_license_alone_on_youtube_is_pending_review():
    d = decide(cand(license_normalized="cc_by"))
    assert d.result == m.PENDING_REVIEW
    assert d.content_permission == m.GRANTED and d.method_permission == m.NOT_PERMITTED


def test_granted_content_and_official_method_is_eligible():
    c = cand("internet_archive", "item_one", license_normalized="cc_by")
    d = decide(c, [official(c)])
    assert d.result == m.ELIGIBLE and d.method == "official_direct" and d.evidence_ids == ("ev-official",)
    assert d.usage_restriction == "none"


@pytest.mark.parametrize("license_key", ["cc_by_nd", "cc_by_nc_nd", "platform_standard", "unknown"])
def test_unknown_content_permission_blocks_even_with_official_method(license_key):
    c = cand("internet_archive", "item_one", license_normalized=license_key)
    d = decide(c, [official(c)])
    assert d.result == m.PENDING_REVIEW and d.method is None


def test_granted_content_without_method_evidence_is_pending():
    d = decide(cand("internet_archive", "item_one", license_normalized="cc0"))
    assert d.result == m.PENDING_REVIEW and d.method_permission == m.UNKNOWN


def test_nc_license_is_private_research_only():
    c = cand("internet_archive", "item_one", license_normalized="cc_by_nc_sa")
    d = decide(c, [official(c)])
    assert d.result == m.ELIGIBLE and d.usage_restriction == "private_research_only" and d.share_alike


@pytest.mark.parametrize("restriction", sorted(m.HARD_RESTRICTIONS))
def test_hard_restrictions_reject_regardless_of_evidence(restriction, tmp_path):
    c = cand(license_normalized="cc_by", restrictions=[restriction])
    d = decide(c, [written_permission(c, tmp_path)], tmp_path)
    assert d.result == m.REJECTED


def test_vimeo_official_method_is_unverified_so_pending():
    c = cand("vimeo", "1234567", license_normalized="cc_by")
    d = decide(c, [official(c)])
    assert d.result == m.PENDING_REVIEW and d.method_permission == m.UNKNOWN


def test_bilibili_is_always_pending():
    c = cand("bilibili", "BV1xx411c7mD", license_normalized="cc_by")
    assert decide(c, [official(c)]).result == m.PENDING_REVIEW


# --- evidence rules -------------------------------------------------------


def test_reviewer_cannot_create_adapter_evidence():
    c = cand("internet_archive", "item_one", license_normalized="cc_by")
    d = decide(c, [official(c, created_by="reviewer-a")])
    assert d.result == m.PENDING_REVIEW


def test_free_text_notes_change_nothing():
    c = cand(license_normalized="cc_by")
    note_only = {"evidence_id": "n1", "candidate_id": c["candidate_id"], "evidence_type": "reviewer_approval",
                 "platform": "youtube", "method": "ytdlp", "created_by": "reviewer-a",
                 "notes": "Approved. The uploader said it is fine and YouTube permits this."}
    assert decide(c, [note_only]).result == m.PENDING_REVIEW


def test_rights_holder_evidence_never_unlocks_a_platform_backend(tmp_path):
    c = cand()
    (tmp_path / "mail.eml").write_bytes(b"you may use my video")
    digest = hashlib.sha256(b"you may use my video").hexdigest()
    supplied = {"evidence_id": "r1", "candidate_id": c["candidate_id"], "platform": "youtube",
                "evidence_type": "rights_holder_permission", "issuer": "The Uploader", "created_by": "reviewer-a",
                "artifact_path": "mail.eml", "artifact_sha256": digest, "usage_restriction": "none"}
    own = {"evidence_id": "o1", "candidate_id": c["candidate_id"], "platform": "youtube",
           "evidence_type": "own_content", "created_by": "reviewer-a", "method": "ytdlp",
           "detail": {"declaration": "I made this video"}}
    d = decide(c, [supplied, own], tmp_path)
    assert d.content_permission == m.GRANTED
    assert d.method_permission == m.NOT_PERMITTED and d.result == m.PENDING_REVIEW


def test_valid_platform_written_permission_is_the_only_override(tmp_path):
    c = cand(license_normalized="cc_by")
    d = decide(c, [written_permission(c, tmp_path)], tmp_path)
    assert d.result == m.ELIGIBLE and d.method == "ytdlp"


@pytest.mark.parametrize("change,why", [
    ({"expires_at": "2026-01-02T00:00:00Z"}, "expired"),
    ({"expires_at": None}, "expiry"),
    ({"scope": {"video_ids": ["someOtherVid"]}}, "scope"),
    ({"scope": None}, "scope"),
    ({"method": None}, "method"),
    ({"method": "official_direct"}, "pending"),
    ({"issuer": "the uploader"}, "issued by the platform"),
    ({"artifact_sha256": "00" * 32}, "hash mismatch"),
    ({"artifact_path": "missing.pdf"}, "not found"),
    ({"artifact_path": None}, "missing"),
    ({"artifact_path": "../outside.pdf"}, "escapes"),
    ({"created_by": ""}, "identity"),
    ({"platform": "vimeo"}, "different platform"),
])
def test_invalid_written_permission_gives_pending(change, why, tmp_path):
    c = cand(license_normalized="cc_by")
    d = decide(c, [written_permission(c, tmp_path, **change)], tmp_path)
    assert d.result == m.PENDING_REVIEW, why


def test_revoked_evidence_is_ignored():
    c = cand("internet_archive", "item_one", license_normalized="cc_by")
    revocation = {"evidence_id": "rev", "evidence_type": "revocation", "revokes": "ev-official",
                  "platform": "internet_archive", "created_by": "reviewer-a"}
    assert decide(c, [official(c), revocation]).result == m.PENDING_REVIEW


def test_content_denied_rejects():
    c = cand("internet_archive", "item_one", license_normalized="cc_by")
    denied = {"evidence_id": "d1", "candidate_id": c["candidate_id"], "platform": "internet_archive",
              "evidence_type": "content_denied", "created_by": "reviewer-a"}
    assert decide(c, [official(c), denied]).result == m.REJECTED


def test_reviewer_content_evidence_defaults_to_private_research(tmp_path):
    c = cand("local", "f" * 64)
    own = {"evidence_id": "o1", "candidate_id": c["candidate_id"], "platform": "local", "method": "local_import",
           "evidence_type": "own_content", "created_by": "reviewer-a", "detail": {"declaration": "mine"}}
    d = decide(c, [own])
    assert d.result == m.ELIGIBLE and d.method == "local_import"
    assert d.usage_restriction == "private_research_only"
    assert decide(c, [{**own, "detail": {"declaration": "  "}}]).result == m.PENDING_REVIEW


def test_decision_does_not_depend_on_backend_configuration(tmp_path):
    """Enabling yt-dlp cannot change eligibility: the policy takes no configuration at all."""
    import inspect

    params = set(inspect.signature(policy.evaluate).parameters)
    assert params == {"cand", "evidence", "now", "evidence_root"}
    for key in REGISTRY:
        assert key[1] in ("official_direct", "local_import", "ytdlp")


def test_config_cannot_mark_a_method_permitted(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("storage: {root: x}\nmethod_registry: {youtube: {ytdlp: permitted}}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as err:
        load_config(cfg)
    assert "method_registry" in str(err.value)
    cfg.write_text("storage: {root: x}\nacquisition: {backends: {ytdlp: true, magic: true}}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(cfg)


def test_ytdlp_backend_refuses_session_and_bypass_options():
    for option in ("cookiefile", "cookiesfrombrowser", "username", "password", "geo_bypass", "proxy"):
        assert option in FORBIDDEN_YTDLP_OPTIONS
        with pytest.raises(ValueError):
            YtDlpBackend({option: "x"})
    assert YtDlpBackend({"ratelimit": 1000}).options["geo_bypass"] is False


# --- persistence of evidence and decisions --------------------------------


def store(repo, c):
    cid, _ = repo.upsert_candidate(c, query="q", category="cctv_weapon_positive", search_method="official_api")
    return cid


def test_evidence_and_decisions_are_append_only(repo):
    c = cand("internet_archive", "item_one", license_normalized="cc_by")
    cid = store(repo, c)
    eid = repo.add_evidence({k: v for k, v in official(c).items() if k != "evidence_id"})
    did = repo.add_decision(cid, decide(c, repo.evidence_for(dict(repo.get_candidate(cid)))), POLICY_VERSION)
    for sql, arg in (("UPDATE permission_evidence SET notes = 'x' WHERE evidence_id = ?", eid),
                     ("DELETE FROM permission_evidence WHERE evidence_id = ?", eid),
                     ("UPDATE eligibility_decisions SET result = 'eligible' WHERE decision_id = ?", did),
                     ("DELETE FROM eligibility_decisions WHERE decision_id = ?", did)):
        with pytest.raises(sqlite3.DatabaseError):
            repo.conn.execute(sql, (arg,))
    assert repo.scalar("SELECT COUNT(*) FROM permission_evidence") == 1


def test_revocation_returns_candidate_to_pending(repo):
    c = cand("internet_archive", "item_one", license_normalized="cc_by")
    cid = store(repo, c)
    eid = repo.add_evidence({k: v for k, v in official(c).items() if k != "evidence_id"})
    row = dict(repo.get_candidate(cid))
    assert policy.evaluate(row, repo.evidence_for(row), now=NOW).result == m.ELIGIBLE
    repo.revoke_evidence(eid, "reviewer-a", "withdrawn")
    assert policy.evaluate(row, repo.evidence_for(row), now=NOW).result == m.PENDING_REVIEW
    assert repo.scalar("SELECT COUNT(*) FROM permission_evidence") == 2  # original kept


def test_expiry_is_checked_at_decision_time():
    c = cand("internet_archive", "item_one", license_normalized="cc_by")
    ev = official(c, expires_at=(NOW + timedelta(days=1)).isoformat())
    assert decide(c, [ev]).result == m.ELIGIBLE
    assert policy.evaluate(c, [ev], now=NOW + timedelta(days=2)).result == m.PENDING_REVIEW


# --- candidate state machine ----------------------------------------------


def test_every_transition_is_legal_or_raises(repo):
    for i, old in enumerate(m.CANDIDATE_STATES):
        for j, new in enumerate(m.CANDIDATE_STATES):
            cid = store(repo, cand(vid=f"v{i:02d}{j:02d}aaaaaa"))
            repo.conn.execute("UPDATE candidates SET state = ? WHERE candidate_id = ?", (old, cid))
            if new == old or new in m.LEGAL_TRANSITIONS[old]:
                repo.set_candidate_state(cid, new, "test")
                assert repo.get_candidate(cid)["state"] == new
            else:
                with pytest.raises(IllegalTransition):
                    repo.set_candidate_state(cid, new, "test")
                assert repo.get_candidate(cid)["state"] == old


def test_unknown_state_is_refused(repo):
    cid = store(repo, cand())
    with pytest.raises(ValueError):
        repo.set_candidate_state(cid, "verified", None)
    with pytest.raises(sqlite3.IntegrityError):
        repo.conn.execute("UPDATE candidates SET state = 'bogus' WHERE candidate_id = ?", (cid,))
