"""Candidate normalization, URL/ID deduplication, and platform adapter failures."""

from __future__ import annotations

import json

import httpx
import pytest

from video_agent import models as m
from video_agent.acquisition.retry import RetryPolicy
from video_agent.discovery.base import parse_iso8601_duration
from video_agent.discovery.bilibili import BilibiliAdapter
from video_agent.discovery.internet_archive import InternetArchiveAdapter, normalize_ia_license, pick_video_file
from video_agent.discovery.manual import read_url_list
from video_agent.discovery.vimeo import VimeoAdapter, normalize_vimeo
from video_agent.discovery.wikimedia import WikimediaCommonsAdapter
from video_agent.discovery.youtube import YouTubeAdapter, normalize_youtube
from video_agent.discovery.ytdlp_search import YtDlpSearchAdapter
from video_agent.ids import candidate_id, canonicalize_url, frame_id
from video_agent.logging_utils import redact, register_secret, sanitize_text

from conftest import make_candidate

FAST = RetryPolicy(max_attempts=3, base_seconds=0.01, max_seconds=0.02, jitter=False)


def client_for(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --- ids and URL deduplication --------------------------------------------


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ?si=tracking",
    "http://m.youtube.com/watch?feature=share&v=dQw4w9WgXcQ&t=10s",
    "youtube.com/embed/dQw4w9WgXcQ",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
])
def test_youtube_url_variants_give_one_candidate(url):
    assert canonicalize_url(url) == ("youtube", "dQw4w9WgXcQ")


def test_other_platform_urls():
    assert canonicalize_url("https://vimeo.com/123456789?share=copy") == ("vimeo", "123456789")
    assert canonicalize_url("https://www.bilibili.com/video/BV1xx411c7mD/?spm=1") == ("bilibili", "BV1xx411c7mD")
    assert canonicalize_url("https://archive.org/details/some_item-1") == ("internet_archive", "some_item-1")
    assert canonicalize_url("https://example.com/watch?v=dQw4w9WgXcQ") is None
    assert canonicalize_url("not a url") is None


def test_ids_are_stable_and_distinct():
    a = candidate_id("youtube", "dQw4w9WgXcQ")
    assert a == candidate_id("youtube", "dQw4w9WgXcQ") and len(a) == 16
    assert a != candidate_id("vimeo", "dQw4w9WgXcQ")
    assert frame_id(a, 12000) == f"{a}_0000012000"
    with pytest.raises(ValueError):
        frame_id(a, -1)


def test_same_video_from_several_queries_is_one_candidate(repo):
    c = make_candidate()
    cid1, new1 = repo.upsert_candidate(c, query="q1", category="cctv_weapon_positive", search_method="official_api")
    cid2, new2 = repo.upsert_candidate(c, query="q2", category="cctv_weapon_positive", search_method="official_api")
    assert cid1 == cid2 and new1 and not new2
    assert repo.scalar("SELECT COUNT(*) FROM candidates") == 1
    assert repo.scalar("SELECT COUNT(*) FROM candidate_queries") == 2
    assert repo.get_candidate(cid1)["category_conflict"] == 0


def test_candidate_found_under_two_categories_is_flagged(repo):
    c = make_candidate()
    cid, _ = repo.upsert_candidate(c, query="q1", category="cctv_weapon_positive", search_method="official_api")
    repo.upsert_candidate(c, query="q3", category="auxiliary_movie", search_method="official_api")
    assert repo.get_candidate(cid)["category_conflict"] == 1


def test_untrusted_text_is_sanitised_and_cannot_break_sql(repo):
    nasty = "Robert'); DROP TABLE candidates;--\x00\x07\n<script>"
    assert "\x00" not in sanitize_text(nasty) and "\x07" not in sanitize_text(nasty)
    assert len(sanitize_text("x" * 9000, 500)) == 500
    cid, _ = repo.upsert_candidate(make_candidate(title=nasty), query="q", category="cctv_weapon_positive",
                                   search_method="official_api")
    assert repo.get_candidate(cid)["title"] == nasty
    assert repo.scalar("SELECT COUNT(*) FROM candidates") == 1


def test_secrets_are_redacted_from_logs():
    register_secret("SUPERSECRETKEY123")
    assert "SUPERSECRETKEY123" not in redact("GET /search?key=SUPERSECRETKEY123&q=x")
    assert "abc123xyz" not in redact("https://api.test/videos?access_token=abc123xyz")


# --- normalization --------------------------------------------------------


def test_normalize_youtube_maps_fields_and_restrictions():
    item = {
        "id": "dQw4w9WgXcQ",
        "snippet": {"title": "A\x00B", "description": "d", "channelTitle": "Chan", "channelId": "UC1",
                    "publishedAt": "2024-01-02T03:04:05Z"},
        "contentDetails": {"duration": "PT1M30S", "definition": "hd",
                           "contentRating": {"ytRating": "ytAgeRestricted"}},
        "status": {"license": "creativeCommon", "privacyStatus": "public"},
    }
    c = normalize_youtube(item)
    assert c["duration_seconds"] == 90 and c["max_height"] == 720 and c["uploader_id"] == "UC1"
    assert "\x00" not in c["title"]
    assert c["restrictions"] == ["age_gated"]
    # The API does not name the CC variant, so it stays unknown until confirmed.
    assert c["license_raw"] == "creativeCommon" and c["license_normalized"] == "unknown"


def test_normalize_youtube_missing_optional_fields_stay_null():
    c = normalize_youtube({"id": "dQw4w9WgXcQ"})
    assert c["title"] is None and c["duration_seconds"] is None and c["max_height"] is None


def test_normalize_vimeo():
    c = normalize_vimeo({"uri": "/videos/987654", "name": "n", "duration": 42, "height": 1080, "license": "by-nc",
                         "user": {"name": "U", "uri": "/users/55"}, "privacy": {"view": "password"}})
    assert c["platform_video_id"] == "987654" and c["license_normalized"] == "cc_by_nc"
    assert c["restrictions"] == ["password_protected"] and c["uploader_id"] == "55"
    assert normalize_vimeo({"uri": "/videos/notanumber"}) is None


def test_iso_duration():
    assert parse_iso8601_duration("PT1H2M3S") == 3723
    assert parse_iso8601_duration("P1DT1S") == 86401
    assert parse_iso8601_duration("garbage") is None and parse_iso8601_duration(None) is None


def test_internet_archive_license_and_file_choice():
    assert normalize_ia_license("http://creativecommons.org/licenses/by-nc-nd/2.5/") == "cc_by_nc_nd"
    assert normalize_ia_license("https://creativecommons.org/licenses/by/4.0/") == "cc_by"
    assert normalize_ia_license("https://creativecommons.org/publicdomain/zero/1.0/") == "cc0"
    assert normalize_ia_license("http://creativecommons.org/licenses/publicdomain/") == "public_domain"
    assert normalize_ia_license("https://example.org/custom") == "unknown"
    assert normalize_ia_license(None) == "unknown"
    files = [
        {"name": "big.mp4", "format": "MPEG4", "size": "900000000"},
        {"name": "small.mp4", "format": "h.264", "size": "5000000"},
        {"name": "x.ogv", "format": "Ogg Video", "size": "6000000"},
        {"name": "secret.mp4", "format": "h.264", "size": "100", "private": "true"},
        {"name": "thumb.jpg", "format": "Thumbnail", "size": "10"},
    ]
    assert pick_video_file(files, 50 * 1024 * 1024)["name"] == "small.mp4"
    assert pick_video_file(files, 10) is None


# --- adapter behaviour and failures ---------------------------------------


def yt_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/search"):
        return httpx.Response(200, json={"items": [{"id": {"videoId": "dQw4w9WgXcQ"}}, {"id": {}}]})
    return httpx.Response(200, json={"items": [{
        "id": "dQw4w9WgXcQ", "snippet": {"title": "t"}, "contentDetails": {"duration": "PT10S"},
        "status": {"license": "youtube"}}]})


def test_youtube_ok_and_not_configured():
    ok = YouTubeAdapter("KEY", client_for(yt_handler), policy=FAST).search("q", "cctv_weapon_positive", 5)
    assert ok.status == m.A_OK and ok.candidates[0]["license_normalized"] == "platform_standard"
    none = YouTubeAdapter(None, client_for(yt_handler)).search("q", "cctv_weapon_positive", 5)
    assert none.status == m.A_NOT_CONFIGURED and none.candidates == []


@pytest.mark.parametrize("status,category", [(400, "client_error"), (401, "auth"), (404, "client_error")])
def test_client_errors_are_not_retried(status, category):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={"error": "x"})

    res = YouTubeAdapter("KEY", client_for(handler), policy=FAST, sleep=lambda s: None).search("q", "c", 5)
    assert res.status == m.A_ERROR and res.error_category == category and len(calls) == 1


def test_quota_exhausted_is_reported_as_quota():
    def handler(request):
        return httpx.Response(403, json={"error": {"errors": [{"reason": "quotaExceeded"}]}})

    res = YouTubeAdapter("KEY", client_for(handler), policy=FAST).search("q", "c", 5)
    assert res.status == m.A_ERROR and res.error_category == "quota"


def test_server_errors_retry_then_fail():
    calls, slept = [], []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    res = YouTubeAdapter("KEY", client_for(handler), policy=FAST, sleep=slept.append).search("q", "c", 5)
    assert res.status == m.A_ERROR and res.error_category == "server"
    assert len(calls) == FAST.max_attempts and res.retries == FAST.max_attempts - 1


def test_rate_limit_honours_retry_after_then_succeeds():
    state, slept = {"n": 0}, []

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return yt_handler(request)

    res = YouTubeAdapter("KEY", client_for(handler), policy=FAST, sleep=slept.append).search("q", "c", 5)
    assert res.status == m.A_OK and res.retries == 1
    assert slept[0] >= 7


def test_rate_limit_without_retry_after_uses_backoff():
    state, slept = {"n": 0}, []

    def handler(request):
        state["n"] += 1
        return httpx.Response(429) if state["n"] == 1 else yt_handler(request)

    res = YouTubeAdapter("KEY", client_for(handler), policy=FAST, sleep=slept.append).search("q", "c", 5)
    assert res.status == m.A_OK and slept == [FAST.base_seconds]


@pytest.mark.parametrize("body", ["", "<html>not json</html>", "[1,2,3]", '{"items": "nope"}'])
def test_malformed_and_empty_bodies_do_not_crash(body):
    def handler(request):
        return httpx.Response(200, text=body)

    res = YouTubeAdapter("KEY", client_for(handler), policy=FAST).search("q", "c", 5)
    assert res.status in (m.A_ERROR, m.A_OK) and res.candidates == []


def test_timeouts_and_network_errors_are_structured():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def reset(request):
        raise httpx.ConnectError("reset")

    for handler, category in ((timeout, "timeout"), (reset, "network")):
        res = VimeoAdapter("TOKEN", client_for(handler), policy=FAST, sleep=lambda s: None).search("q", "c", 5)
        assert res.status == m.A_ERROR and res.error_category == category


def test_vimeo_not_configured_and_ok():
    assert VimeoAdapter(None, client_for(lambda r: httpx.Response(500))).search("q", "c", 5).status == m.A_NOT_CONFIGURED

    def handler(request):
        assert request.headers["Authorization"] == "Bearer TOKEN"
        return httpx.Response(200, json={"data": [{"uri": "/videos/1234567", "license": "by"}, "junk"]})

    res = VimeoAdapter("TOKEN", client_for(handler), policy=FAST).search("q", "c", 5)
    assert res.status == m.A_OK and [c["license_normalized"] for c in res.candidates] == ["cc_by"]


def test_bilibili_is_unsupported_and_wikimedia_needs_contact():
    assert BilibiliAdapter().search("q", "c", 5).status == m.A_UNSUPPORTED
    res = WikimediaCommonsAdapter(client_for(lambda r: httpx.Response(200, json={})), contact=None).search("q", "c", 5)
    assert res.status == m.A_NOT_CONFIGURED


def test_ytdlp_search_fallback_does_nothing_when_disabled():
    res = YtDlpSearchAdapter("youtube", enabled=False).search("q", "c", 5)
    assert res.status == m.A_UNSUPPORTED and res.candidates == []


def ia_handler(request: httpx.Request) -> httpx.Response:
    if "advancedsearch" in request.url.path:
        return httpx.Response(200, json={"response": {"docs": [
            {"identifier": "item_one", "title": "Security camera clip", "licenseurl":
                "https://creativecommons.org/licenses/by/4.0/"},
            {"identifier": "item two bad id"},
            {"identifier": "item_dark", "licenseurl": "https://creativecommons.org/publicdomain/zero/1.0/"},
        ]}})
    if request.url.path.endswith("/item_one"):
        return httpx.Response(200, json={"metadata": {"title": "Security camera clip", "creator": "Someone",
                                                       "licenseurl": "https://creativecommons.org/licenses/by/4.0/"},
                                         "files": [{"name": "clip one.mp4", "format": "h.264", "size": "1000",
                                                    "length": "12.5", "height": "480", "sha1": "ab" * 20}]})
    return httpx.Response(200, json={"is_dark": True, "metadata": {}, "files": [
        {"name": "x.mp4", "format": "h.264", "size": "1000"}]})


def test_internet_archive_search_produces_candidates_and_adapter_evidence():
    adapter = InternetArchiveAdapter(client_for(ia_handler), policy=FAST, sleep=lambda s: None)
    res = adapter.search("security camera", "cctv_hard_negative", 5)
    assert res.status == m.A_OK
    by_id = {c["platform_video_id"]: c for c in res.candidates}
    assert set(by_id) == {"item_one", "item_dark"}
    one = by_id["item_one"]
    assert one["license_normalized"] == "cc_by" and one["duration_seconds"] == 12.5 and one["max_height"] == 480
    ev = res.evidence["item_one"]
    assert ev["evidence_type"] == "platform_official_download" and ev["created_by"] == "adapter:internet_archive"
    assert ev["detail"]["download_url"] == "https://archive.org/download/item_one/clip%20one.mp4"
    assert ev["detail"]["expected_sha1"] == "ab" * 20 and ev["detail"]["expected_size"] == 1000
    # A restricted item is still a candidate but gets no download evidence.
    assert by_id["item_dark"]["restrictions"] == ["login_required"] and "item_dark" not in res.evidence


def test_internet_archive_failure_is_an_error_not_a_crash():
    res = InternetArchiveAdapter(client_for(lambda r: httpx.Response(500)), policy=FAST,
                                 sleep=lambda s: None).search("rifle shooting", "c", 5)
    assert res.status == m.A_ERROR and res.error_category == "server"


def test_manual_url_list(tmp_path):
    f = tmp_path / "urls.txt"
    f.write_text("# comment\nhttps://youtu.be/dQw4w9WgXcQ\nhttps://vimeo.com/123456 auxiliary_movie\n"
                 "https://example.com/x\nhttps://vimeo.com/999999 bogus_category\n", encoding="utf-8")
    cands, problems = read_url_list(f)
    assert [(c["platform"], c["category"]) for c in cands] == [("youtube", None), ("vimeo", "auxiliary_movie")]
    assert len(problems) == 2
    assert json.dumps(cands)  # plain data
