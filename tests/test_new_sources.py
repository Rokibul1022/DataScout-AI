"""Pixabay, PeerTube, Bilibili search, the toy-gun group, and the extra YouTube search options."""

from __future__ import annotations

import httpx
import pytest

from video_agent import models as m
from video_agent import pipeline
from video_agent.discovery.peertube import (
    PeerTubeAdapter, normalize_peertube, peertube_license, pick_file, safe_host,
)
from video_agent.discovery.pixabay import PixabayAdapter, normalize_pixabay, pick_size
from video_agent.discovery.quota import ApiCache
from video_agent.discovery.youtube import YouTubeAdapter
from video_agent.eligibility import policy
from video_agent.eligibility.licenses import normalize_license, terms_for
from video_agent.eligibility.method_registry import REGISTRY
from video_agent.ranking.ranker import score_candidate

from test_discovery import FAST, client_for

MB = 1024 * 1024
HIT = {
    "id": 1234, "pageURL": "https://pixabay.com/videos/umbrella-rain-1234/", "tags": "umbrella, rain, walking",
    "duration": 14, "user": "someone", "user_id": 99,
    "videos": {
        "large": {"url": "https://cdn.pixabay.com/v/large.mp4", "width": 3840, "height": 2160, "size": 90 * MB},
        "medium": {"url": "https://cdn.pixabay.com/v/medium.mp4", "width": 1920, "height": 1080, "size": 30 * MB},
        "small": {"url": "https://cdn.pixabay.com/v/small.mp4", "width": 1280, "height": 720, "size": 12 * MB},
        "tiny": {"url": "https://cdn.pixabay.com/v/tiny.mp4", "width": 640, "height": 360, "size": 4 * MB},
    },
}


# --- licenses and the gate --------------------------------------------------------------------------


def test_new_platform_licenses_and_registry_entries():
    assert normalize_license("pixabay", "Pixabay Content License") == "pixabay_license"
    assert normalize_license("pixabay", "something else") == "unknown"
    assert [normalize_license("peertube", str(i)) for i in range(1, 8)] == [
        "cc_by", "cc_by_sa", "cc_by_nd", "cc_by_nc", "cc_by_nc_sa", "cc_by_nc_nd", "cc0"]
    assert normalize_license("peertube", "99") == "unknown"
    terms = terms_for("pixabay_license")
    assert terms.content_permission == m.GRANTED and terms.usage_restriction == "private_research_only"
    assert REGISTRY[("pixabay", "official_direct")].status == "permitted_with_evidence"
    assert REGISTRY[("peertube", "official_direct")].status == "permitted_with_evidence"
    assert REGISTRY[("pixabay", "ytdlp")].status == m.NOT_PERMITTED


def test_pixabay_candidate_is_eligible_only_with_the_adapters_download_evidence():
    cand, ev = normalize_pixabay(HIT, "https://pixabay.com/api/videos/", "ab" * 32, 500 * MB)
    cand = {**cand, "candidate_id": "c" * 16, "state": "discovered", "primary_category": "ordinary_hard_negative"}
    no_evidence = policy.evaluate(cand, [])
    assert no_evidence.result != m.ELIGIBLE                       # a method needs typed evidence
    ev = {**ev, "candidate_id": cand["candidate_id"], "evidence_id": "e1", "issued_at": m.utcnow()}
    yes = policy.evaluate(cand, [ev])
    assert yes.result == m.ELIGIBLE and yes.usage_restriction == "private_research_only"


# --- Pixabay -------------------------------------------------------------------------------------------


def test_pixabay_picks_the_tallest_rendition_within_720p_and_the_size_limit():
    name, entry = pick_size(HIT["videos"], 500 * MB)
    assert name == "small" and entry["height"] == 720
    assert pick_size(HIT["videos"], 3 * MB) is None                # nothing fits under the byte limit
    assert pick_size({"large": {"url": "http://x/y.mp4", "height": 360}}, MB) is None   # not https


def test_pixabay_search_builds_candidates_evidence_and_uses_the_cache(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.params.get("q"))
        assert request.url.params["safesearch"] == "true"
        return httpx.Response(200, json={"total": 1, "hits": [HIT, {"id": "nope"}]})

    adapter = PixabayAdapter("KEY", client_for(handler), policy=FAST, cache=ApiCache(tmp_path, 1))
    res = adapter.search("person with umbrella", "ordinary_hard_negative", 10)
    assert res.status == m.A_OK and [c["platform_video_id"] for c in res.candidates] == ["1234"]
    cand = res.candidates[0]
    assert cand["license_normalized"] == "pixabay_license" and cand["title"] == "umbrella, rain, walking"
    ev = res.evidence["1234"]
    assert ev["evidence_type"] == "platform_official_download" and ev["created_by"] == "adapter:pixabay"
    assert ev["detail"]["download_url"] == "https://cdn.pixabay.com/v/small.mp4"
    again = adapter.search("person with umbrella", "ordinary_hard_negative", 10)
    assert len(calls) == 1 and "1234" in again.evidence          # the cache keeps the evidence


def test_pixabay_without_a_key_is_not_configured_and_serves_one_group():
    adapter = PixabayAdapter(None, client_for(lambda r: httpx.Response(500)), policy=FAST)
    assert adapter.search("umbrella", "ordinary_hard_negative", 5).status == m.A_NOT_CONFIGURED
    assert adapter.categories == ("ordinary_hard_negative",)


# --- PeerTube -------------------------------------------------------------------------------------------

UUID = "0123456789abcdef0123456789abcdef"
PT_HIT = {
    "uuid": UUID, "name": "CCTV footage man with umbrella", "description": "street camera", "duration": 40,
    "url": f"https://tube.example.org/w/{UUID}", "licence": {"id": 1, "label": "Attribution"},
    "tags": ["cctv"], "account": {"name": "ann", "displayName": "Ann"}, "publishedAt": "2025-01-01T00:00:00Z",
}
PT_DETAIL = {"downloadEnabled": True, "files": [
    {"resolution": {"id": 1080}, "size": 20 * MB, "fileDownloadUrl": "https://tube.example.org/dl/1080.mp4"},
    {"resolution": {"id": 720}, "size": 9 * MB, "fileDownloadUrl": "https://tube.example.org/dl/720.mp4"},
]}


def test_peertube_licence_label_must_agree_with_its_id():
    assert peertube_license({"id": 1, "label": "Attribution"})[0] == "cc_by"
    assert peertube_license({"id": 5, "label": "Attribution - Non Commercial - Share Alike"})[0] == "cc_by_nc_sa"
    assert peertube_license({"id": 7, "label": "Public Domain Dedication"})[0] == "cc0"
    assert peertube_license({"id": 6, "label": "CC BY-NC-ND 4.0"})[0] == "cc_by_nc_nd"          # short form seen live
    assert peertube_license({"id": 1, "label": "CC BY 4.0"})[0] == "cc_by"
    assert peertube_license({"id": 1, "label": "CC BY-NC-ND 4.0"})[0] == "unknown"             # disagrees
    assert peertube_license({"id": 1, "label": "Attribution - Non Commercial"})[0] == "unknown"   # disagrees
    assert peertube_license(None)[0] == "unknown"


def test_peertube_host_must_be_a_public_https_name():
    assert safe_host("https://tube.example.org/w/x") == "tube.example.org"
    for bad in ("http://tube.example.org/w/x", "https://127.0.0.1/w/x", "https://localhost/x",
                "https://10.0.0.5/x", "ftp://a.b/x", None):
        assert safe_host(bad) is None


def test_peertube_normalizes_a_hit_with_download_evidence_and_respects_download_disabled():
    cand, ev = normalize_peertube(PT_HIT, PT_DETAIL, "https://tube.example.org/api/v1/videos/x", "cd" * 32, 500 * MB)
    assert cand["platform_video_id"] == f"{UUID}@tube.example.org" and cand["license_normalized"] == "cc_by"
    assert cand["max_height"] == 720 and ev["detail"]["download_url"].endswith("720.mp4")
    off, ev2 = normalize_peertube(PT_HIT, {**PT_DETAIL, "downloadEnabled": False}, "u", "cd" * 32, 500 * MB)
    assert off["restrictions"] == ["download_disabled"] and ev2 is None
    assert pick_file({"files": []}, MB) is None


def test_peertube_search_asks_sepiasearch_then_the_instance_and_skips_unlicensed_results():
    unlicensed = {**PT_HIT, "uuid": "f" * 32, "url": "https://tube.example.org/w/" + "f" * 32, "licence": None}
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url.host))
        if request.url.host == "sepiasearch.org":
            return httpx.Response(200, json={"total": 2, "data": [PT_HIT, unlicensed]})
        assert request.url.path == f"/api/v1/videos/{UUID}"                 # only the licensed one is detailed
        return httpx.Response(200, json=PT_DETAIL)

    adapter = PeerTubeAdapter(client_for(handler), policy=FAST, sleep=lambda s: None, pause_seconds=0)
    res = adapter.search("cctv footage umbrella", "cctv_hard_negative", 10)
    assert res.status == m.A_OK and len(res.candidates) == 1
    assert res.evidence[res.candidates[0]["platform_video_id"]]["created_by"] == "adapter:peertube"
    assert seen.count("sepiasearch.org") == 1


# --- toy guns ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("title", [
    "Airsoft player caught on CCTV waving a pistol", "Kid with a toy gun on security camera",
    "Nerf blaster war in the office, security camera footage",
])
def test_toy_guns_go_to_the_ambiguous_group_not_the_clean_ones(title):
    cand = {"title": title, "description": "security camera footage", "duration_seconds": 30}
    for query_category in ("cctv_weapon_positive", "cctv_hard_negative"):
        queries = [{"query": "CCTV footage man with gun", "category": query_category}]
        _score, breakdown, category = score_candidate(
            cand, queries, weights={"relevance": 1.0}, ideal_duration=(10, 600))
        assert category == "ambiguous_toy_weapon" and breakdown["category_match"] == "match"


def test_a_film_clip_with_a_prop_gun_stays_a_movie():
    cand = {"title": "Movie scene prop gun misfire", "description": "film clip", "duration_seconds": 30}
    queries = [{"query": "Movie scene person aiming pistol", "category": "auxiliary_movie"}]
    _s, _b, category = score_candidate(cand, queries, weights={"relevance": 1.0}, ideal_duration=(10, 600))
    assert category == "auxiliary_movie"


# --- YouTube: exclusion words, variants, channels -----------------------------------------------------------


def _yt_item(vid, title, tags=()):
    return {"id": vid, "snippet": {"title": title, "tags": list(tags)}, "contentDetails": {"duration": "PT10S"},
            "status": {"license": "youtube"}}


def test_youtube_exclusion_words_are_added_to_new_searches_and_applied_locally_to_cached_ones(tmp_path):
    seen_q = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            seen_q.append(request.url.params["q"])
            return httpx.Response(200, json={"items": [{"id": {"videoId": "aaaaaaaaaaa"}},
                                                       {"id": {"videoId": "bbbbbbbbbbb"}}]})
        return httpx.Response(200, json={"items": [_yt_item("aaaaaaaaaaa", "Armed robbery CCTV"),
                                                   _yt_item("bbbbbbbbbbb", "GTA 5 robbery scene")]})

    cache = ApiCache(tmp_path, 30)
    plain = YouTubeAdapter("K", client_for(handler), policy=FAST, cache=cache)
    plain.search("armed robbery cctv", "cctv_weapon_positive", 10)               # cached with no exclusion
    adapter = YouTubeAdapter("K", client_for(handler), policy=FAST, cache=cache,
                             exclude_terms=["gta", "movie"], exclude_categories=["cctv_weapon_positive"])
    res = adapter.search("armed robbery cctv", "cctv_weapon_positive", 10)
    assert [c["platform_video_id"] for c in res.candidates] == ["aaaaaaaaaaa"]   # filtered, no new call
    assert len(seen_q) == 1
    adapter.search("a fresh query", "cctv_weapon_positive", 10)
    assert seen_q[-1] == "a fresh query -gta -movie"
    adapter.search("a fresh query two", "auxiliary_movie", 10)                    # other groups are untouched
    assert seen_q[-1] == "a fresh query two"


def test_youtube_variants_are_separate_searches_with_their_own_parameters(tmp_path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            seen.append((request.url.params.get("regionCode"), request.url.params.get("publishedAfter")))
            vid = "r" * 11 if request.url.params.get("regionCode") else "p" * 11
            return httpx.Response(200, json={"items": [{"id": {"videoId": vid}}]})
        ids = request.url.params["id"].split(",")
        return httpx.Response(200, json={"items": [_yt_item(i, "CCTV") for i in ids]})

    adapter = YouTubeAdapter("K", client_for(handler), policy=FAST, cache=ApiCache(tmp_path, 30),
                             variants=[{"regionCode": "IN"}, {"publishedAfter": "2025-01-01T00:00:00Z"}])
    res = adapter.search("q", "cctv_weapon_positive", 10)
    assert seen == [(None, None), ("IN", None), (None, "2025-01-01T00:00:00Z")]
    assert len(res.candidates) == 2                                   # two of the three searches returned a new id


def test_youtube_channel_uploads_are_listed_cheaply_and_filtered_by_category(tmp_path):
    channel = "UC" + "a" * 22
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path.rsplit("/", 1)[-1])
        if request.url.path.endswith("/search"):
            return httpx.Response(200, json={"items": []})
        if request.url.path.endswith("/playlistItems"):
            assert request.url.params["playlistId"] == "UU" + "a" * 22
            return httpx.Response(200, json={"items": [
                {"contentDetails": {"videoId": "g" * 11}}, {"contentDetails": {"videoId": "h" * 11}}]})
        return httpx.Response(200, json={"items": [
            _yt_item("g" * 11, "Surveillance video shows gunman at shop"),
            _yt_item("h" * 11, "Weather report for tonight")]})

    adapter = YouTubeAdapter("K", client_for(handler), policy=FAST, cache=ApiCache(tmp_path, 30),
                             channels=[channel])
    res = adapter.search("q", "cctv_weapon_positive", 10)
    assert [c["platform_video_id"] for c in res.candidates] == ["g" * 11]
    assert "from listed channels" in res.detail
    assert paths.count("playlistItems") == 1                           # one listing, cached for the next query
    adapter.search("another", "cctv_weapon_positive", 10)
    assert paths.count("playlistItems") == 1


# --- Bilibili and the run wiring ------------------------------------------------------------------------------


def test_bilibili_is_searched_through_ytdlp_only_when_that_setting_is_on(ctx_factory):
    from video_agent.discovery.bilibili import BilibiliAdapter
    from video_agent.discovery.ytdlp_search import YtDlpSearchAdapter

    on = ctx_factory(search={"bilibili_ytdlp_search": True})
    adapter = pipeline.build_adapters(on, httpx.Client())["bilibili"]
    assert isinstance(adapter, YtDlpSearchAdapter) and adapter.enabled
    off = ctx_factory(search={"bilibili_ytdlp_search": False})
    assert isinstance(pipeline.build_adapters(off, httpx.Client())["bilibili"], BilibiliAdapter)


def test_a_category_only_some_platforms_serve_is_not_searched_elsewhere(ctx_factory):
    class Fake:
        search_method = "official_api"
        categories = None

        def __init__(self, name):
            self.name, self.calls = name, []

        def search(self, query, category, limit):
            self.calls.append(category)
            from video_agent.discovery.base import ok_result
            return ok_result([])

    ctx = ctx_factory()
    ctx.cfg.queries = {"ordinary_hard_negative": ["man with umbrella"], "cctv_hard_negative": ["CCTV umbrella"]}
    youtube, pixabay = Fake("youtube"), Fake("pixabay")
    pixabay.categories = ("ordinary_hard_negative",)
    pipeline.discover(ctx, adapters={"youtube": youtube, "pixabay": pixabay})
    assert youtube.calls == ["cctv_hard_negative"]                       # stock-footage group is not spent on YouTube
    assert pixabay.calls == ["ordinary_hard_negative"]
