"""Query planning, category checks and ranking, per-category limits, top-up, OIV7 classes, predicted boxes."""

from __future__ import annotations

import io
import json
import zipfile

import httpx
import pytest
from PIL import Image

from video_agent import models as m
from video_agent import pipeline
from video_agent.acquisition.retry import RetryPolicy
from video_agent.config import Config
from video_agent.dataset import exporter
from video_agent.dataset.package import build_zip, draw_boxes
from video_agent.db.repository import Repository
from video_agent.dedup.engine import run_dedup
from video_agent.discovery.internet_archive import InternetArchiveAdapter, looks_like_a_rip, normalize_ia
from video_agent.discovery.query_planner import (
    check_category, kinds_in_text, lucene_variants, plan_query,
)
from video_agent.discovery.vimeo import VimeoAdapter, normalize_vimeo
from video_agent.eligibility import policy
from video_agent.evaluation.metrics import NE, evaluate_all
from video_agent.ranking.ranker import rank_all, score_candidate
from video_agent.screening.base import automated_hint, summarize

from conftest import FFMPEG, make_candidate, needs_ffmpeg, textured
from test_dedup import build_dataset

FAST = RetryPolicy(max_attempts=2, base_seconds=0.01, max_seconds=0.02, jitter=False)
WEIGHTS = Config.model_validate({"storage": {"root": "x"}}).ranking.weights

# --- the planner ----------------------------------------------------------


@pytest.mark.parametrize("query,families", [
    ("CCTV surveillance footage person carrying rifle", {"footage", "rifle"}),
    ("Security camera footage armed person walking", {"footage", "weapon"}),
    ("Person holding handgun walking video", {"handgun"}),
    ("Surveillance footage person holding knife", {"footage", "knife"}),
    ("CCTV person carrying umbrella surveillance", {"footage", "umbrella"}),
    ("CCTV person carrying long pipe or rod", {"footage", "pipe"}),
    ("CCTV security footage person holding mobile phone", {"footage", "phone"}),
    ("CCTV person carrying sports equipment", {"footage", "sports"}),
    ("Action movie person carrying rifle full body", {"movie", "rifle"}),
    ("Film scene knife visible person walking", {"movie", "knife"}),
])
def test_queries_split_into_the_expected_concepts(query, families):
    assert set(plan_query(query).families) == families


def test_boolean_search_has_a_synonym_group_per_concept():
    strict, relaxed = lucene_variants("CCTV surveillance footage person carrying rifle")
    assert strict.startswith("(") and " AND " in strict
    assert "cctv" in strict and '"security camera"' in strict and "rifle" in strict and "carbine" in strict
    assert "cctv" not in relaxed and "rifle" in relaxed                # object concepts alone
    assert lucene_variants("person holding handgun")[0].count(" AND ") == 0   # one concept, one group
    assert lucene_variants("men walking at night") == ["men AND walking AND night", "men OR walking OR night"]
    assert lucene_variants("the of and") == []


def test_training_film_is_not_a_movie():
    assert "movie" not in kinds_in_text("War Department training film on the rifle")
    assert "movie" not in kinds_in_text("restored 16mm film of a pistol range")
    assert "movie" in kinds_in_text("Hollywood action movie gunfight")
    assert kinds_in_text("Rifle shooting at CCTV camera") >= {"weapon"}


# --- category check -------------------------------------------------------


@pytest.mark.parametrize("category,text,verdict", [
    ("cctv_weapon_positive", "CCTV footage of a man with a rifle at a gate", "match"),
    ("cctv_weapon_positive", "surveillance camera video of a street", "partial"),      # no weapon mentioned
    ("cctv_weapon_positive", "Rifle shooting range tips", "partial"),                  # no camera type
    ("cctv_weapon_positive", "Full movie: CCTV gunman scene", "mismatch"),             # movie belongs elsewhere
    ("cctv_weapon_positive", "Birthday party video", "mismatch"),
    ("ordinary_weapon_positive", "How to grip a pistol, handgun basics", "match"),
    ("ordinary_weapon_positive", "Hollywood action movie with a pistol", "mismatch"),
    ("cctv_hard_negative", "CCTV camera footage, man carrying an umbrella", "match"),
    ("cctv_hard_negative", "CCTV footage of a man with a gun", "mismatch"),            # a positive, not a negative
    ("auxiliary_movie", "Western movie gunfight scene", "match"),
    ("auxiliary_movie", "Rifle marksmanship training", "partial"),
])
def test_category_check(category, text, verdict):
    assert check_category(category, text).verdict == verdict


def test_category_check_explains_itself():
    c = check_category("cctv_weapon_positive", "surveillance camera video of a street")
    assert c.found == ("footage",) and c.missing == ("weapon",)
    assert "does not mention weapon" in c.describe()
    assert check_category("not_a_category", "anything").verdict == "not_checked"


def test_a_concept_only_in_a_long_description_does_not_make_a_match():
    from video_agent.discovery.query_planner import strong_text

    # The subject is the title, the tags, and the first 200 characters of the description.
    title = "Basic Android Security 2021"
    desc = "A guide to keeping your phone and accounts safe in everyday life. " * 5 + \
           "Also covers choosing a security camera and avoiding phone scams. " * 3
    full = f"{title} {desc}"
    strong = strong_text(title, desc)
    assert "security camera" not in strong.lower()
    assert check_category("cctv_hard_negative", full, strong).verdict == "mismatch"      # no camera type in the subject
    assert check_category("cctv_hard_negative", full).verdict != "mismatch"              # the old check was fooled
    tagged = strong_text("Night footage", "Short clip. Tags: cctv, umbrella, street")
    assert check_category("cctv_hard_negative", "Night footage Short clip", tagged).verdict == "match"


@pytest.mark.parametrize("text,category", [
    ("Duke Nukem 3D Sega Saturn gameplay with surveillance camera and rifle", "cctv_weapon_positive"),
    ("CCTV rifle capcut template", "cctv_weapon_positive"),
    ("The Ramrodder (1969) exploitation film trailer with a rifle", "auxiliary_movie"),
    ("Naked man holding a pistol", "ordinary_weapon_positive"),
    ("Cartoon animation of a cctv umbrella", "cctv_hard_negative"),
])
def test_games_and_adult_content_are_excluded_from_every_category(text, category):
    assert check_category(category, text).verdict == "mismatch"


def test_online_surveillance_and_nuclear_weapons_are_not_cctv_or_hand_held_weapons():
    assert "footage" not in kinds_in_text("Tips to help avoid online surveillance by the NSA")
    assert "footage" not in kinds_in_text("Mass surveillance and privacy")
    assert "footage" in kinds_in_text("Surveillance camera video of a car park")
    assert "footage" in kinds_in_text("Night-vision surveillance footage")
    assert "weapon" not in kinds_in_text("How the atomic bomb destroyed Hiroshima. Tags: Nuclear weapons")
    assert "weapon" not in kinds_in_text("Chemical weapons treaty and weapons of mass destruction")
    assert "weapon" not in kinds_in_text("How the bomb hit Japan. Tags: Atomic-nuclear: Weapons, World War II")
    assert "weapon" in kinds_in_text("A man carrying a weapon along the road")
    assert "weapon" in kinds_in_text("Nuclear plant security guard with a rifle")      # a real firearm word still counts
    # A shooting event is a weapon video, so it cannot be filed as a hard negative.
    assert "weapon" in kinds_in_text("Kerch Polytechnic College Massacre Footages")
    assert check_category("cctv_hard_negative", "CCTV footage of the school shooting").verdict == "mismatch"
    assert check_category("cctv_hard_negative", "Tips to avoid online surveillance").verdict == "mismatch"
    assert set(plan_query("Night-vision surveillance armed person").families) >= {"footage", "weapon"}


def test_body_worn_cameras_are_not_cctv():
    assert "footage" not in kinds_in_text("Body cam video: police dog bites suspect")
    assert "footage" not in kinds_in_text("Dash cam footage of a crash")
    assert "footage" in kinds_in_text("Security camera footage of the car park")


def test_short_queries_for_engines_that_need_every_word():
    from video_agent.discovery.query_planner import short_queries

    assert short_queries("CCTV surveillance footage person carrying rifle") == ["cctv rifle", "surveillance rifle"]
    assert short_queries("CCTV person carrying umbrella surveillance")[0] == "cctv umbrella"
    assert short_queries("Film scene knife visible person walking")[0] == "film knife"
    assert short_queries("Person holding handgun walking video") == ["handgun"]
    assert short_queries("CCTV empty-handed person walking low resolution") == []     # no object concept to pair


def test_vimeo_falls_back_to_short_queries_when_the_long_one_finds_nothing():
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params["query"]
        asked.append(q)
        items = [] if len(q.split()) > 3 else [{"uri": f"/videos/{abs(hash(q)) % 9_000_000 + 1_000_000}",
                                                "name": f"clip for {q}", "license": "by"}]
        return httpx.Response(200, json={"data": items})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = VimeoAdapter("TOKEN", client, policy=FAST, sleep=lambda s: None, min_interval=0).search(
        "CCTV surveillance footage person carrying rifle", "cctv_weapon_positive", 10)
    assert asked == ["CCTV surveillance footage person carrying rifle", "cctv rifle", "surveillance rifle"]
    assert res.status == m.A_OK and len(res.candidates) == 2


# --- ranking pins the right video to the right category --------------------


def cand(title, description="", vid="v0000000001", **extra):
    return make_candidate("youtube", vid, title=title, description=description, **extra)


def test_the_matching_video_outranks_the_off_topic_one_for_a_category():
    q = [{"query": "CCTV surveillance footage person carrying rifle", "category": "cctv_weapon_positive"}]
    kw = dict(weights=WEIGHTS, ideal_duration=(10, 600))
    on_topic, bd_on, cat = score_candidate(cand("CCTV footage: man carrying a rifle across a car park"), q, **kw)
    half, bd_half, _ = score_candidate(cand("Rifle range day with friends"), q, **kw)
    off, bd_off, _ = score_candidate(cand("Cooking pasta at home"), q, **kw)
    assert bd_on["category_match"] == "match" and bd_half["category_match"] == "partial"
    assert bd_off["category_match"] == "mismatch"
    assert on_topic > half > off and cat == "cctv_weapon_positive"


def test_a_video_goes_to_the_category_its_metadata_supports(repo):
    c = cand("Hollywood action movie: gunfight scene with a rifle")
    cid, _ = repo.upsert_candidate(c, query="CCTV surveillance footage person carrying rifle",
                                   category="cctv_weapon_positive", search_method="official_api")
    repo.upsert_candidate(c, query="Action movie person carrying rifle full body", category="auxiliary_movie",
                          search_method="official_api")
    rank_all(repo, weights=WEIGHTS, ideal_duration=(10, 600))
    row = repo.get_candidate(cid)
    assert row["primary_category"] == "auxiliary_movie" and row["category_match"] == "match"
    assert "metadata only" in row["score_breakdown"]


# --- Internet Archive: boolean search, rips ---------------------------------


def test_internet_archive_sends_a_boolean_query_and_a_relaxed_one_when_short():
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "advancedsearch" in request.url.path:
            sent.append(request.url.params["q"])
            return httpx.Response(200, json={"response": {"docs": []}})
        return httpx.Response(404)

    res = InternetArchiveAdapter(httpx.Client(transport=httpx.MockTransport(handler)), policy=FAST,
                                 sleep=lambda s: None).search("CCTV surveillance footage person carrying rifle",
                                                              "cctv_weapon_positive", 10)
    assert res.status == m.A_OK and res.candidates == []
    assert len(sent) == 2                                           # strict found nothing, so relaxed ran
    assert " AND " in sent[0] and "cctv" in sent[0] and "rifle" in sent[0]
    assert "mediatype:(movies)" in sent[0] and "licenseurl" in sent[0]
    assert "cctv" not in sent[1] and "rifle" in sent[1]


def test_a_commercial_rip_with_a_cc_tag_is_not_trusted():
    assert looks_like_a_rip("Flash Point [2007] (DVDrip)") and looks_like_a_rip("Movie.2010.BluRay.x264")
    assert not looks_like_a_rip("Night of the Living Dead (1968)") and not looks_like_a_rip("Rifle training film")
    doc = {"identifier": "flashpoint", "title": "Flash Point [2007] (DVDrip)"}
    meta = {"metadata": {"title": "Flash Point [2007] (DVDrip)",
                         "licenseurl": "https://creativecommons.org/licenses/by/4.0/"},
            "files": [{"name": "f.mp4", "format": "h.264", "size": "1000", "length": "60"}]}
    cand_, evidence = normalize_ia(doc, meta, "https://archive.org/metadata/flashpoint", "ab", 1e9)
    assert cand_["license_normalized"] == "cc_by" and "license_implausible" in cand_["restrictions"]
    assert evidence is None                                         # no download evidence is produced
    decision = policy.evaluate({**cand_, "candidate_id": "x"}, [])
    assert decision.result == m.REJECTED and "license_implausible" in decision.reasons[0]
    assert "license_implausible" in m.HARD_RESTRICTIONS


# --- Vimeo ---------------------------------------------------------------


def test_vimeo_search_can_filter_by_license_and_keeps_tags():
    seen, queries = {}, []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        queries.append(request.url.params["query"])
        return httpx.Response(200, json={"data": [{
            "uri": "/videos/1234567", "name": "Range day", "description": "At the range", "license": "by",
            "duration": 120, "height": 720, "user": {"name": "U", "uri": "/users/9"},
            "privacy": {"view": "anybody", "download": True}, "tags": [{"name": "rifle"}, {"name": "range"}]}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = VimeoAdapter("TOKEN", client, license_filter="CC", policy=FAST).search("rifle range", "x", 5)
    assert seen["filter"] == "CC" and queries[0] == "rifle range"       # asked as written first
    c = res.candidates[0]
    assert "Tags: rifle, range" in c["description"] and c["license_normalized"] == "cc_by"
    assert c["raw_metadata"]["uploader_download_enabled"] is True
    # The uploader's own download setting is not a download link, so nothing becomes eligible.
    assert policy.evaluate({**c, "candidate_id": "x"}, []).result == m.PENDING_REVIEW
    plain = VimeoAdapter("TOKEN", client, policy=FAST)
    plain.search("rifle", "x", 5)
    assert "filter" not in seen or seen["query"] == "rifle"
    assert normalize_vimeo({"uri": "/videos/5555555", "privacy": {}})["raw_metadata"]["uploader_download_enabled"] is False


# --- the detector's class names -----------------------------------------


def box(name, conf=0.9):
    return {"class": name, "confidence": conf, "box": [0, 0, 10, 10]}


def test_open_images_names_are_understood():
    s = summarize([box("Man"), box("Person"), box("Handgun"), box("Umbrella"), box("Mobile phone"), box("Tripod")])
    assert s["persons"] == 1                           # one figure boxed twice is not two people
    assert s["potential_weapon_objects"] == ["handgun"]
    assert s["long_objects"] == ["tripod", "umbrella"] and s["other_handheld"] == ["mobile phone"]
    assert summarize([box("Man"), box("Woman"), box("Boy")])["persons"] == 3
    for weapon in ("Rifle", "Shotgun", "Weapon", "Knife", "Kitchen knife", "Dagger", "Sword", "Handgun"):
        assert summarize([box(weapon)])["potential_weapon_objects"], weapon
    assert automated_hint([box("Rifle")]) == m.CANDIDATE_POSITIVE
    assert automated_hint([box("Person"), box("Tool")]) is None      # never a negative, never verified


# --- strict relevance ---------------------------------------------------


def screened(repo, layout, category):
    ids = build_dataset(repo, layout, {i * 10_000: textured(1100 + i) for i in range(3)}, category=category)
    repo.add_screening(ids[0], "oiv7", "v", [box("Man"), box("Rifle")])
    repo.add_screening(ids[1], "oiv7", "v", [box("Man")])
    repo.add_screening(ids[2], "oiv7", "v", [box("Chair")])
    return ids


def ctx_with(repo, layout, **screening):
    cfg = Config.model_validate({"storage": {"root": str(layout.root)}, "screening": screening})
    return pipeline.Context(cfg, layout, repo, {})


def test_strict_mode_keeps_only_weapon_object_frames_in_weapon_categories(repo, layout):
    ids = screened(repo, layout, "ordinary_weapon_positive")
    stats = pipeline.relevance(ctx_with(repo, layout, require_weapon_object_in_weapon_categories=True))
    assert stats == {"relevant": 1, "not_relevant": 2, "not_evaluated": 0}
    rows = {r["frame_id"]: r for r in repo.fetchall("SELECT * FROM frames")}
    assert rows[ids[0]]["relevance_status"] == "relevant" and "rifle" in rows[ids[0]]["relevance_reason"]
    assert "no weapon-class object" in rows[ids[1]]["relevance_reason"]
    assert {r["verification_status"] for r in rows.values()} == {m.UNREVIEWED}


def test_strict_mode_does_not_apply_to_hard_negatives_but_a_detected_gun_sets_a_frame_aside(repo, layout):
    ids = screened(repo, layout, "cctv_hard_negative")
    stats = pipeline.relevance(ctx_with(repo, layout, require_weapon_object_in_weapon_categories=True))
    # A person alone is enough; the frame with a detected rifle is not a hard negative; no person: set aside.
    assert stats == {"relevant": 1, "not_relevant": 2, "not_evaluated": 0}
    rows = {r["frame_id"]: r for r in repo.fetchall("SELECT * FROM frames")}
    assert rows[ids[1]]["relevance_status"] == "relevant"
    assert "not a hard negative" in rows[ids[0]]["relevance_reason"]
    assert {r["verification_status"] for r in rows.values()} == {m.UNREVIEWED}   # nothing is labelled


# --- per-category limits and category mismatch ---------------------------


def local_files(ctx, corpus, names, category):
    ids = []
    for name in names:
        ids.append(pipeline.import_local(ctx, corpus[name], category=category, evidence_type="own_content",
                                         reviewer="tester", declaration="generated locally with ffmpeg"))
    return ids


@needs_ffmpeg
def test_category_limit_and_topup_fetch_only_what_is_missing(ctx_factory, corpus):
    ctx = ctx_factory()
    a = local_files(ctx, corpus, ["moving", "lowres", "reencoded"], "cctv_weapon_positive")
    b = local_files(ctx, corpus, ["static"], "cctv_hard_negative")
    pipeline.eligibility(ctx)
    stats = pipeline.acquire(ctx, category_limits={"cctv_weapon_positive": 1, "cctv_hard_negative": 1})
    assert stats["downloaded"] == 2 and stats["category_capped"] == 2
    assert pipeline.videos_by_category(ctx) == {"cctv_weapon_positive": 1, "cctv_hard_negative": 1}
    assert ctx.repo.scalar("SELECT COUNT(*) FROM job_events WHERE category = 'category_cap'") == 1
    for stage in (pipeline.extract, pipeline.filter_frames, pipeline.dedup):
        stage(ctx)
    assert pipeline.usable_frames_by_category(ctx).get("cctv_weapon_positive", 0) < 100

    result = pipeline.topup(ctx, categories=["cctv_weapon_positive", "cctv_hard_negative"], min_frames=1000,
                            rounds=2, step=1)
    assert [r["downloaded"] for r in result["rounds"]] == [2, 0] or sum(r["downloaded"] for r in result["rounds"]) == 2
    assert pipeline.videos_by_category(ctx)["cctv_weapon_positive"] == 3     # both missing videos fetched
    assert pipeline.videos_by_category(ctx)["cctv_hard_negative"] == 1       # nothing left to fetch
    assert ctx.repo.get_candidate(a[2])["state"] == m.PROCESSED and b


@needs_ffmpeg
def test_topup_does_nothing_when_every_category_is_met(ctx_factory, corpus):
    ctx = ctx_factory()
    local_files(ctx, corpus, ["moving"], "cctv_weapon_positive")
    pipeline.eligibility(ctx)
    pipeline.acquire(ctx)
    for stage in (pipeline.extract, pipeline.filter_frames, pipeline.dedup):
        stage(ctx)
    result = pipeline.topup(ctx, categories=["cctv_weapon_positive"], min_frames=1, rounds=3, step=2)
    assert result["rounds"] == []


def eligible_ia(repo, vid, title, category, **extra):
    c = make_candidate("internet_archive", vid, title=title, license_normalized="cc_by", **extra)
    cid, _ = repo.upsert_candidate(c, query="q", category=category, search_method="official_api")
    repo.add_evidence({
        "candidate_id": cid, "kind": "method", "evidence_type": "platform_official_download",
        "platform": "internet_archive", "method": "official_direct", "created_by": "adapter:internet_archive",
        "detail": {"endpoint": "e", "response_field": "f", "response_sha256": "h",
                   "download_url": "https://dl/x.mp4", "retrieved_at": "2026-10-13T00:00:00Z"}})
    repo.set_candidate_state(cid, m.ELIGIBLE, "test")
    return cid


@needs_ffmpeg
def test_candidates_that_do_not_fit_the_category_are_skipped(repo, layout, corpus):
    from test_retry_and_acquisition import FakeBackend, manager

    good = eligible_ia(repo, "good_one", "CCTV footage: man carrying a rifle", "cctv_weapon_positive",
                       duration_seconds=8.0, description="")
    part = eligible_ia(repo, "part_one", "Surveillance camera video of a car park", "cctv_weapon_positive",
                       duration_seconds=8.0, uploader_id="u2", description="")
    bad = eligible_ia(repo, "bad_one", "Birthday party", "cctv_weapon_positive", duration_seconds=8.0,
                      uploader_id="u3", description="")
    rank_all(repo, weights=WEIGHTS, ideal_duration=(10, 600))
    assert [repo.get_candidate(c)["category_match"] for c in (good, part, bad)] == ["match", "partial", "mismatch"]
    backend = FakeBackend(corpus["moving"])
    stats = manager(repo, layout, backend).run(repo.start_job("acquire"))
    assert stats["downloaded"] == 1 and stats["category_mismatch"] == 2 and backend.calls == 1
    assert repo.get_candidate(good)["state"] == m.DOWNLOADED
    assert repo.get_candidate(part)["state"] == m.ELIGIBLE and repo.get_candidate(bad)["state"] == m.ELIGIBLE
    assert repo.scalar("SELECT COUNT(*) FROM job_events WHERE category = 'category_mismatch'") == 1
    loose = manager(repo, layout, backend, allow_partial_category_match=True).run(repo.start_job("acquire"))
    assert loose["downloaded"] == 1 and repo.get_candidate(part)["state"] == m.DOWNLOADED
    assert repo.get_candidate(bad)["state"] == m.ELIGIBLE                  # a mismatch is never fetched


# --- per-category evaluation ----------------------------------------------


def test_category_results_report_goals_and_reasons(repo, layout):
    ids = build_dataset(repo, layout, {i * 10_000: textured(1200 + i) for i in range(4)},
                        category="ordinary_weapon_positive")
    repo.add_screening(ids[0], "oiv7", "v", [box("Man"), box("Rifle")])
    repo.add_screening(ids[1], "oiv7", "v", [box("Woman")])
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    pending, _ = repo.upsert_candidate(make_candidate("youtube", "ytpending001", title="CCTV rifle"), query="q",
                                       category="cctv_weapon_positive", search_method="official_api")
    repo.set_candidate_state(pending, m.PENDING_REVIEW, "x")
    targets = {"categories": ["ordinary_weapon_positive", "cctv_weapon_positive", "auxiliary_movie"],
               "min_usable_frames": 3, "videos_per_category": {"ordinary_weapon_positive": 5}}
    res = evaluate_all(repo, layout, targets)["category_results"]
    ordinary = res["ordinary_weapon_positive"]
    assert ordinary["usable_frames"] == 4 and ordinary["goal_met"] is True and ordinary["videos_downloaded"] == 1
    assert ordinary["usable_frames_with_person_detected"] == 2
    assert ordinary["usable_frames_with_weapon_object_detected"] == 1 and ordinary["video_goal"] == 5
    cctv = res["cctv_weapon_positive"]
    assert cctv["usable_frames"] == 0 and cctv["goal_met"] is False
    assert "pending review" in cctv["shortfall_reason"] and "youtube" in cctv["shortfall_reason"]
    assert cctv["usable_frames_with_person_detected"] == NE                 # nothing was screened: not zero
    assert cctv["detector_confirmed_frames"] == NE
    # The goal is met on metadata and person frames, but only one frame carries a weapon box: say so.
    assert ordinary["detector_confirmed_frames"] == 1 and "detector confirms only 1" in ordinary["caveat"]
    assert "weapon-class box" in ordinary["detector_confirmation_basis"]
    assert "no candidate was found" in res["auxiliary_movie"]["shortfall_reason"]


# --- predicted boxes ------------------------------------------------------


def test_predicted_boxes_are_exported_as_predictions_and_drawn_in_the_zip(repo, layout, tmp_path):
    ids = build_dataset(repo, layout, {0: textured(1300), 10_000: textured(1301)})
    repo.add_screening(ids[0], "yolov8s-oiv7.pt", "abc", [
        {"class": "Man", "confidence": 0.91, "box": [20, 20, 200, 300]},
        {"class": "Rifle", "confidence": 0.55, "box": [100, 100, 260, 140]}])
    repo.add_screening(ids[1], "yolov8s-oiv7.pt", "abc", [])
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    summary = exporter.export_all(repo, layout)
    assert summary["predicted_boxes"] == 2
    lines = [json.loads(x) for x in (layout.annotations / "predicted_boxes.jsonl").read_text().splitlines()]
    first = next(x for x in lines if x["frame_id"] == ids[0])
    assert first["detector"] == "yolov8s-oiv7.pt" and "unverified" in first["status"]
    assert first["predictions"][1] == {"object_name": "Rifle", "confidence": 0.55,
                                       "box_xyxy_pixels": [100, 100, 260, 140]}
    assert not any(exporter.LABEL_FIELDS & set(x) for x in lines)
    manifest = [json.loads(x) for x in (layout.annotations / "frame_manifest.jsonl").read_text().splitlines()]
    assert {x["verification_status"] for x in manifest} == {m.UNREVIEWED}

    (layout.annotations / "permission_requests").mkdir()
    (layout.annotations / "permission_requests" / "draft.txt").write_text("To: an uploader", encoding="utf-8")
    stats = build_zip(repo, layout, tmp_path / "d.zip", "demo")
    assert stats["frames"] == 2 and stats["annotated_previews"] == 1
    with zipfile.ZipFile(tmp_path / "d.zip") as zf:
        names = zf.namelist()
        previews = [n for n in names if n.startswith("annotated/")]
        assert len(previews) == 1 and "annotations/predicted_boxes.jsonl" in names
        assert not any("permission_requests" in n for n in names)           # drafts to third parties stay local
        notice = zf.read("DATASET_README.txt").decode()
        assert "predictions" in notice and "not ground truth" in notice
        with Image.open(io.BytesIO(zf.read(previews[0]))) as drawn, Image.open(layout.abs(first["image_path"])) as src:
            assert drawn.size == src.size
    with Image.open(layout.abs(first["image_path"])) as original:
        original.load()                                                     # the stored frame is unchanged
    assert draw_boxes(layout.abs(first["image_path"]), [{"class": "Rifle", "confidence": 0.5, "box": [1, 1, 9, 9]}])


@needs_ffmpeg
def test_topup_stops_at_the_hard_cap_even_when_the_goal_is_not_met(ctx_factory, corpus):
    ctx = ctx_factory()
    local_files(ctx, corpus, ["moving", "lowres", "reencoded", "static"], "cctv_weapon_positive")
    pipeline.eligibility(ctx)
    pipeline.acquire(ctx, category_limits={"cctv_weapon_positive": 1})
    for stage in (pipeline.extract, pipeline.filter_frames, pipeline.dedup):
        stage(ctx)
    result = pipeline.topup(ctx, categories=["cctv_weapon_positive"], min_frames=100000, rounds=10, step=1,
                            hard_cap=2)
    assert pipeline.videos_by_category(ctx)["cctv_weapon_positive"] == 2     # 4 were available; cap reached
    assert result["videos"]["cctv_weapon_positive"] == 2
