"""Free-text dataset queries: the category, the metadata check, the pipeline rules and the web form."""

from __future__ import annotations

import json

import pytest

from video_agent import models as m
from video_agent import pipeline
from video_agent.config import Config
from video_agent.dataset.organizer import DatasetLayout
from video_agent.db.repository import Repository
from video_agent.discovery.base import ok_result
from video_agent.discovery.pixabay import PixabayAdapter
from video_agent.discovery.query_planner import (check_category, clean_query, lucene_variants, short_queries,
                                                 topic_terms)
from video_agent.evaluation.metrics import NE, category_metrics
from video_agent.ranking.ranker import score_candidate

from conftest import make_clip, needs_ffmpeg
from test_webapp import wait_done, web  # noqa: F401 - the fixture is used by name

TOPIC = m.topic_category("forklift accident warehouse")
WEIGHTS = {"relevance": 0.25, "concepts": 0.3, "category_fit": 0.1, "duration": 0.1, "resolution": 0.05,
           "license": 0.1, "diversity": 0.1}


def test_a_topic_title_gives_a_stable_category_with_its_own_folder(tmp_path):
    assert TOPIC == "topic_forklift_accident_warehouse" and m.is_topic(TOPIC) and m.is_category(TOPIC)
    assert m.topic_category("  Forklift   Accident warehouse ") == TOPIC
    assert m.category_info(TOPIC) == ("topic/forklift_accident_warehouse", "ordinary_video")
    assert DatasetLayout(tmp_path).video_dir(TOPIC) == tmp_path / "videos" / "topic" / "forklift_accident_warehouse"
    # Other scripts and long titles stay distinct, and the id is always a safe folder name.
    others = [m.topic_category(t) for t in ("রান্নাঘরে আগুন", "রাস্তায় বন্যা", "x" * 80, "x" * 81, "../..")]
    assert len(set(others)) == 5 and all(m.is_topic(c) for c in others)
    for bad in ("topic_", "topic_../x", "weapons", ""):
        assert not m.is_category(bad)
    with pytest.raises(ValueError):
        m.topic_category("   ")
    with pytest.raises(KeyError):
        m.category_info("nonsense")


def test_request_wording_is_removed_but_the_subject_is_not():
    assert clean_query("I want a dataset of forklift accidents") == "forklift accidents"
    assert clean_query("find me cats playing") == "cats playing"
    assert clean_query("fire in kitchen dataset") == "fire in kitchen"
    for subject in ("show jumping horses", "build a brick wall", "get ready routine", "video game speedrun"):
        assert clean_query(subject) == subject
    assert clean_query("dataset") == "dataset"
    assert topic_terms("videos of a forklift accident in the warehouse") == ["forklift", "accident", "warehouse"]


def test_the_metadata_check_uses_the_words_of_the_query():
    def verdict(query, title, description=""):
        text = f"{title} {description}"
        return check_category(m.topic_category(query), text, text, query=query).verdict

    query = "forklift accident warehouse"
    assert verdict(query, "Forklifts accidents caught on camera in a warehouse") == "match"
    assert verdict(query, "Warehouse forklift training") == "match"               # 2 of 3 words
    assert verdict(query, "Forklift for sale") == "partial"
    assert verdict(query, "Cute puppies") == "mismatch"
    assert verdict(query, "Forklift accident warehouse gameplay") == "mismatch"   # a game, not asked for
    assert verdict("forklift simulator gameplay", "Forklift simulator gameplay") == "match"
    assert verdict("beach crowd", "Nude beach crowd") == "mismatch"
    assert verdict("people riding bikes", "A person rides a bike; people ride") == "match"
    assert verdict("রান্নাঘরে আগুন", "রান্নাঘরে আগুন লেগেছে") == "match"
    # No weapon synonyms: a basketball query stays about basketball.
    assert lucene_variants("basketball shooting practice", m.topic_category("b"))[0] == \
        "basketball AND shooting AND practice"
    assert short_queries("forklift accident warehouse", category=TOPIC) == ["forklift accident"]


def test_ranking_keeps_a_topic_result_in_its_topic_even_when_it_names_a_toy_gun():
    category = m.topic_category("nerf battle")
    cand = {"title": "Epic nerf gun battle", "description": "", "license_normalized": "cc_by", "duration_seconds": 60}
    score, breakdown, best = score_candidate(cand, [{"query": "nerf battle", "category": category}],
                                             weights=WEIGHTS, ideal_duration=(10, 600))
    assert best == category and breakdown["category_match"] == "match" and score > 0.5


class _Fake:
    search_method = "api"

    def __init__(self, serves_topics=None):
        self.seen = []
        if serves_topics is not None:
            self.categories, self.serves_topics = ("ordinary_hard_negative",), serves_topics

    def search(self, query, category, limit):
        self.seen.append((category, query))
        return ok_result([])


def test_topics_are_searched_and_stock_footage_serves_them(repo, layout):
    assert PixabayAdapter.serves_topics is True
    cfg = Config.model_validate({"storage": {"root": str(layout.root)}, "queries": {TOPIC: ["forklift accident"]},
                                 "search": {"skip_low_yield_queries": False}})
    adapters = {"pixabay": _Fake(True), "youtube": _Fake(), "other": _Fake(False)}
    pipeline.discover(pipeline.Context(cfg, layout, repo, {}), adapters=adapters)
    assert adapters["pixabay"].seen == adapters["youtube"].seen == [(TOPIC, "forklift accident")]
    assert adapters["other"].seen == []


def test_topic_form_builds_a_config_without_the_weapon_detector(web):  # noqa: F811
    server, _call, _data = web
    name, cfg = server.app.build_config({
        "name": "forklifts", "platforms": ["internet_archive"], "yolo": True, "require_person": True,
        "strict_weapon": True, "categories": {},
        "topics": [{"name": "", "queries": "I want a dataset of forklift accidents\nforklift crash", "videos": 4},
                   {"name": "kitchen fire", "queries": "", "videos": 2},
                   {"name": "", "queries": "  ", "videos": 5}]})
    first, second = "topic_forklift_accidents", "topic_kitchen_fire"
    assert cfg["queries"] == {first: ["forklift accidents", "forklift crash"], second: ["kitchen fire"]}
    assert cfg["acquisition"]["max_videos_per_category"] == {first: 4, second: 2}
    assert cfg["_topics"] == {first: "forklift accidents", second: "kitchen fire"}
    scr = cfg["screening"]
    assert scr["enabled"] is False and scr["model_path"] is None and scr["keep_only_frames_with_person"] is False
    assert cfg["acquisition"]["backends"]["ytdlp"] is False          # a topic never unlocks a backend
    Config.model_validate({k: v for k, v in cfg.items() if not k.startswith("_")})


def test_topic_form_is_validated(web):  # noqa: F811
    server, call, _data = web
    base = {"name": "t", "platforms": ["bilibili"], "categories": {}}
    for topics in ([], [{"queries": ""}], "forklifts", [{"queries": "a b", "videos": 0}],
                   [{"queries": "q" * 301}], [{"queries": "cats"}, {"name": "Cats", "queries": "kittens"}],
                   [{"queries": "cats"}] * 21):
        status, body, _ = call("/api/run", {**base, "topics": topics})
        assert status == 400 and json.loads(body)["error"], topics
    assert json.loads(call("/api/status")[1])["dataset"] is None


def test_a_video_list_or_file_can_be_filed_under_a_topic(web):  # noqa: F811
    server, _call, _data = web
    _n, cfg = server.app.build_config({
        "name": "listed", "platforms": [], "categories": {}, "topics": [{"name": "kitchen fire", "queries": ""}],
        "curated": {"category": "topic:0", "text": "dQw4w9WgXcQ"}})
    assert cfg["_curated"]["category"] == "topic_kitchen_fire" and cfg["queries"] == {"topic_kitchen_fire": []}
    _n, cfg = server.app.build_config({"name": "mine", "category": "topic:0",
                                       "topics": [{"queries": "kitchen fire"}]}, for_import=True)
    assert cfg["_import_category"] == "topic_kitchen_fire" and cfg["screening"]["enabled"] is False
    with pytest.raises(ValueError, match="category"):
        server.app.build_config({"name": "x", "category": "topic:3", "topics": []}, for_import=True)


def test_topic_and_weapon_searches_are_not_mixed_in_one_dataset(web):  # noqa: F811
    server, _call, data = web
    layout = DatasetLayout(data / "old")
    layout.create()
    repo = Repository(layout.db_path)
    repo.upsert_candidate({"platform": "youtube", "platform_video_id": "aaaaaaaaaaa", "url": "u"},
                          query="forklift", category="topic_forklift", search_method="api")
    repo.close()
    form = {"name": "old", "platforms": ["youtube"], "categories": {}, "topics": [{"queries": "kitchen fire"}]}
    # A topic from an earlier run that is not asked for now downloads nothing more.
    _n, cfg = server.app.build_config(form)
    assert cfg["acquisition"]["max_videos_per_category"]["topic_forklift"] == 0
    weapon = {"cctv_weapon_positive": {"enabled": True, "videos": 5, "queries": "cctv rifle"}}
    with pytest.raises(ValueError, match="new dataset name"):
        server.app.build_config({"name": "old", "platforms": ["youtube"], "categories": weapon})


@needs_ffmpeg
def test_a_topic_file_runs_the_whole_pipeline_and_is_reported_under_its_title(web, tmp_path):  # noqa: F811
    _server, call, data = web
    # Topics use the ordinary-footage quality rules, which need at least 240 lines.
    clip = make_clip(tmp_path / "shapes.mp4", "testsrc2=size=640x360:rate=30:duration=8")
    status, body, _ = call("/api/import", {
        "name": "topicrun", "category": "topic:0", "topics": [{"name": "Moving shapes", "queries": ""}],
        "path": str(clip), "reviewer": "Tester", "declaration": "Generated locally with ffmpeg",
        "yolo": True, "require_person": True})
    assert status == 200, body
    state = wait_done(call)
    assert state["error"] is None and state["stage"] == "Finished", state["log"][-3:]
    summary = json.loads(call("/api/dataset/topicrun/summary")[1])
    category = "topic_moving_shapes"
    assert summary["topics"] == {category: "Moving shapes"}
    assert summary["counts"]["frames"] == 8 and summary["counts"]["kept"] >= 1
    assert summary["counts"]["removed_irrelevant"] == 0
    result = summary["evaluation"]["category_results"][category]
    assert result["detector_confirmed_frames"] == NE and result["usable_frames_screened"] == 0
    frames = json.loads(call(f"/api/dataset/topicrun/frames?which=kept&category={category}")[1])
    assert frames["total"] == summary["counts"]["kept"] and frames["frames"][0]["detections"] is None
    assert call(frames["frames"][0]["url"])[0] == 200
    root = data / "topicrun"
    assert (root / "final_dataset" / category / "images").is_dir() and (root / "frames" / "topic").is_dir()
    assert call("/api/dataset/topicrun/download")[0] == 200


def test_screening_skips_topic_frames(repo, layout):
    from conftest import textured
    from test_dedup import build_dataset

    ids = build_dataset(repo, layout, {0: textured(1)})
    with repo.tx():
        repo.conn.execute("UPDATE candidates SET primary_category = ?", (TOPIC,))

    class Detector:
        name, version = "fake", "1"

        def screen(self, paths):
            raise AssertionError("a topic frame was sent to the weapon detector")

    ctx = pipeline.Context(Config.model_validate({
        "storage": {"root": str(layout.root)}, "screening": {"keep_only_frames_with_person": True}}),
        layout, repo, {})
    assert pipeline.screen(ctx, screener=Detector())["screened"] == 0
    assert pipeline.relevance(ctx)["not_relevant"] == 0
    assert repo.fetchone("SELECT relevance_status FROM frames WHERE frame_id = ?", (ids[0],))[0] == "not_evaluated"
    assert category_metrics(repo, None)[TOPIC]["detector_confirmed_frames"] == NE
