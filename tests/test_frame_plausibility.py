"""Metadata checks that keep product reviews and 'Top Gun' out of the weapon categories."""

from video_agent.discovery.query_planner import check_category

def test_product_review_is_not_cctv_footage():
    title = "eufyCAM S3 PRO Saved Us from an Armed Intruder"
    desc = "Security camera unboxing and review"
    assert check_category("cctv_weapon_positive", f"{title} {desc}", title).verdict == "mismatch"


def test_top_gun_is_not_a_weapon_movie():
    text = "Top Gun (1/8) Movie CLIP - Watch the Birdie (1986) HD"
    assert check_category("auxiliary_movie", text, text).verdict != "match"


# --- CCTV scene gate and the whole-scene gun-box rule ---------------------------


def test_camera_probability_is_the_mass_on_the_camera_prompts():
    import numpy as np

    from video_agent.screening.scene import camera_probability

    sims = np.array([[0.30, 0.10, 0.05, 0.05], [0.05, 0.05, 0.30, 0.10]])
    p = camera_probability(sims, 2)
    assert p[0] > 0.9 and p[1] < 0.1


def _cctv_frame(ctx, dets, category="cctv_weapon_positive", camera_prob=None, vid="item_one"):
    import numpy as np
    from conftest import textured
    from test_dedup import build_dataset

    ids = build_dataset(ctx.repo, ctx.layout, {0: textured(77 + len(vid))}, vid=vid, category=category)
    ctx.repo.add_screening(ids[0], "yolo", "v1", dets)
    if camera_prob is not None:
        ctx.repo.add_scene_score(ids[0], "clip", camera_prob)
    return ids[0]


def _status(ctx, fid):
    r = ctx.repo.fetchall("SELECT relevance_status, relevance_reason FROM frames WHERE frame_id = ?", (fid,))[0]
    return r["relevance_status"], r["relevance_reason"]


def test_whole_scene_gun_box_with_no_person_is_set_aside_in_cctv(ctx_factory):
    from video_agent import pipeline

    ctx = ctx_factory(screening={"enabled": True, "require_weapon_object_in_weapon_categories": True})
    big = [{"class": "gun", "confidence": 0.8, "box": [0, 0, 600, 340]}]
    fid = _cctv_frame(ctx, big)
    pipeline.relevance(ctx, force=True)
    status, reason = _status(ctx, fid)
    assert status == "not_relevant" and "whole scene" in reason


def test_small_gun_or_a_person_keeps_the_cctv_frame(ctx_factory):
    from video_agent import pipeline

    ctx = ctx_factory(screening={"enabled": True, "require_weapon_object_in_weapon_categories": True})
    small = _cctv_frame(ctx, [{"class": "gun", "confidence": 0.8, "box": [100, 100, 140, 130]}])
    pipeline.relevance(ctx, force=True)
    assert _status(ctx, small)[0] == "relevant"


def test_frame_that_does_not_look_like_camera_footage_is_set_aside_in_cctv_only(ctx_factory):
    from video_agent import pipeline

    ctx = ctx_factory(screening={"enabled": True, "scene_gate_enabled": True, "scene_gate_threshold": 0.5,
                                 "keep_only_frames_with_person": True})
    person = [{"class": "person", "confidence": 0.9, "box": [10, 10, 200, 300]}]
    studio = _cctv_frame(ctx, person, category="cctv_hard_negative", camera_prob=0.1)
    pipeline.relevance(ctx, force=True)
    status, reason = _status(ctx, studio)
    assert status == "not_relevant" and "camera footage" in reason
    # the same score on an ordinary-video frame is not used
    ordinary = _cctv_frame(ctx, person, category="ordinary_weapon_positive", camera_prob=0.1, vid="other_video")
    pipeline.relevance(ctx, force=True)
    assert _status(ctx, ordinary)[0] == "relevant"


def test_scene_gate_stage_scores_cctv_frames_once(ctx_factory):
    from video_agent import pipeline

    class FakeGate:
        name = "fake"
        calls = 0

        def score(self, paths):
            FakeGate.calls += 1
            return [0.9 for _ in paths]

    ctx = ctx_factory(screening={"enabled": True, "scene_gate_enabled": True})
    _cctv_frame(ctx, [])
    assert pipeline.scene_gate(ctx, gate=FakeGate())["scored"] == 1
    assert pipeline.scene_gate(ctx, gate=FakeGate())["scored"] == 0          # not scored twice


def test_cctv_weapon_title_rule_wants_the_weapon_in_the_title_not_only_in_tags():
    from video_agent.discovery.query_planner import check_category, strong_text

    title = "CCTV footage shows two men entering a shop"
    desc = "Police released footage. Tags: gun, firearm, robbery"
    lead = f"{title} {desc.partition('Tags:')[0][:120]}"
    bare = check_category("cctv_weapon_positive", f"{title} {desc}", strong_text(title, desc))
    assert bare.verdict == "match"                                   # the old rule accepted it
    strict = check_category("cctv_weapon_positive", f"{title} {desc}", strong_text(title, desc), lead)
    assert strict.verdict == "partial"
    named = "CCTV footage shows gunman entering shop"
    ok = check_category("cctv_weapon_positive", named, named, named)
    assert ok.verdict == "match"


def test_cctv_as_a_studio_or_broadcaster_name_is_not_camera_footage():
    from video_agent.discovery.query_planner import check_category, strong_text

    for title, desc in (
        ("Media Tools for Youth Program - Interview", "Students visit the CCTV studio to learn media production"),
        ("CCTV News: weather report", "China Central Television"),
    ):
        text = f"{title} {desc}"
        lead = f"{title} {desc}"
        assert check_category("cctv_hard_negative", text, strong_text(title, desc), lead).verdict != "match"
    real = "Another CCTV footage shows a man carrying an umbrella"
    assert check_category("cctv_hard_negative", real, real, real).verdict == "match"


def test_knife_or_stabbing_titles_do_not_count_as_a_firearm_for_cctv_positives():
    from video_agent.discovery.query_planner import check_category, strong_text

    title, desc = "CCTV shows student before fatal stabbing", ""
    verdict = check_category("cctv_weapon_positive", title, strong_text(title, desc), title).verdict
    assert verdict == "partial"
    gun = "CCTV shows gunman before fatal shooting"
    assert check_category("cctv_weapon_positive", gun, gun, gun).verdict == "match"


def test_hard_negatives_must_name_a_camera_in_the_title_and_not_be_a_product_video():
    from video_agent.discovery.query_planner import check_category, strong_text

    def verdict(title, desc=""):
        return check_category("cctv_hard_negative", f"{title} {desc}", strong_text(title, desc), title).verdict

    assert verdict("Another CCTV footage shows a man carrying an umbrella") == "match"
    assert verdict("Security camera footage of customers walking through a store") == "match"   # no object needed
    assert verdict("What's Inside a Fake Security Camera?") == "mismatch"           # product teardown
    assert verdict("3 Ways to View Your Security Camera Footage") == "mismatch"      # explainer
    assert verdict("A man carrying an umbrella on a rainy street") != "match"        # no camera named

