"""A hand-made list of YouTube links or bare video ids, as in YouTube-GDD's videolist.txt."""

from video_agent import models as m
from video_agent import pipeline
from video_agent.discovery.manual import read_url_list

STATEMENT = ("The operator authorized fetching YouTube videos with yt-dlp for private research only; "
             "frames are kept and nothing is redistributed.")


def test_bare_youtube_ids_and_comments_are_accepted(tmp_path):
    f = tmp_path / "videolist.txt"
    f.write_text(
        "# my list\n"
        "dQw4w9WgXcQ\n"
        "https://www.youtube.com/watch?v=abcdefghijk cctv_weapon_positive  # a comment\n"
        "not a url\n", encoding="utf-8")
    cands, problems = read_url_list(f)
    assert [c["platform_video_id"] for c in cands] == ["dQw4w9WgXcQ", "abcdefghijk"]
    assert cands[1]["category"] == "cctv_weapon_positive"
    assert len(problems) == 1 and "line 4" in problems[0]


def test_listed_video_matches_its_category_and_becomes_eligible_with_authorization(ctx_factory, tmp_path):
    ctx = ctx_factory()
    f = tmp_path / "videolist.txt"
    f.write_text("dQw4w9WgXcQ\n", encoding="utf-8")        # no title, no description: nothing to match on
    pipeline.record_operator_authorization(
        ctx, platform="youtube", method="ytdlp", reviewer="The Operator", statement=STATEMENT)
    assert pipeline.import_urls(ctx, f, "cctv_weapon_positive")["created"] == 1
    pipeline.rank(ctx)
    pipeline.eligibility(ctx)
    row = ctx.repo.fetchall("SELECT primary_category, category_match, state, method_permission FROM candidates")[0]
    assert row["primary_category"] == "cctv_weapon_positive"
    assert row["category_match"] == "match"
    assert row["method_permission"] == m.PERMITTED_BY_OPERATOR
    print(dict(row))
