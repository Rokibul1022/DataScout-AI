"""Scene relevance, dataset packaging, and the local web app."""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from video_agent import models as m
from video_agent import pipeline
from video_agent.config import Config
from video_agent.dataset import exporter
from video_agent.dataset.organizer import DatasetLayout
from video_agent.dataset.package import build_zip
from video_agent.db.repository import Repository
from video_agent.dedup.engine import run_dedup
from video_agent.evaluation.metrics import NE, evaluate_all
from video_agent.webapp import serve

from conftest import textured
from test_dedup import build_dataset

PERSON = [{"class": "person", "confidence": 0.9, "box": [10, 10, 200, 300]}]
CHAIR = [{"class": "chair", "confidence": 0.8, "box": [5, 5, 50, 50]}]
KNIFE = [{"class": "knife", "confidence": 0.5, "box": [5, 5, 50, 50]}]


def screened_dataset(repo, layout):
    ids = build_dataset(repo, layout, {i * 10_000: textured(700 + i) for i in range(5)})
    for fid, dets in zip(ids, (PERSON, CHAIR, [], KNIFE)):       # the fifth frame is never screened
        repo.add_screening(fid, "yolo", "v1", dets)
    return ids


def ctx_for(repo, layout, **screening):
    cfg = Config.model_validate({"storage": {"root": str(layout.root)}, "screening": screening})
    return pipeline.Context(cfg, layout, repo, {})


# --- scene relevance ------------------------------------------------------


def test_relevance_is_off_by_default(repo, layout):
    ids = screened_dataset(repo, layout)
    assert pipeline.relevance(ctx_for(repo, layout)) == {"skipped_disabled": 1}
    assert {r[0] for r in repo.fetchall("SELECT relevance_status FROM frames")} == {"not_evaluated"}
    assert evaluate_all(repo, layout)["relevance"]["status"] == NE and len(ids) == 5


def test_relevance_keeps_person_frames_and_sets_others_aside_without_deleting(repo, layout):
    ids = screened_dataset(repo, layout)
    files_before = sorted(p.name for p in layout.frames.rglob("*") if p.is_file())
    stats = pipeline.relevance(ctx_for(repo, layout, keep_only_frames_with_person=True))
    assert stats == {"relevant": 2, "not_relevant": 2, "not_evaluated": 1}
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    rows = {r["frame_id"]: r for r in repo.fetchall("SELECT * FROM frames")}
    assert [rows[i]["relevance_status"] for i in ids] == ["relevant", "not_relevant", "not_relevant", "relevant",
                                                          "not_evaluated"]
    # Person and knife frames are selected; an unscreened frame is not thrown out on no evidence.
    assert [rows[i]["in_primary_selection"] for i in ids] == [1, 0, 0, 1, 1]
    assert "no person detected" in rows[ids[1]]["relevance_reason"]
    assert sorted(p.name for p in layout.frames.rglob("*") if p.is_file()) == files_before   # nothing deleted
    # Relevance is not a label: nothing was verified and nothing became a negative.
    assert {rows[i]["verification_status"] for i in ids} == {m.UNREVIEWED}
    ev = evaluate_all(repo, layout)["relevance"]
    assert ev["frames_set_aside"] == 2 and ev["set_aside_rate"]["value"] == 0.5
    exporter.export_all(repo, layout)
    lines = [json.loads(x) for x in (layout.annotations / "frame_manifest.jsonl").read_text().splitlines()]
    assert {x["relevance_status"] for x in lines} == {"relevant", "not_relevant", "not_evaluated"}


# --- packaging ------------------------------------------------------------


def test_zip_contains_only_selected_frames_and_says_they_are_unlabeled(repo, layout, tmp_path):
    ids = screened_dataset(repo, layout)
    pipeline.relevance(ctx_for(repo, layout, keep_only_frames_with_person=True))
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    exporter.export_all(repo, layout)
    (layout.evidence / "private_letter.json").write_text("{}", encoding="utf-8")
    stats = build_zip(repo, layout, tmp_path / "out" / "d.zip", "demo")
    assert stats["frames"] == 3 and stats["missing_frames"] == 0 and stats["verified_frames"] == 0
    with zipfile.ZipFile(tmp_path / "out" / "d.zip") as zf:
        names = zf.namelist()
        images = [n for n in names if n.startswith("frames/")]
        assert len(images) == 3 and all(ids[1] not in n and ids[2] not in n for n in images)
        assert not any(n.startswith("videos/") or "evidence" in n for n in names)
        manifest = [json.loads(x) for x in zf.read("annotations/frame_manifest.jsonl").decode().splitlines()]
        assert {x["frame_id"] for x in manifest} == {ids[0], ids[3], ids[4]}
        notice = zf.read("DATASET_README.txt").decode()
        assert "NOT labeled" in notice and "0 of 3" in notice
        assert zf.testzip() is None


# --- web app --------------------------------------------------------------


@pytest.fixture
def web(tmp_path):
    # A copy of the default config with Bilibili's yt-dlp search off, so no test reaches the network.
    import shutil
    import yaml as _yaml

    conf = tmp_path / "conf"
    conf.mkdir()
    for fname in Path("config").glob("*.yaml"):
        shutil.copy(fname, conf / fname.name)
    data = _yaml.safe_load((conf / "default.yaml").read_text(encoding="utf-8"))
    data.setdefault("search", {})["bilibili_ytdlp_search"] = False
    (conf / "default.yaml").write_text(_yaml.safe_dump(data), encoding="utf-8")
    server = serve(0, data_base=tmp_path / "data", default_config=conf / "default.yaml",
                   env_file=tmp_path / "no.env")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def call(path, body=None, headers=None):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as res:
                return res.status, res.read(), res.headers
        except urllib.error.HTTPError as err:
            return err.code, err.read(), err.headers

    yield server, call, tmp_path / "data"
    server.shutdown()
    server.server_close()


def make_web_dataset(data: Path, name: str = "demo") -> list[str]:
    layout = DatasetLayout(data / name)
    layout.create()
    repo = Repository(layout.db_path)
    ids = screened_dataset(repo, layout)
    pipeline.relevance(ctx_for(repo, layout, keep_only_frames_with_person=True))
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    exporter.export_all(repo, layout)
    repo.close()
    return ids


def test_page_and_defaults(web):
    _server, call, _data = web
    status, body, headers = call("/")
    assert status == 200 and b"Video Dataset Agent" in body and "text/html" in headers["Content-Type"]
    status, body, _ = call("/api/defaults")
    d = json.loads(body)
    assert status == 200 and len(d["platforms"]) == 7 and "cctv_weapon_positive" in d["categories"]
    by = {p["name"]: p for p in d["platforms"]}
    assert by["bilibili"]["ready"] is False and by["internet_archive"]["ready"] is True   # its search is refused (412)
    assert by["vimeo"]["default_on"] is False and by["youtube"]["default_on"] is True    # Vimeo gives no downloads
    assert "pending review" in by["youtube"]["note"]
    assert call("/api/nothing")[0] == 404


def test_dataset_views_and_download(web):
    _server, call, data = web
    ids = make_web_dataset(data)
    assert json.loads(call("/api/defaults")[1])["datasets"] == ["demo"]
    summary = json.loads(call("/api/dataset/demo/summary")[1])
    assert summary["exists"] and summary["counts"]["frames"] == 5 and summary["counts"]["kept"] == 3
    assert summary["counts"]["removed_irrelevant"] == 2 and summary["counts"]["verified"] == 0
    kept = json.loads(call("/api/dataset/demo/frames?which=kept")[1])
    removed = json.loads(call("/api/dataset/demo/frames?which=removed")[1])
    assert kept["total"] == 3 and removed["total"] == 2
    assert {f["frame_id"] for f in removed["frames"]} == {ids[1], ids[2]}
    assert all(f["reason"].startswith("Not relevant") for f in removed["frames"])
    assert kept["frames"][0]["summary"]["persons"] == 1 and kept["frames"][0]["detections"][0]["class"] == "person"
    status, image, headers = call(kept["frames"][0]["url"])
    assert status == 200 and headers["Content-Type"] == "image/png" and image[:4] == b"\x89PNG"
    assert len(json.loads(call("/api/dataset/demo/candidates")[1])) == 1
    status, blob, headers = call("/api/dataset/demo/download")
    assert status == 200 and headers["Content-Type"] == "application/zip" and "demo.zip" in headers["Content-Disposition"]
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        assert len([n for n in zf.namelist() if n.startswith("frames/")]) == 3


def test_paths_outside_the_frames_folder_are_refused(web):
    _server, call, data = web
    make_web_dataset(data)
    for path in ("/img/demo/database/dataset_manifest.sqlite", "/img/demo/../demo/database/dataset_manifest.sqlite",
                 "/img/demo/frames/%2e%2e/database/dataset_manifest.sqlite", "/img/demo/annotations/frame_manifest.jsonl",
                 "/img/..%2f..%2fwindows/win.ini", "/img/demo/frames/nope.jpg"):
        assert call(path)[0] in (400, 404), path
    assert call("/api/dataset/..%2f..%2fetc/summary")[0] == 400
    assert json.loads(call("/api/dataset/unknown_name/summary")[1]) == {"exists": False}
    assert call("/api/dataset/unknown_name/download")[0] == 404


def cats(**spec):
    base = {"cctv_weapon_positive": {"enabled": True, "videos": 5, "queries": "person holding rifle"}}
    base["cctv_weapon_positive"].update(spec)
    return base


def test_run_requests_are_validated_and_same_origin_only(web):
    _server, call, _data = web
    good = {"name": "x", "categories": cats(), "platforms": ["bilibili"]}
    for bad in ({**good, "name": "../evil"}, {**good, "name": ""}, {**good, "categories": cats(queries="  \n ")},
                {**good, "categories": cats(enabled=False)}, {**good, "categories": {}}, {**good, "categories": "x"},
                {**good, "categories": cats(videos=0)}, {**good, "categories": cats(videos=99)},
                {**good, "categories": cats(videos="many")}, {**good, "platforms": []},
                {**good, "platforms": ["dailymotion"]}, {**good, "categories": cats(queries="\n".join(["q"] * 301))},
                {**good, "categories": {"weapons": {"enabled": True, "videos": 5, "queries": "a"}}}):
        status, body, _ = call("/api/run", bad)
        assert status == 400 and json.loads(body)["error"], bad
    status, _, _ = call("/api/run", good, {"Origin": "http://evil.example"})
    assert status == 403
    assert json.loads(call("/api/status")[1])["dataset"] is None      # nothing was started


def test_ytdlp_needs_a_name_and_an_accepted_risk_and_records_the_authorization(web):
    server, _call, _data = web
    base = {"name": "yt", "platforms": ["youtube"], "categories": cats(), "allow_ytdlp": True}
    with pytest.raises(ValueError, match="your name"):
        server.app.build_config({**base, "accept_terms_risk": True})
    with pytest.raises(ValueError, match="terms risk"):
        server.app.build_config({**base, "operator_name": "Op"})
    _name, cfg = server.app.build_config({**base, "operator_name": "Op", "accept_terms_risk": True,
                                          "keep_videos": False})
    assert cfg["acquisition"]["backends"]["ytdlp"] is True and cfg["acquisition"]["retain_source_videos"] is False
    auth = cfg["_operator_authorization"]
    assert auth["platform"] == "youtube" and auth["method"] == "ytdlp" and auth["reviewer"] == "Op"
    assert "private research" in auth["statement"] and "terms of service" in auth["statement"]
    # Without the box ticked, nothing is enabled and no authorization is created.
    _n, plain = server.app.build_config({"name": "plain", "platforms": ["youtube"], "categories": cats()})
    assert plain["acquisition"]["backends"]["ytdlp"] is False and "_operator_authorization" not in plain


def test_a_video_list_alone_is_enough_to_start_a_run(web):
    server, _call, _data = web
    listed = {"category": "cctv_weapon_positive", "text": "dQw4w9WgXcQ\nhttps://youtu.be/abcdefghijk\n"}
    name, cfg = server.app.build_config({"name": "listonly", "platforms": [], "categories": {},
                                         "curated": listed})
    assert cfg["_curated"]["category"] == "cctv_weapon_positive"
    assert cfg["acquisition"]["max_videos_per_category"] == {"cctv_weapon_positive": 2, "ambiguous_toy_weapon": 3}
    with pytest.raises(ValueError, match="category"):
        server.app.build_config({"name": "x", "platforms": [], "categories": {},
                                 "curated": {"category": "nope", "text": "dQw4w9WgXcQ"}})


def write_training_run(data, rows, log=""):
    run = data / "_gdd" / "runs" / "gdd-yolov8s"
    run.mkdir(parents=True)
    header = ("                  epoch,                  time,         train/box_loss,         train/cls_loss,"
              "         train/dfl_loss,   metrics/precision(B),      metrics/recall(B),       metrics/mAP50(B),"
              "    metrics/mAP50-95(B),           val/box_loss,           val/cls_loss,           val/dfl_loss\n")
    lines = [f"{i + 1}, {100 * (i + 1)}, {tb}, {tc}, 1.0, {p}, {r}, {m50}, {m95}, {vb}, {vc}, 1.0\n"
             for i, (p, r, m50, m95, tb, tc, vb, vc) in enumerate(rows)]
    (run / "results.csv").write_text(header + "".join(lines), encoding="utf-8")
    (data / "_gdd" / "runs" / "train_resume_stdout.log").write_text(log, encoding="utf-8")


def test_training_progress_says_whether_it_is_learning(web):
    server, call, data = web
    assert json.loads(call("/api/training")[1]) == {"exists": False}
    rows = [(0.6, 0.5, 0.60, 0.40, 1.5, 2.0, 1.4, 1.9), (0.7, 0.6, 0.70, 0.50, 1.3, 1.6, 1.3, 1.6),
            (0.75, 0.7, 0.78, 0.56, 1.1, 1.3, 1.2, 1.4), (0.8, 0.72, 0.80, 0.60, 1.0, 1.1, 1.1, 1.3)]
    write_training_run(data, rows)
    t = json.loads(call("/api/training")[1])
    assert t["exists"] and t["state"] == "running" and len(t["epochs"]) == 4
    assert t["best_epoch"] == 4 and t["epochs_since_best"] == 0
    assert t["verdict"].startswith("Learning") and "0.4" in t["verdict"]
    assert t["epochs"][-1]["score"] == pytest.approx(0.1 * 0.80 + 0.9 * 0.60)
    assert "val split" in t["note"] and "held-out test" in t["note"]
    # The page itself carries the panel.
    page = call("/")[1]
    assert b"Detector training" in page and b"/api/training" in page


def test_training_progress_reports_a_plateau_and_a_finished_run(web):
    server, call, data = web
    best = (0.8, 0.72, 0.80, 0.62, 1.0, 1.1, 1.1, 1.3)
    worse = (0.79, 0.71, 0.79, 0.60, 0.9, 1.0, 1.15, 1.35)
    write_training_run(data, [(0.6, 0.5, 0.6, 0.4, 1.5, 2.0, 1.4, 1.9), best, worse, worse, worse, worse, worse],
                       log="EARLY_STOP no improvement for 5 epochs (best was epoch 2 of 7)\nBEST_WEIGHTS D:/x/best.pt\n")
    t = json.loads(call("/api/training")[1])
    assert t["state"] == "finished" and t["best_epoch"] == 2 and t["epochs_since_best"] == 5
    assert t["verdict"].startswith("Flattening") and "5 epochs ago" in t["verdict"]
    assert t["stop_reason"].startswith("EARLY_STOP")


def test_the_form_values_become_per_category_limits(web):
    server, _call, _data = web
    name, cfg = server.app.build_config({
        "name": "limits", "platforms": ["youtube", "internet_archive"], "min_frames": 50, "yolo": True,
        "strict_weapon": True, "loose_match": True, "vimeo_cc_only": True,
        "categories": {
            "cctv_weapon_positive": {"enabled": True, "videos": 5, "queries": "CCTV person carrying rifle"},
            "auxiliary_movie": {"enabled": True, "videos": "3", "queries": "Movie scene person carrying shotgun"},
            "cctv_hard_negative": {"enabled": False, "videos": 5, "queries": "ignored"}}})
    assert name == "limits"
    acq = cfg["acquisition"]
    assert acq["max_videos_per_category"] == {"cctv_weapon_positive": 5, "auxiliary_movie": 3, "ambiguous_toy_weapon": 3}
    assert acq["min_usable_frames_per_category"] == 50 and acq["allow_partial_category_match"] is True
    assert set(cfg["queries"]) == {"cctv_weapon_positive", "auxiliary_movie"}
    assert cfg["search"]["vimeo_license_filter"] == "CC"
    assert cfg["platforms"]["vimeo"]["enabled"] is False and cfg["platforms"]["youtube"]["enabled"] is True
    scr = cfg["screening"]
    assert scr["require_weapon_object_in_weapon_categories"] is True and scr["keep_only_frames_with_person"] is True
    assert scr["model_path"].endswith("best.pt") and scr["confidence"] == 0.5     # the fine-tuned detector
    assert scr["second_opinion_model_path"].endswith("yolov8s-oiv7.pt")
    assert scr["benchmark_report"].endswith("benchmark_finetuned_test_conf50.json")
    from video_agent.config import Config

    Config.model_validate(cfg)                                          # the generated config is valid


def wait_done(call, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = json.loads(call("/api/status")[1])
        if not state["running"] and state["finished"]:
            return state
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_import_needs_a_real_file_a_name_and_a_statement(web, tmp_path):
    _server, call, _data = web
    real = tmp_path / "clip.mp4"
    real.write_bytes(b"x" * 10)
    base = {"name": "mine", "category": "cctv_weapon_positive", "path": str(real), "reviewer": "Tester",
            "declaration": "I recorded this myself"}
    for bad in ({**base, "path": str(tmp_path / "missing.mp4")}, {**base, "reviewer": " "},
                {**base, "declaration": "ok"}, {**base, "category": "x"}, {**base, "name": "a/b"}):
        assert call("/api/import", bad)[0] == 400, bad
    assert json.loads(call("/api/status")[1])["dataset"] is None


def test_import_of_own_file_runs_the_whole_pipeline(web, corpus):
    _server, call, data = web
    status, body, _ = call("/api/import", {
        "name": "mine", "category": "cctv_weapon_positive", "path": str(corpus["moving"]), "reviewer": "Tester",
        "declaration": "Generated locally with ffmpeg for testing", "yolo": False, "require_person": False})
    assert status == 200, body
    state = wait_done(call)
    assert state["error"] is None and state["stage"] == "Finished", state["log"][-3:]
    summary = json.loads(call("/api/dataset/mine/summary")[1])
    assert summary["counts"]["videos"] == 1 and summary["counts"]["frames"] == 8 and summary["counts"]["kept"] >= 1
    assert summary["evaluation"]["provenance"]["provenance_completeness"]["value"] == 1.0
    assert summary["evaluation"]["provenance"]["usage_restrictions"] == {"private_research_only": 8}
    conn = Repository(DatasetLayout(data / "mine").db_path)
    ev = conn.fetchone("SELECT * FROM permission_evidence")
    assert ev["evidence_type"] == "own_content" and ev["created_by"] == "Tester"
    assert "ffmpeg" in ev["detail"]
    conn.close()
    with zipfile.ZipFile(io.BytesIO(call("/api/dataset/mine/download")[1])) as zf:
        assert len([n for n in zf.namelist() if n.startswith("frames/")]) == summary["counts"]["kept"]


def test_a_run_completes_and_reports_unsupported_platforms(web):
    server, call, data = web
    status, body, _ = call("/api/run", {"name": "run-1", "categories": cats(), "platforms": ["bilibili"],
                                        "yolo": False, "require_person": False})
    assert status == 200 and json.loads(body) == {"started": "run-1"}
    assert call("/api/run", {"name": "run-2", "categories": cats(), "platforms": ["bilibili"]})[0] in (200, 400)
    deadline = time.time() + 60
    while time.time() < deadline:
        state = json.loads(call("/api/status")[1])
        if not state["running"] and state["finished"] and state["dataset"] in ("run-1", "run-2"):
            if state["dataset"] == "run-1" or not server.app.job.running:
                break
        time.sleep(0.2)
    state = json.loads(call("/api/status")[1])
    assert state["error"] is None and state["stage"] == "Finished" and state["step"] == state["steps"] == 14
    summary = json.loads(call("/api/dataset/run-1/summary")[1])
    assert summary["exists"] and summary["counts"]["candidates"] == 0 and summary["counts"]["frames"] == 0
    assert summary["adapters"] == [{"adapter": "bilibili", "status": "unverified", "last_result": "unsupported",
                                    "detail": summary["adapters"][0]["detail"]}]
    assert summary["evaluation"]["acquisition"]["status"] == NE      # nothing found is not reported as zero
    cfg = (data / "run-1" / "run_config.yaml").read_text(encoding="utf-8")
    assert "ytdlp: false" in cfg and "ytdlp: true" not in cfg        # not enabled unless the user authorizes it
    assert "AIza" not in cfg and "_operator_authorization" not in cfg    # no secrets, no authorization stub on disk
