"""Exact and near-duplicate detection, including the Hamming-distance guarantee."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from video_agent import models as m
from video_agent.dedup.benchmark import make_clustered, make_random, run_benchmark
from video_agent.dedup.embedding import DescriptorEmbedder, earlier_neighbours
from video_agent.dedup.engine import find_exact, find_perceptual, find_temporal, run_dedup
from video_agent.dedup.phash_index import PHashIndex, brute_force_pairs, pair_set, segment_layout
from video_agent.frames.quality import evaluate_frame
from video_agent.ids import frame_id

from conftest import make_candidate, textured, write_image

# --- the index ------------------------------------------------------------


@pytest.mark.parametrize("k", [0, 1, 6, 10, 20, 63])
def test_segments_cover_all_64_bits_exactly_once(k):
    layout = segment_layout(k)
    assert len(layout) == k + 1 and sum(w for _, w in layout) == 64
    covered = 0
    for shift, width in layout:
        mask = ((1 << width) - 1) << shift
        assert covered & mask == 0
        covered |= mask
    assert covered == (1 << 64) - 1


@pytest.mark.parametrize("k", [0, 2, 6, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_index_finds_exactly_the_brute_force_pairs(k, seed):
    hashes, planted = make_random(3000, k, seed)
    index = PHashIndex(hashes, k)
    a, b, d = index.all_pairs()
    ea, eb, ed = brute_force_pairs(hashes, k)
    got, expected = pair_set(a, b), pair_set(ea, eb)
    assert got == expected                       # zero missed, zero spurious
    assert len(a) == len(got)                    # each pair reported once
    assert d.max(initial=0) <= k
    for lo, hi, dist in planted:
        assert ((lo, hi) in got) == (dist <= k)
    distances = {(x, y): z for x, y, z in zip(a.tolist(), b.tolist(), d.tolist())}
    for x, y, z in zip(ea.tolist(), eb.tolist(), ed.tolist()):
        assert distances[(x, y)] == z


@pytest.mark.parametrize("k", [3, 6])
def test_index_on_clustered_data(k):
    hashes = make_clustered(2500, seed=3)
    a, b, _ = PHashIndex(hashes, k).all_pairs()
    ea, eb, _ = brute_force_pairs(hashes, k)
    assert pair_set(a, b) == pair_set(ea, eb) and len(a) == len(ea)
    assert len(a) > 1000                         # the clustered set really contains many near pairs


def test_block_size_does_not_change_the_result():
    hashes = make_clustered(1500, seed=4)
    small = pair_set(*PHashIndex(hashes, 6).all_pairs(block_elements=64)[:2])
    large = pair_set(*PHashIndex(hashes, 6).all_pairs(block_elements=10_000_000)[:2])
    assert small == large and small


def test_incremental_query_equals_all_pairs():
    hashes, _ = make_random(2000, 6, 5)
    old, new = hashes[:1500], hashes[1500:]
    q, hit, d = PHashIndex(old, 6).query(new)
    got = {(int(h), 1500 + int(i)) for i, h in zip(q, hit)}
    ea, eb, _ = brute_force_pairs(hashes, 6)
    expected = {(x, y) for x, y in pair_set(ea, eb) if x < 1500 <= y}
    assert got == expected and len(q) == len(got) and d.max(initial=0) <= 6


def test_smaller_k_is_answered_and_larger_k_is_refused():
    hashes, _ = make_random(1000, 6, 6)
    index = PHashIndex(hashes, 6)
    a, b, _ = index.all_pairs(k=2)
    ea, eb, _ = brute_force_pairs(hashes, 2)
    assert pair_set(a, b) == pair_set(ea, eb)
    with pytest.raises(ValueError):
        index.all_pairs(k=7)
    with pytest.raises(ValueError):
        index.query(hashes[:3], k=7)


def test_identical_hashes_and_tiny_inputs():
    same = np.full(5, 12345, dtype=np.uint64)
    a, b, d = PHashIndex(same, 6).all_pairs()
    assert len(a) == 10 and set(d.tolist()) == {0}
    for n in (0, 1):
        a, _, _ = PHashIndex(np.zeros(n, dtype=np.uint64), 6).all_pairs()
        assert len(a) == 0


def test_benchmark_harness_reports_measurements_and_zero_misses():
    result = run_benchmark([2000], 6)
    assert result["all_correct"] is True
    for r in result["results"]:
        assert r["correctness"]["missed_pairs"] == 0 and r["correctness"]["spurious_pairs"] == 0
        assert r["correctness"]["checked_against"] == "full brute force"
        assert r["build_seconds"] >= 0 and r["candidate_comparisons"] > 0
    assert result["machine"]["numpy"]


@pytest.mark.benchmark
def test_benchmark_full_sizes():
    result = run_benchmark([10_000, 100_000, 1_000_000], 6)
    assert result["all_correct"] is True


def test_embedding_blocked_search_matches_unblocked():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(40, 16)).astype(np.float32)
    vecs = np.concatenate([base, base[:10] + 0.01 * rng.normal(size=(10, 16)).astype(np.float32)])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    blocked = earlier_neighbours(vecs, 0.98, block_rows=7)
    whole = earlier_neighbours(vecs, 0.98, block_rows=10_000)
    assert [[j for j, _ in row] for row in blocked] == [[j for j, _ in row] for row in whole]
    assert all(blocked[40 + i] and blocked[40 + i][0][0] == i for i in range(10))


def test_descriptor_embedder_is_normalised(tmp_path):
    paths = [write_image(tmp_path / f"{i}.png", textured(i)) for i in range(3)]
    vecs = DescriptorEmbedder().embed(paths)
    assert vecs.shape == (3, DescriptorEmbedder.dim)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


# --- the engine -----------------------------------------------------------


def test_level_functions_on_plain_records():
    frames = [
        {"video_id": "v", "timestamp_ms": 0, "image_sha256": "a", "phash_int": 0b0000},
        {"video_id": "v", "timestamp_ms": 500, "image_sha256": "a", "phash_int": 0b0000},
        {"video_id": "v", "timestamp_ms": 1000, "image_sha256": "b", "phash_int": 0b0001},
        {"video_id": "v", "timestamp_ms": 9000, "image_sha256": "c", "phash_int": 0b0011},
        {"video_id": "w", "timestamp_ms": 0, "image_sha256": "d", "phash_int": (1 << 60) - 1},
    ]
    assert find_exact(frames) == {1: (0, 0.0)}
    assert find_temporal(frames, {1}, min_gap_ms=2000, max_distance=10) == {2: (0, 1.0)}
    assert find_perceptual(frames, {1, 2}, k=6) == {3: (0, 2.0)}
    assert find_perceptual(frames, {1, 2}, k=1) == {}


def build_dataset(repo, layout, images: dict[int, np.ndarray], fmt: dict[int, tuple[str, int]] | None = None,
                  vid: str = "item_one", category: str = "cctv_weapon_positive") -> list[str]:
    """Register a video and frames (timestamp_ms -> image) and run the real quality filters."""
    cand = make_candidate("internet_archive", vid, license_normalized="cc_by")
    cid, _ = repo.upsert_candidate(cand, query="q", category=category, search_method="official_api")
    from video_agent.eligibility import policy
    from video_agent.eligibility.method_registry import POLICY_VERSION

    did = repo.add_decision(cid, policy.evaluate(dict(repo.get_candidate(cid)), []), POLICY_VERSION)
    repo.upsert_video({"video_id": cid, "decision_id": did, "acquisition_method": "official_direct",
                       "file_path": f"videos/{cid}.mp4", "file_size_bytes": 1, "sha256": "0" * 64,
                       "duration_seconds": 60.0, "validation_status": "valid", "acquired_at": m.utcnow()})
    ids = []
    for ts, array in images.items():
        ext, quality = (fmt or {}).get(ts, ("png", 0))
        fid = frame_id(cid, ts)
        path = layout.frame_dir(category, cid) / f"{fid}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(path, **({"quality": quality} if ext == "jpg" else {}))
        from video_agent.acquisition.validator import sha256_file

        repo.upsert_frame({"frame_id": fid, "video_id": cid, "timestamp_ms": ts, "sampling_mode": "fixed",
                           "image_path": layout.rel(path), "image_sha256": sha256_file(path)})
        fq = evaluate_frame(path, blur_min=1, brightness_min=10, brightness_max=245, contrast_min=8, min_height=100)
        repo.set_frame_quality(fid, outcome=fq.outcome, metrics=fq.metrics,
                               results=[r.as_dict() for r in fq.results], width=fq.width, height=fq.height,
                               phash=fq.phash)
        ids.append(fid)
    return ids


def test_engine_marks_each_level_and_keeps_every_file(repo, layout):
    a, b, c = textured(10), textured(11), textured(12)
    slightly = a.copy()
    slightly[5:9, 5:9] = 255                              # visually the same picture
    images = {0: a, 500: slightly, 10_000: a, 20_000: a, 30_000: b, 40_000: c}
    fmt = {20_000: ("jpg", 60)}                           # same picture, different encoding
    ids = build_dataset(repo, layout, images, fmt)
    files_before = sorted(p.name for p in layout.frames.rglob("*") if p.is_file())
    stats = run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    rows = {r["frame_id"]: r for r in repo.fetchall("SELECT * FROM frames")}
    status = [rows[i]["dedup_status"] for i in ids]
    assert status == [m.D_UNIQUE, m.D_TEMPORAL, m.D_EXACT, m.D_PERCEPTUAL, m.D_UNIQUE, m.D_UNIQUE]
    for dup in ids[1:4]:
        assert rows[dup]["duplicate_of"] == ids[0] and rows[dup]["in_primary_selection"] == 0
    assert [rows[i]["in_primary_selection"] for i in ids] == [1, 0, 0, 0, 1, 1]
    assert stats["unique"] == 3 and stats[m.D_EXACT] == 1 and stats[m.D_PERCEPTUAL] == 1 and stats[m.D_TEMPORAL] == 1
    records = repo.fetchall("SELECT * FROM dedup_records ORDER BY frame_id")
    assert {(r["frame_id"], r["level"]) for r in records} == {
        (ids[1], "temporal"), (ids[2], "exact"), (ids[3], "perceptual")}
    assert all(r["duplicate_of"] == ids[0] and r["threshold"] is not None for r in records)
    # Nothing was deleted.
    assert sorted(p.name for p in layout.frames.rglob("*") if p.is_file()) == files_before


def test_engine_is_idempotent(repo, layout):
    ids = build_dataset(repo, layout, {0: textured(1), 5000: textured(1), 9000: textured(2)})
    first = run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    second = run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    assert first == second
    assert repo.scalar("SELECT COUNT(*) FROM dedup_records") == 1 and len(ids) == 3


def test_rejected_frames_are_not_selected_or_compared(repo, layout):
    flat = np.full((360, 640, 3), 128, np.uint8)
    ids = build_dataset(repo, layout, {0: textured(1), 1000: flat})
    run_dedup(repo, layout, phash_max_distance=6, temporal_min_gap_seconds=2, temporal_phash_distance=10)
    row = repo.fetchone("SELECT * FROM frames WHERE frame_id = ?", (ids[1],))
    assert row["quality_outcome"] != m.Q_ACCEPTED
    assert row["dedup_status"] == m.NOT_EVALUATED and row["in_primary_selection"] == 0


def test_embedding_level_catches_what_phash_does_not(repo, layout):
    base = textured(20)
    shifted = np.roll(base, 12, axis=1)                   # same content, shifted: pHash differs
    ids = build_dataset(repo, layout, {0: base, 60_000: shifted, 120_000: textured(21)})
    plain = run_dedup(repo, layout, phash_max_distance=2, temporal_min_gap_seconds=0, temporal_phash_distance=0)
    with_emb = run_dedup(repo, layout, phash_max_distance=2, temporal_min_gap_seconds=0, temporal_phash_distance=0,
                         embedder=DescriptorEmbedder(), min_cosine=0.80)
    assert plain["unique"] == 3
    assert with_emb[m.D_EMBEDDING] == 1 and with_emb["unique"] == 2
    row = repo.fetchone("SELECT * FROM frames WHERE frame_id = ?", (ids[1],))
    assert row["dedup_status"] == m.D_EMBEDDING and row["duplicate_of"] == ids[0]
    assert (layout.embeddings / "descriptor.npy").is_file()
