"""Speed and correctness benchmark for the perceptual-hash search.

Reports measured times only. Correctness is checked in the same run: against
full brute force at small sizes, and against planted pairs plus a brute-force
sample at large sizes.
"""

from __future__ import annotations

import os
import platform
import time
import tracemalloc
from typing import Any

import numpy as np

from ..models import utcnow
from .phash_index import PHashIndex, _popcount, brute_force_pairs, pair_set

BRUTE_FORCE_LIMIT = 20_000


def _flip(rng: np.random.Generator, value: np.uint64, bits: int) -> np.uint64:
    out = int(value)
    for pos in rng.choice(64, size=bits, replace=False):
        out ^= 1 << int(pos)
    return np.uint64(out)


def make_random(n: int, k: int, seed: int) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Uniform random hashes with planted pairs at distances 0..k+2."""
    rng = np.random.default_rng(seed)
    hashes = rng.integers(0, 2**64, size=n, dtype=np.uint64)
    count = max(4, min(n // 20, 2000))
    picks = rng.choice(n, size=2 * count, replace=False)
    planted = []
    for src, dst in zip(picks[:count].tolist(), picks[count:].tolist()):
        d = int(rng.integers(0, k + 3))
        hashes[dst] = _flip(rng, hashes[src], d)
        planted.append((min(src, dst), max(src, dst), d))
    return hashes, planted


def make_clustered(n: int, seed: int, cluster_size: int = 50) -> np.ndarray:
    """Hashes in tight clusters, like consecutive frames of a video. Exercises large buckets."""
    rng = np.random.default_rng(seed)
    centres = rng.integers(0, 2**64, size=max(1, n // cluster_size), dtype=np.uint64)
    hashes = np.repeat(centres, cluster_size)[:n].copy()
    if len(hashes) < n:
        hashes = np.concatenate([hashes, rng.integers(0, 2**64, size=n - len(hashes), dtype=np.uint64)])
    for _ in range(3):
        flip = rng.random(n) < 0.6
        bits = np.left_shift(np.uint64(1), rng.integers(0, 64, size=n).astype(np.uint64))
        hashes = np.where(flip, hashes ^ bits, hashes)
    return hashes


def machine_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "processor": platform.processor(), "logical_cpus": os.cpu_count(), "system": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__,
    }
    try:
        import ctypes

        class _Mem(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                        ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]

        mem = _Mem()
        mem.dwLength = ctypes.sizeof(_Mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        info["ram_gb"] = round(mem.ullTotalPhys / 2**30, 1)
    except Exception:
        info["ram_gb"] = None
    return info


def measure(hashes: np.ndarray, k: int, *, planted: list[tuple[int, int, int]] | None, seed: int,
            sample: int = 200) -> dict[str, Any]:
    n = len(hashes)
    rng = np.random.default_rng(seed + 1)
    tracemalloc.start()
    t0 = time.perf_counter()
    index = PHashIndex(hashes, k)
    build = time.perf_counter() - t0

    sample_idx = np.sort(rng.choice(n, size=min(sample, n), replace=False))
    planted_keys = (np.array([a * n + b for a, b, d in planted if d <= k], dtype=np.int64)
                    if planted else np.zeros(0, dtype=np.int64))
    found_planted = np.zeros(len(planted_keys), dtype=bool)
    sample_pairs: set[tuple[int, int]] = set()
    collected: list[tuple[np.ndarray, np.ndarray]] = []
    pairs = 0
    max_distance = 0
    t0 = time.perf_counter()
    for lo, hi, d in index.iter_pairs():
        pairs += len(lo)
        max_distance = max(max_distance, int(d.max()))
        if len(planted_keys):
            found_planted |= np.isin(planted_keys, lo.astype(np.int64) * n + hi.astype(np.int64))
        touch = np.isin(lo, sample_idx) | np.isin(hi, sample_idx)
        if touch.any():
            sample_pairs.update(zip(lo[touch].tolist(), hi[touch].tolist()))
        if n <= BRUTE_FORCE_LIMIT:
            collected.append((lo, hi))
    all_pairs = time.perf_counter() - t0
    comparisons = index.comparisons

    # Incremental: 1,000 new hashes, half of them near existing ones.
    new = rng.integers(0, 2**64, size=1000, dtype=np.uint64)
    near = rng.choice(n, size=500, replace=True)
    for i, src in enumerate(near.tolist()):
        new[i] = _flip(rng, hashes[src], int(rng.integers(0, k + 1)))
    t0 = time.perf_counter()
    q, hit, _d = index.query(new)
    incremental = time.perf_counter() - t0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # --- correctness ------------------------------------------------------
    missed = 0
    spurious = 0
    checked = "sample"
    if n <= BRUTE_FORCE_LIMIT:
        checked = "full brute force"
        a, b, _ = brute_force_pairs(hashes, k)
        expected = pair_set(a, b)
        got: set[tuple[int, int]] = set()
        for lo, hi in collected:
            got |= pair_set(lo, hi)
        missed, spurious = len(expected - got), len(got - expected)
    else:
        expected_sample: set[tuple[int, int]] = set()
        for i in sample_idx.tolist():
            for j in np.flatnonzero(_popcount(hashes ^ hashes[i]) <= k).tolist():
                if j != i:
                    expected_sample.add((min(i, j), max(i, j)))
        missed = len(expected_sample - sample_pairs)
        spurious = len(sample_pairs - expected_sample)
    # Incremental pass against brute force for a subset of the new hashes.
    inc_missed = 0
    got_inc = set(zip(q.tolist(), hit.tolist()))
    for i in range(0, 1000, 10):
        for j in np.flatnonzero(_popcount(hashes ^ new[i]) <= k).tolist():
            inc_missed += (i, j) not in got_inc
    planted_missed = int((~found_planted).sum()) if len(planted_keys) else 0
    return {
        "n": n,
        "k": k,
        "build_seconds": round(build, 4),
        "all_pairs_seconds": round(all_pairs, 4),
        "incremental_1000_seconds": round(incremental, 4),
        "peak_traced_memory_mb": round(peak / 2**20, 1),
        "pairs_found": pairs,
        "candidate_comparisons": int(comparisons),
        "max_reported_distance": max_distance,
        "correctness": {
            "checked_against": checked,
            "missed_pairs": missed,
            "spurious_pairs": spurious,
            "planted_pairs_within_k": int(len(planted_keys)),
            "planted_pairs_missed": planted_missed,
            "incremental_missed": inc_missed,
            "pairs_above_k_reported": int(max_distance > k),
        },
    }


def run_benchmark(sizes: list[int], k: int, seed: int = 0) -> dict[str, Any]:
    results = []
    for n in sizes:
        hashes, planted = make_random(n, k, seed)
        results.append({"data": "random with planted pairs", **measure(hashes, k, planted=planted, seed=seed)})
        results.append({"data": "clustered (video-like)",
                        **measure(make_clustered(n, seed), k, planted=None, seed=seed)})
    ok = all(
        r["correctness"]["missed_pairs"] == 0 and r["correctness"]["spurious_pairs"] == 0
        and r["correctness"]["planted_pairs_missed"] == 0 and r["correctness"]["incremental_missed"] == 0
        and r["correctness"]["pairs_above_k_reported"] == 0
        for r in results
    )
    return {"ran_at": utcnow(), "machine": machine_info(), "k": k, "all_correct": ok, "results": results}
