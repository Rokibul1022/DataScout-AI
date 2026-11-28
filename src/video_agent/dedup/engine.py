"""Deduplication across four levels. Nothing is deleted: frames get a status and a representative.

Order: exact (sha256) -> temporal (same video, close in time and look) ->
perceptual (pHash within k) -> embedding (optional). The representative kept
from any group is the earliest frame in (video, timestamp) order.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .. import models as m
from ..dataset.organizer import DatasetLayout
from ..db.repository import Repository
from .embedding import Embedder, build_memmap, earlier_neighbours
from .phash_index import PHashIndex


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def find_exact(frames: list[dict[str, Any]]) -> dict[int, tuple[int, float]]:
    """Map frame index -> (representative index, 0.0) for byte-identical images."""
    first: dict[str, int] = {}
    out: dict[int, tuple[int, float]] = {}
    for i, f in enumerate(frames):
        digest = f.get("image_sha256")
        if not digest:
            continue
        if digest in first:
            out[i] = (first[digest], 0.0)
        else:
            first[digest] = i
    return out


def find_temporal(frames: list[dict[str, Any]], skip: set[int], *, min_gap_ms: float, max_distance: int
                  ) -> dict[int, tuple[int, float]]:
    """Within one video, drop a frame that is close in time and appearance to the last kept frame."""
    out: dict[int, tuple[int, float]] = {}
    last_kept: dict[str, int] = {}
    for i, f in enumerate(frames):
        # Frames from an imported frame set carry an index, not a time, so they have no temporal order.
        if i in skip or f.get("phash_int") is None or f.get("sampling_mode") == "imported":
            continue
        prev = last_kept.get(f["video_id"])
        if prev is not None:
            gap = f["timestamp_ms"] - frames[prev]["timestamp_ms"]
            dist = hamming(f["phash_int"], frames[prev]["phash_int"])
            if gap < min_gap_ms and dist <= max_distance:
                out[i] = (prev, float(dist))
                continue
        last_kept[f["video_id"]] = i
    return out


def find_perceptual(frames: list[dict[str, Any]], skip: set[int], *, k: int) -> dict[int, tuple[int, float]]:
    """Greedy near-duplicate removal using the exact multi-index search."""
    active = [i for i, f in enumerate(frames) if i not in skip and f.get("phash_int") is not None]
    if len(active) < 2:
        return {}
    values = np.array([frames[i]["phash_int"] for i in active], dtype=np.uint64)
    unique, inverse = np.unique(values, return_inverse=True)
    neighbours: dict[int, list[tuple[int, int]]] = defaultdict(list)
    if len(unique) > 1 and k > 0:
        index = PHashIndex(unique, k)
        for a, b, d in index.iter_pairs():
            for x, y, dist in zip(a.tolist(), b.tolist(), d.tolist()):
                neighbours[x].append((y, dist))
                neighbours[y].append((x, dist))
    kept_by_hash: dict[int, int] = {}
    out: dict[int, tuple[int, float]] = {}
    for pos, frame_idx in enumerate(active):
        u = int(inverse[pos])
        if u in kept_by_hash:
            out[frame_idx] = (kept_by_hash[u], 0.0)
            continue
        best: tuple[int, int] | None = None
        for v, dist in neighbours.get(u, ()):
            if v in kept_by_hash and (best is None or (dist, kept_by_hash[v]) < (best[1], best[0])):
                best = (kept_by_hash[v], dist)
        if best is not None:
            out[frame_idx] = (best[0], float(best[1]))
        else:
            kept_by_hash[u] = frame_idx
    return out


def find_embedding(frames: list[dict[str, Any]], skip: set[int], *, embedder: Embedder, layout: DatasetLayout,
                   min_cosine: float) -> dict[int, tuple[int, float]]:
    active = [i for i in range(len(frames)) if i not in skip]
    if len(active) < 2:
        return {}
    paths = [layout.abs(frames[i]["image_path"]) for i in active]
    safe = "".join(c if c.isalnum() else "_" for c in embedder.name)
    store = build_memmap(embedder, paths, layout.embeddings / f"{safe}.npy")
    near = earlier_neighbours(store, min_cosine)
    kept: set[int] = set()
    out: dict[int, tuple[int, float]] = {}
    for pos, frame_idx in enumerate(active):
        candidates = [(sim, j) for j, sim in near[pos] if j in kept]
        if candidates:
            sim, j = max(candidates)
            out[frame_idx] = (active[j], sim)
        else:
            kept.add(pos)
    return out


def run_dedup(repo: Repository, layout: DatasetLayout, *, phash_max_distance: int,
              temporal_min_gap_seconds: float, temporal_phash_distance: int,
              embedder: Embedder | None = None, min_cosine: float = 0.95) -> dict[str, int]:
    rows = repo.fetchall(
        "SELECT frame_id, video_id, timestamp_ms, image_path, image_sha256, phash, quality_outcome, "
        "relevance_status, sampling_mode FROM frames ORDER BY video_id, timestamp_ms"
    )
    frames = []
    not_accepted = []
    for r in rows:
        # Frames that failed quality, or that the relevance step set aside, are not compared or selected.
        if r["quality_outcome"] != m.Q_ACCEPTED or r["relevance_status"] == "not_relevant":
            not_accepted.append(r["frame_id"])
            continue
        d = dict(r)
        d["phash_int"] = int(d["phash"], 16) if d.get("phash") else None
        frames.append(d)

    decided: dict[int, tuple[str, int, float, float | None]] = {}

    def absorb(found: dict[int, tuple[int, float]], level: str, status: str, threshold: float | None) -> None:
        for i, (rep, dist) in found.items():
            decided.setdefault(i, (status, rep, dist, threshold))

    absorb(find_exact(frames), "exact", m.D_EXACT, 0.0)
    absorb(find_temporal(frames, set(decided), min_gap_ms=temporal_min_gap_seconds * 1000,
                         max_distance=temporal_phash_distance), "temporal", m.D_TEMPORAL,
           float(temporal_phash_distance))
    absorb(find_perceptual(frames, set(decided), k=phash_max_distance), "perceptual", m.D_PERCEPTUAL,
           float(phash_max_distance))
    if embedder is not None:
        absorb(find_embedding(frames, set(decided), embedder=embedder, layout=layout, min_cosine=min_cosine),
               "embedding", m.D_EMBEDDING, float(min_cosine))

    level_of = {m.D_EXACT: "exact", m.D_TEMPORAL: "temporal", m.D_PERCEPTUAL: "perceptual",
                m.D_EMBEDDING: "embedding"}
    stats = {"evaluated": len(frames), "unique": 0, "not_evaluated": len(not_accepted)}
    for status in m.DUPLICATE_STATUSES:
        stats[status] = 0
    with repo.tx():
        for frame_id in not_accepted:
            repo.set_frame_dedup(frame_id, status=m.NOT_EVALUATED, duplicate_of=None, selected=False)
        for i, f in enumerate(frames):
            if i in decided:
                status, rep, dist, threshold = decided[i]
                # Point at the final representative, not at another removed frame.
                seen = {i}
                while rep in decided and rep not in seen:
                    seen.add(rep)
                    rep = decided[rep][1]
                repo.set_frame_dedup(f["frame_id"], status=status, duplicate_of=frames[rep]["frame_id"],
                                     selected=False, level=level_of[status], distance=dist, threshold=threshold)
                stats[status] += 1
            else:
                repo.set_frame_dedup(f["frame_id"], status=m.D_UNIQUE, duplicate_of=None, selected=True)
                stats["unique"] += 1
    return stats
