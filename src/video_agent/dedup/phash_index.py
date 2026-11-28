"""Exact Hamming-distance search over 64-bit perceptual hashes, in memory with numpy.

Multi-index hashing: the 64 bits are cut into k+1 disjoint segments. Two hashes
within Hamming distance k differ in at most k bits, so by the pigeonhole
principle at least one segment is identical. Comparing every pair that shares a
segment value therefore finds every pair within distance k. Nothing is missed.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

if hasattr(np, "bitwise_count"):
    _popcount = np.bitwise_count
else:  # numpy < 2.0
    _TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _popcount(x: np.ndarray) -> np.ndarray:
        return _TABLE[x.view(np.uint8).reshape(x.shape + (8,))].sum(axis=-1, dtype=np.uint8)


def hex_to_uint64(hashes: list[str]) -> np.ndarray:
    return np.array([int(h, 16) for h in hashes], dtype=np.uint64)


def segment_layout(k: int) -> list[tuple[int, int]]:
    """Split 64 bits into k+1 segments as evenly as possible. Returns (shift, width) pairs."""
    if not 0 <= k <= 63:
        raise ValueError("k must be between 0 and 63")
    parts = k + 1
    base, extra = divmod(64, parts)
    layout, shift = [], 0
    for i in range(parts):
        width = base + (1 if i < extra else 0)
        layout.append((shift, width))
        shift += width
    return layout


class PHashIndex:
    """Index over an array of uint64 hashes, built for a fixed maximum distance k."""

    def __init__(self, hashes: np.ndarray, k: int) -> None:
        self.hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
        self.k = int(k)
        self.layout = segment_layout(self.k)
        self.seg_values: list[np.ndarray] = []
        self.orders: list[np.ndarray] = []
        self.sorted_values: list[np.ndarray] = []
        for shift, width in self.layout:
            mask = np.uint64((1 << width) - 1)
            values = (self.hashes >> np.uint64(shift)) & mask
            order = np.argsort(values, kind="stable")
            self.seg_values.append(values)
            self.orders.append(order)
            self.sorted_values.append(values[order])
        self.comparisons = 0

    def __len__(self) -> int:
        return int(self.hashes.shape[0])

    def _check_k(self, k: int | None) -> int:
        k = self.k if k is None else int(k)
        if k > self.k:
            raise ValueError(f"index was built for k={self.k}; it cannot answer k={k}")
        return k

    def iter_pairs(self, k: int | None = None, block_elements: int = 4_000_000
                   ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield (i, j, distance) arrays for every pair i<j within distance k. Each pair once."""
        k = self._check_k(k)
        hashes = self.hashes
        for s, (order, svals) in enumerate(zip(self.orders, self.sorted_values)):
            if len(svals) < 2:
                continue
            boundaries = np.flatnonzero(svals[1:] != svals[:-1]) + 1
            starts = np.concatenate(([0], boundaries))
            ends = np.concatenate((boundaries, [len(svals)]))
            for start, end in zip(starts.tolist(), ends.tolist()):
                size = end - start
                if size < 2:
                    continue
                idx = order[start:end]
                bucket = hashes[idx]
                rows_per_block = max(1, block_elements // size)
                for r0 in range(0, size - 1, rows_per_block):
                    r1 = min(size - 1, r0 + rows_per_block)
                    # rows r0..r1 against columns r0+1.. ; keep the strict upper triangle
                    cols = bucket[r0 + 1:]
                    dist = _popcount(bucket[r0:r1, None] ^ cols[None, :])
                    self.comparisons += dist.size
                    rr, cc = np.nonzero(dist <= k)
                    if rr.size == 0:
                        continue
                    keep = cc >= rr  # column index is relative to r0+1
                    rr, cc = rr[keep], cc[keep]
                    if rr.size == 0:
                        continue
                    d = dist[rr, cc]
                    a = idx[r0 + rr]
                    b = idx[r0 + 1 + cc]
                    # Report a pair only from the first segment the two hashes share.
                    first = np.ones(a.shape, dtype=bool)
                    for t in range(s):
                        first &= self.seg_values[t][a] != self.seg_values[t][b]
                    if not first.any():
                        continue
                    a, b, d = a[first], b[first], d[first]
                    lo, hi = np.minimum(a, b), np.maximum(a, b)
                    yield lo, hi, d.astype(np.uint8)

    def all_pairs(self, k: int | None = None, block_elements: int = 4_000_000
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        chunks = list(self.iter_pairs(k, block_elements))
        if not chunks:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty.copy(), np.zeros(0, dtype=np.uint8)
        return (np.concatenate([c[0] for c in chunks]), np.concatenate([c[1] for c in chunks]),
                np.concatenate([c[2] for c in chunks]))

    def query(self, new_hashes: np.ndarray, k: int | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find indexed hashes within distance k of each new hash.

        Returns (query_index, indexed_index, distance). Used for incremental runs,
        so adding a video does not repeat the all-pairs pass.
        """
        k = self._check_k(k)
        new_hashes = np.ascontiguousarray(new_hashes, dtype=np.uint64)
        out_q, out_i, out_d = [], [], []
        for s, (shift, width) in enumerate(self.layout):
            mask = np.uint64((1 << width) - 1)
            qvals = (new_hashes >> np.uint64(shift)) & mask
            left = np.searchsorted(self.sorted_values[s], qvals, side="left")
            right = np.searchsorted(self.sorted_values[s], qvals, side="right")
            for q in np.flatnonzero(right > left).tolist():
                idx = self.orders[s][left[q]:right[q]]
                dist = _popcount(self.hashes[idx] ^ new_hashes[q])
                self.comparisons += dist.size
                hit = dist <= k
                if not hit.any():
                    continue
                idx, dist = idx[hit], dist[hit]
                first = np.ones(idx.shape, dtype=bool)
                for t, (tshift, twidth) in enumerate(self.layout[:s]):
                    tmask = np.uint64((1 << twidth) - 1)
                    first &= self.seg_values[t][idx] != ((new_hashes[q] >> np.uint64(tshift)) & tmask)
                if first.any():
                    out_q.append(np.full(int(first.sum()), q, dtype=np.int64))
                    out_i.append(idx[first])
                    out_d.append(dist[first].astype(np.uint8))
        if not out_q:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty.copy(), np.zeros(0, dtype=np.uint8)
        return np.concatenate(out_q), np.concatenate(out_i), np.concatenate(out_d)


def brute_force_pairs(hashes: np.ndarray, k: int, block_rows: int = 512
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference implementation: compare every pair. Used to verify the index."""
    hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
    n = len(hashes)
    out_a, out_b, out_d = [], [], []
    for r0 in range(0, n, block_rows):
        r1 = min(n, r0 + block_rows)
        dist = _popcount(hashes[r0:r1, None] ^ hashes[None, :])
        rr, cc = np.nonzero(dist <= k)
        keep = cc > rr + r0
        out_a.append(rr[keep] + r0)
        out_b.append(cc[keep])
        out_d.append(dist[rr[keep], cc[keep]].astype(np.uint8))
    if not out_a:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty.copy(), np.zeros(0, dtype=np.uint8)
    return np.concatenate(out_a), np.concatenate(out_b), np.concatenate(out_d)


def pair_set(a: np.ndarray, b: np.ndarray) -> set[tuple[int, int]]:
    return set(zip(a.tolist(), b.tolist()))
