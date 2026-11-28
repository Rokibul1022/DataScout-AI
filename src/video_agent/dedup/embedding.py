"""Level 3 near-duplicate search over image embeddings.

Vectors are stored as float16 in a memory-mapped file and compared exhaustively
in blocks, so the search is exact for the stored vectors and memory is bounded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, paths: Sequence[Path]) -> np.ndarray:
        """Return L2-normalised float32 vectors, one row per path."""


class DescriptorEmbedder:
    """Cheap CPU descriptor: 16x16 grayscale layout plus a coarse colour histogram."""

    name = "descriptor"
    dim = 256 + 48

    def embed(self, paths: Sequence[Path]) -> np.ndarray:
        out = np.zeros((len(paths), self.dim), dtype=np.float32)
        for i, path in enumerate(paths):
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                small = np.asarray(rgb.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
                layout = (small - small.mean()).ravel()
                norm = np.linalg.norm(layout)
                layout = layout / norm if norm > 0 else layout
                pixels = np.asarray(rgb.resize((64, 64), Image.BILINEAR), dtype=np.uint8).reshape(-1, 3)
                hist = np.concatenate(
                    [np.histogram(pixels[:, c], bins=16, range=(0, 256))[0] for c in range(3)]
                ).astype(np.float32)
                hist /= max(1.0, np.linalg.norm(hist))
            vec = np.concatenate([layout, hist])
            norm = np.linalg.norm(vec)
            out[i] = vec / norm if norm > 0 else vec
        return out


class OpenClipEmbedder:
    """open_clip image embeddings. Optional extra; loaded only when enabled."""

    def __init__(self, model: str, pretrained: str, device: str = "auto", batch_size: int = 32) -> None:
        import open_clip
        import torch

        self._torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device, self.batch_size = device, batch_size
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model.eval().to(device)
        self.name = f"open_clip:{model}:{pretrained}"
        self.dim = int(self.model.visual.output_dim)

    def embed(self, paths: Sequence[Path]) -> np.ndarray:
        torch = self._torch
        out = []
        for start in range(0, len(paths), self.batch_size):
            batch = []
            for path in paths[start:start + self.batch_size]:
                with Image.open(path) as img:
                    batch.append(self.preprocess(img.convert("RGB")))
            with torch.no_grad():
                feats = self.model.encode_image(torch.stack(batch).to(self.device))
                feats = feats / feats.norm(dim=-1, keepdim=True)
            out.append(feats.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)


def build_memmap(embedder: Embedder, paths: Sequence[Path], out_file: Path, batch: int = 256) -> np.memmap:
    """Embed images in batches straight into a float16 memory-mapped file."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    store = np.lib.format.open_memmap(out_file, mode="w+", dtype=np.float16, shape=(len(paths), embedder.dim))
    for start in range(0, len(paths), batch):
        store[start:start + batch] = embedder.embed(paths[start:start + batch]).astype(np.float16)
    store.flush()
    return store


def earlier_neighbours(vectors: np.ndarray, min_cosine: float, block_rows: int = 1024
                       ) -> list[list[tuple[int, float]]]:
    """For each row i, list (j, similarity) for every earlier row j<i with cosine >= min_cosine.

    Exhaustive, computed block by block so only one block of similarities is in memory.
    """
    n = len(vectors)
    result: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for r0 in range(0, n, block_rows):
        r1 = min(n, r0 + block_rows)
        block = np.asarray(vectors[r0:r1], dtype=np.float32)
        sims = block @ np.asarray(vectors[:r1], dtype=np.float32).T
        rows, cols = np.nonzero(sims >= min_cosine)
        for r, c in zip(rows.tolist(), cols.tolist()):
            if c < r0 + r:
                result[r0 + r].append((c, float(sims[r, c])))
    return result
