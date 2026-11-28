"""Does a frame look like camera footage? A CLIP zero-shot check, used for the CCTV categories.

News clips of CCTV incidents also contain studio anchors, mugshots, caption cards and product
shots. Those are not surveillance footage. This scores each frame against a fixed set of text
descriptions and returns the probability mass on the "camera footage" descriptions. It is a
selection aid with a stated threshold, not a label, and it only sets frames aside.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

CAMERA_PROMPTS = (
    "a frame from a CCTV security camera video",
    "a low-resolution surveillance camera image of a street, shop, hallway or car park",
    "a doorbell camera image of a porch or front door",
    "a night vision security camera image",
    "a fixed wide-angle camera view from above with a timestamp",
)
OTHER_PROMPTS = (
    "a news studio with a presenter at a desk",
    "a close-up portrait photo or mugshot of a person",
    "a title card or slide with large text and logos",
    "a product photo of a camera or a gadget",
    "a screenshot of a phone or computer screen",
    "a scene from a movie",
    "a photo taken by a person holding a camera",
)


def camera_probability(similarities: np.ndarray, n_camera: int, scale: float = 100.0) -> np.ndarray:
    """Softmax over all prompts; the probability that falls on the first `n_camera` prompts."""
    z = similarities * scale
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p = p / p.sum(axis=1, keepdims=True)
    return p[:, :n_camera].sum(axis=1)


class SceneGate:
    def __init__(self, model: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", device: str = "auto",
                 batch_size: int = 32) -> None:
        import open_clip
        import torch

        self._torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device, self.batch_size = device, batch_size
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model.eval().to(device)
        self.name = f"open_clip:{model}:{pretrained}"
        tok = open_clip.get_tokenizer(model)
        prompts = list(CAMERA_PROMPTS) + list(OTHER_PROMPTS)
        with torch.no_grad():
            t = self.model.encode_text(tok(prompts).to(device))
            t = t / t.norm(dim=-1, keepdim=True)
        self.text = t.float().cpu().numpy()

    def score(self, paths: Sequence[Path]) -> list[float]:
        from PIL import Image

        torch = self._torch
        out: list[float] = []
        for start in range(0, len(paths), self.batch_size):
            batch = []
            for path in paths[start:start + self.batch_size]:
                with Image.open(path) as img:
                    batch.append(self.preprocess(img.convert("RGB")))
            with torch.no_grad():
                f = self.model.encode_image(torch.stack(batch).to(self.device))
                f = f / f.norm(dim=-1, keepdim=True)
            sims = f.float().cpu().numpy() @ self.text.T
            out += camera_probability(sims, len(CAMERA_PROMPTS)).tolist()
        return out
