"""Ultralytics YOLO screener (optional extra, AGPL-3.0)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence


class YoloScreener:
    name = "ultralytics-yolo"

    def __init__(self, model_path: Path, *, confidence: float = 0.25, device: str = "auto",
                 batch_size: int = 16) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"screening model not found: {model_path}")
        from ultralytics import YOLO  # imported lazily: optional dependency

        digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()[:12]
        self.version = f"{Path(model_path).name}@{digest}"
        self.model = YOLO(str(model_path))
        self.confidence, self.batch_size = confidence, batch_size
        if device == "auto":
            import torch

            device = "0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.class_names: dict[int, str] = dict(self.model.names)

    def screen(self, paths: Sequence[Path]) -> list[list[dict[str, Any]]]:
        out: list[list[dict[str, Any]]] = []
        for start in range(0, len(paths), self.batch_size):
            batch = [str(p) for p in paths[start:start + self.batch_size]]
            results = self.model.predict(batch, conf=self.confidence, device=self.device, verbose=False)
            for res in results:
                dets = []
                for box in res.boxes:
                    dets.append(
                        {
                            "class": self.class_names.get(int(box.cls[0]), str(int(box.cls[0]))),
                            "confidence": round(float(box.conf[0]), 4),
                            "box": [round(float(v), 1) for v in box.xyxy[0].tolist()],
                        }
                    )
                out.append(dets)
        return out
