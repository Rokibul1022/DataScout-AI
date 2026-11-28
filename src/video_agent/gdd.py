"""YouTube-GDD benchmark, label loading and fine-tuning helpers.

YouTube-GDD (Gu, Liao, Qin 2022) has 5,000 frames with human-annotated boxes for two classes,
0 = person and 1 = gun. It is used here for two things: to measure how well a detector finds guns
and people, and to fine-tune one. Its labels are human-verified, so scores computed against them
are real detection metrics, but they describe YouTube-GDD's mostly outdoor shooting footage and
say less about CCTV-style frames.

The evaluator is deliberately self-contained so the pretrained and fine-tuned models are scored by
exactly the same code: COCO-style average precision with 101-point interpolation, greedy matching
in score order, one match per ground-truth box.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from PIL import Image

from .models import utcnow

CLASS_NAMES = {0: "person", 1: "gun"}
PERSON_NAMES = frozenset({"person", "man", "woman", "boy", "girl"})
GUN_NAMES = frozenset({"gun", "handgun", "rifle", "shotgun", "weapon"})
IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
AREA_BUCKETS = (("small", 0, 32 ** 2), ("medium", 32 ** 2, 96 ** 2), ("large", 96 ** 2, float("inf")))
Box = tuple[float, float, float, float]


def video_of(stem: str) -> str:
    """Video id from "<youtube id>_<fps>_<interval>_<index>"; the id itself may contain underscores."""
    return stem.rsplit("_", 3)[0]


@dataclass
class Item:
    stem: str
    path: Path
    width: int
    height: int
    gt: list[tuple[int, Box]]          # (class id, pixel box)


def load_split(root: Path, split: str) -> list[Item]:
    """Images with their ground-truth boxes, converted from normalised YOLO to pixels."""
    items = []
    for img in sorted((root / "images" / split).glob("*.jpg")):
        with Image.open(img) as im:
            w, h = im.size
        gt: list[tuple[int, Box]] = []
        label = root / "labels" / split / f"{img.stem}.txt"
        if label.is_file():
            for line in label.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                gt.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
        items.append(Item(img.stem, img, w, h, gt))
    return items


def leaked_stems(root: Path, split: str, against: Sequence[str]) -> set[str]:
    """Images of `split` whose source video also appears in one of the `against` splits."""
    other = {video_of(p.stem) for s in against for p in (root / "images" / s).glob("*.jpg")}
    return {p.stem for p in (root / "images" / split).glob("*.jpg") if video_of(p.stem) in other}


# --- geometry -------------------------------------------------------------


def iou_one_to_many(box: Box, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(preds: list[tuple[float, Box]], iou: float = 0.5) -> list[tuple[float, Box]]:
    """Greedy non-maximum suppression over (score, box)."""
    keep: list[tuple[float, Box]] = []
    for score, box in sorted(preds, key=lambda p: -p[0]):
        if not keep or iou_one_to_many(box, np.array([k[1] for k in keep])).max() < iou:
            keep.append((score, box))
    return keep


def map_detections(raw: Iterable[tuple[str, float, Box]], names_to_class: dict[str, int] | None = None
                   ) -> list[tuple[int, float, Box]]:
    """Map a detector's own class names to {0 person, 1 gun} and merge duplicates.

    An Open Images model boxes one figure as both "Person" and "Man"; those are merged by
    class-wise NMS so the same person is not counted twice as a false positive.
    """
    lookup = names_to_class or ({n: 0 for n in PERSON_NAMES} | {n: 1 for n in GUN_NAMES})
    by_class: dict[int, list[tuple[float, Box]]] = {}
    for name, score, box in raw:
        c = lookup.get(str(name).lower())
        if c is not None:
            by_class.setdefault(c, []).append((float(score), tuple(map(float, box))))  # type: ignore[arg-type]
    return [(c, s, b) for c, preds in by_class.items() for s, b in nms(preds)]


# --- metrics --------------------------------------------------------------


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP (COCO style)."""
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(mrec, pts, side="left")
    return float(np.mean([mpre[i] if i < len(mpre) else 0.0 for i in idx]))


def _match(items: list[Item], preds: list[list[tuple[int, float, Box]]], cls: int, thr: float):
    """Greedy match in score order. Returns (scores desc, tp flags, n_gt, matched gt record)."""
    gts = [np.array([b for c, b in it.gt if c == cls]).reshape(-1, 4) for it in items]
    n_gt = int(sum(len(g) for g in gts))
    flat = [(s, i, b) for i, ps in enumerate(preds) for c, s, b in ps if c == cls]
    flat.sort(key=lambda t: -t[0])
    used = [np.zeros(len(g), bool) for g in gts]
    scores, tp = [], []
    for s, i, box in flat:
        ious = iou_one_to_many(box, gts[i])
        hit = False
        for j in np.argsort(-ious):
            if ious[j] < thr:
                break
            if not used[i][j]:
                used[i][j] = True
                hit = True
                break
        scores.append(s)
        tp.append(hit)
    return np.array(scores), np.array(tp, bool), n_gt, gts, used


def evaluate_detections(items: list[Item], preds: list[list[tuple[int, float, Box]]], *,
                        operating_conf: float = 0.25) -> dict[str, Any]:
    """Per-class AP and operating-point precision/recall against the ground truth."""
    out: dict[str, Any] = {"images": len(items), "operating_confidence": operating_conf, "classes": {}}
    for cls, name in CLASS_NAMES.items():
        ap_by_thr = {}
        for thr in IOU_THRESHOLDS:
            scores, tp, n_gt, _, _ = _match(items, preds, cls, thr)
            if n_gt == 0:
                ap_by_thr[thr] = None
                continue
            ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
            rec = ctp / n_gt
            prec = ctp / np.maximum(ctp + cfp, 1)
            ap_by_thr[thr] = average_precision(rec, prec)
        scores, tp, n_gt, gts, used = _match(items, preds, cls, 0.5)
        valid = [v for v in ap_by_thr.values() if v is not None]
        entry: dict[str, Any] = {
            "ground_truth_boxes": n_gt,
            "predicted_boxes_total": int(len(scores)),
            "ap50": ap_by_thr[0.5],
            "ap50_95": float(np.mean(valid)) if valid else None,
        }
        if n_gt:
            ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
            prec = ctp / np.maximum(ctp + cfp, 1)
            rec = ctp / n_gt
            f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
            k = int(np.argmax(f1)) if len(f1) else -1
            if k >= 0:
                entry["best_f1"] = {"f1": float(f1[k]), "confidence": float(scores[k]),
                                    "precision": float(prec[k]), "recall": float(rec[k])}
            keep = scores >= operating_conf
            n = int(keep.sum())
            tp_n = int(tp[keep].sum())
            entry["at_operating_confidence"] = {
                "confidence": operating_conf, "predicted": n, "true_positive": tp_n, "false_positive": n - tp_n,
                "false_negative": n_gt - tp_n,
                "precision": tp_n / n if n else None, "recall": tp_n / n_gt,
            }
            # Recall by box size at the operating point: small and distant guns are the hard case.
            buckets = {}
            matched_sizes = _matched_gt_areas(items, preds, cls, operating_conf)
            for label, lo, hi in AREA_BUCKETS:
                total = sum(1 for g in gts for b in g if lo <= (b[2] - b[0]) * (b[3] - b[1]) < hi)
                hit = sum(1 for a in matched_sizes if lo <= a < hi)
                buckets[label] = {"ground_truth": total, "recall": (hit / total) if total else None}
            entry["recall_by_size"] = buckets
        out["classes"][name] = entry
    # Image-level view for guns: is there at least one gun box, wherever it is?
    with_gun = [i for i, it in enumerate(items) if any(c == 1 for c, _ in it.gt)]
    without = [i for i, it in enumerate(items) if not any(c == 1 for c, _ in it.gt)]

    def fires(i: int) -> bool:
        return any(c == 1 and s >= operating_conf for c, s, _ in preds[i])

    out["gun_image_level"] = {
        "images_with_gun": len(with_gun),
        "detected": sum(fires(i) for i in with_gun),
        "recall": (sum(fires(i) for i in with_gun) / len(with_gun)) if with_gun else None,
        "images_without_gun": len(without),
        "false_alarm_images": sum(fires(i) for i in without),
        "false_alarm_rate": (sum(fires(i) for i in without) / len(without)) if without else None,
    }
    return out


def _matched_gt_areas(items: list[Item], preds, cls: int, conf: float) -> list[float]:
    areas = []
    for it, ps in zip(items, preds):
        gts = [b for c, b in it.gt if c == cls]
        if not gts:
            continue
        arr = np.array(gts)
        used = np.zeros(len(gts), bool)
        for c, s, box in sorted(((c, s, b) for c, s, b in ps if c == cls and s >= conf), key=lambda t: -t[1]):
            ious = iou_one_to_many(box, arr)
            for j in np.argsort(-ious):
                if ious[j] < 0.5:
                    break
                if not used[j]:
                    used[j] = True
                    areas.append((gts[j][2] - gts[j][0]) * (gts[j][3] - gts[j][1]))
                    break
    return areas


# --- running a model ------------------------------------------------------


def predict_raw(model_path: Path, image_paths: Sequence[Path], *, conf: float = 0.001, imgsz: int = 640,
                iou: float = 0.6, device: str | int = "auto", batch: int = 16
                ) -> tuple[list[list[tuple[str, float, Box]]], dict[str, str]]:
    """Run a detector. Returns raw (class name, score, box) per image and the model's identity."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    if device == "auto":
        import torch

        device = 0 if torch.cuda.is_available() else "cpu"
    names = {int(k): str(v) for k, v in model.names.items()}
    out: list[list[tuple[str, float, Box]]] = []
    for start in range(0, len(image_paths), batch):
        chunk = [str(p) for p in image_paths[start:start + batch]]
        for res in model.predict(chunk, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False):
            out.append([(names[int(b.cls[0])], float(b.conf[0]), tuple(float(v) for v in b.xyxy[0].tolist()))
                        for b in res.boxes])
    digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()[:12]
    return out, {"file": Path(model_path).name, "sha256_12": digest, "classes": len(names)}


def benchmark(model_path: Path, root: Path, *, split: str = "test", operating_conf: float = 0.25,
              imgsz: int = 640, device: str | int = "auto",
              predictor: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Score a detector on one YouTube-GDD split, excluding images that share a video with training data."""
    against = ("train", "val") if split == "test" else ("train",)
    leaked = leaked_stems(root, split, against)
    items = [it for it in load_split(root, split) if it.stem not in leaked]
    raw, ident = (predictor or predict_raw)(model_path, [it.path for it in items], imgsz=imgsz, device=device)
    mapped = [map_detections(r) for r in raw]
    report = evaluate_detections(items, mapped, operating_conf=operating_conf)
    report.update({
        "benchmark": "YouTube-GDD", "split": split, "date": utcnow(), "model": ident, "image_size": imgsz,
        "excluded_for_shared_video": len(leaked),
        "note": "Scored against YouTube-GDD's human-verified labels (classes person and gun). It measures "
                "the detector on that data's mostly outdoor shooting footage; CCTV-style frames are not "
                "represented in it, so performance there can differ.",
    })
    return report


def train(base_weights: Path, root: Path, out_dir: Path, *, epochs: int = 50, imgsz: int = 640, batch: int = 16,
          device: str | int = "auto", workers: int = 4, patience: int = 15, name: str = "gdd-yolov8s") -> Path:
    """Fine-tune on the YouTube-GDD train split, validating on its val split. Returns best.pt."""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / "gdd.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: person\n  1: gun\n", encoding="utf-8")
    if device == "auto":
        import torch

        device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(base_weights))
    model.train(data=str(yaml_path), epochs=epochs, imgsz=imgsz, batch=batch, device=device, workers=workers,
                patience=patience, project=str(out_dir), name=name, exist_ok=True, seed=0, plots=True,
                verbose=False)
    best = out_dir / name / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"training did not produce {best}")
    return best


def fitness_history(results_csv: Path) -> list[float]:
    """Ultralytics' fitness per finished epoch: 0.1 * mAP50 + 0.9 * mAP50-95, from results.csv."""
    import csv

    out: list[float] = []
    with open(results_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row = {k.strip(): v.strip() for k, v in row.items() if k}
            try:
                out.append(0.1 * float(row["metrics/mAP50(B)"]) + 0.9 * float(row["metrics/mAP50-95(B)"]))
            except (KeyError, ValueError):
                continue
    return out


def should_stop(history: Sequence[float], *, patience: int, max_epochs: int) -> tuple[bool, str]:
    """Stop when the score has not improved for `patience` epochs, or at `max_epochs`.

    Returns (stop, reason). The best epoch is the one that gets saved as best.pt, so stopping
    later never loses it.
    """
    n = len(history)
    if n == 0:
        return False, ""
    best = max(range(n), key=lambda i: history[i])
    since = n - 1 - best
    if since >= patience:
        return True, f"no improvement for {since} epochs (best was epoch {best + 1} of {n})"
    if n >= max_epochs:
        return True, f"reached the {max_epochs}-epoch cap (best so far is epoch {best + 1})"
    return False, ""


def resume_training(last_weights: Path, *, patience: int = 6, max_epochs: int = 40) -> Path:
    """Continue an interrupted run, stopping when the validation score stops improving."""
    from ultralytics import YOLO

    run_dir = last_weights.parent.parent
    results_csv = run_dir / "results.csv"
    model = YOLO(str(last_weights))

    def on_epoch_end(trainer: Any) -> None:
        stop, reason = should_stop(fitness_history(results_csv), patience=patience, max_epochs=max_epochs)
        if stop:
            print(f"EARLY_STOP {reason}", flush=True)
            trainer.stop = True

    model.add_callback("on_fit_epoch_end", on_epoch_end)
    model.train(resume=True)
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"training did not produce {best}")
    return best


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
