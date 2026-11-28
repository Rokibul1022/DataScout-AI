"""Score a detector on a YouTube-GDD split and write the report.

    python tools/run_gdd_benchmark.py --model C:/.../yolov8s-oiv7.pt --out reports/gdd_oiv7.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from video_agent import gdd


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--root", type=Path, default=Path("YouTube-GDD"))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--conf", type=float, default=0.25, help="operating confidence")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = gdd.benchmark(a.model, a.root, split=a.split, operating_conf=a.conf, imgsz=a.imgsz)
    gdd.write_report(report, a.out)
    g, pr = report["classes"]["gun"], report["classes"]["person"]
    print(json.dumps({
        "model": report["model"], "split": a.split, "images": report["images"],
        "excluded_for_shared_video": report["excluded_for_shared_video"],
        "gun": {"gt": g["ground_truth_boxes"], "ap50": g["ap50"], "ap50_95": g["ap50_95"],
                "at_conf": g.get("at_operating_confidence"), "best_f1": g.get("best_f1"),
                "recall_by_size": g.get("recall_by_size")},
        "person": {"gt": pr["ground_truth_boxes"], "ap50": pr["ap50"], "ap50_95": pr["ap50_95"],
                   "at_conf": pr.get("at_operating_confidence"), "best_f1": pr.get("best_f1")},
        "gun_image_level": report["gun_image_level"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
