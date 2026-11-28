"""Fine-tune a person+gun detector on YouTube-GDD, or resume an interrupted run.

    python tools/train_gdd.py --base C:/.../yolov8s-oiv7.pt --out D:/video_agent_data/_gdd/runs
    python tools/train_gdd.py --resume D:/.../gdd-yolov8s/weights/last.pt --patience 6 --max-epochs 40

Must be run as a script: on Windows the data-loader workers re-import this module.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, help="starting weights (a new run)")
    p.add_argument("--resume", type=Path, help="last.pt of an interrupted run")
    p.add_argument("--root", type=Path, default=Path("YouTube-GDD").resolve())
    p.add_argument("--out", type=Path)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=15, help="epochs without a new best before stopping")
    p.add_argument("--max-epochs", type=int, default=40, help="hard cap when resuming")
    p.add_argument("--name", default="gdd-yolov8s")
    a = p.parse_args()
    from video_agent import gdd

    if a.resume:
        best = gdd.resume_training(a.resume, patience=a.patience, max_epochs=a.max_epochs)
    else:
        if not a.base or not a.out:
            p.error("--base and --out are required for a new run")
        best = gdd.train(a.base, a.root, a.out, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                         workers=a.workers, patience=a.patience, name=a.name)
    print(f"BEST_WEIGHTS {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
