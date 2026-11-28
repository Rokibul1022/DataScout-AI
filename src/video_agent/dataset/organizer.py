"""Dataset directory layout. Folder names are intended categories, not verification."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..models import CATEGORIES, category_info


class DatasetLayout:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.import_dir = self.root / "import"
        self.videos = self.root / "videos"
        self.frames = self.root / "frames"
        self.selections = self.root / "selections"
        self.annotations = self.root / "annotations"
        self.evidence = self.annotations / "evidence"
        self.reports = self.root / "reports"
        self.database = self.root / "database"
        self.embeddings = self.root / "embeddings"
        self.logs = self.root / "logs"
        self.db_path = self.database / "dataset_manifest.sqlite"
        self.video_quarantine = self.videos / "quarantine"
        self.frame_quarantine = self.frames / "quarantine"
        self.frame_tmp = self.frames / ".tmp"

    def all_dirs(self) -> list[Path]:
        dirs = [
            self.import_dir, self.video_quarantine, self.frame_quarantine,
            self.selections / "unverified", self.selections / "verified", self.selections / "splits",
            self.evidence, self.reports, self.database, self.embeddings, self.logs,
        ]
        for sub, _ in CATEGORIES.values():
            dirs.append(self.videos / sub)
            dirs.append(self.frames / sub)
        return dirs

    def create(self) -> None:
        for d in self.all_dirs():
            d.mkdir(parents=True, exist_ok=True)

    def video_dir(self, category: str) -> Path:
        return self.videos / category_info(category)[0]

    def frame_dir(self, category: str, candidate_id: str) -> Path:
        return self.frames / category_info(category)[0] / candidate_id

    def rel(self, path: str | Path) -> str:
        """Path relative to the dataset root, with forward slashes, as stored in manifests."""
        return Path(path).resolve().relative_to(self.root.resolve()).as_posix()

    def abs(self, rel: str) -> Path:
        return self.root / rel

    # --- storage accounting ---------------------------------------------

    @staticmethod
    def dir_size(path: Path) -> int:
        total = 0
        if not path.exists():
            return 0
        for base, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(base, name))
                except OSError:
                    pass
        return total

    def total_size(self) -> int:
        return self.dir_size(self.root)

    def free_bytes(self) -> int:
        probe = self.root
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return shutil.disk_usage(probe).free
