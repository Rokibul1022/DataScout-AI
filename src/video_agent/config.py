"""Configuration loading and validation. Unknown keys are rejected."""

from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .logging_utils import register_secret
from .models import is_category

KNOWN_PLATFORMS = ("youtube", "vimeo", "bilibili", "internet_archive", "wikimedia_commons", "pixabay", "peertube")
KNOWN_BACKENDS = ("official_direct", "local_import", "ytdlp")
QUALITY_GROUPS = ("cctv", "ordinary_video", "auxiliary_movie")


class ConfigError(Exception):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StorageConfig(_Strict):
    root: Path
    max_total_gb: float = Field(200, gt=0)
    min_free_gb: float = Field(20, ge=0)


class PlatformConfig(_Strict):
    enabled: bool = True


class SearchConfig(_Strict):
    results_per_query: int = Field(25, ge=1, le=50)
    language: str = "en"
    ytdlp_search_fallback: bool = False
    user_agent: str = "video-agent/0.1 (local research dataset tool)"
    # Contact details some platforms require in the User-Agent (Wikimedia). Never guessed.
    contact: str | None = None
    max_queries_per_platform: int | None = Field(None, ge=1)
    # YouTube Data API: units we allow ourselves per quota day, and how long cached results stay valid.
    youtube_daily_quota_units: int = Field(9000, ge=101, le=1_000_000)
    cache_days: float = Field(30, ge=0)
    # Bilibili has no official search API; this searches it through yt-dlp, separately from the global
    # fallback above (which stays off). Searching is not fetching: fetching needs its own authorization.
    bilibili_ytdlp_search: bool = False
    # Skip a query a platform has already answered badly: it returned at least `min_results_to_judge`
    # results and fewer than `min_query_yield` of them fit the category by title and description.
    skip_low_yield_queries: bool = True
    min_query_yield: float = Field(0.05, ge=0, le=1)
    min_results_to_judge: int = Field(30, ge=1)
    # YouTube: words added as -word to a query, in these categories only; cached results are filtered
    # locally so they cost no quota.
    youtube_exclude_terms: list[str] = Field(default_factory=list)
    youtube_exclude_categories: list[str] = Field(
        default_factory=lambda: ["cctv_weapon_positive", "cctv_hard_negative"])
    # Extra searches per query, each its own 100 quota units: keys regionCode, relevanceLanguage,
    # publishedAfter, publishedBefore. Empty means one search per query.
    youtube_variants: list[dict[str, str]] = Field(default_factory=list)
    # Channels (UC... ids or @handles) whose recent uploads are listed, about 2 units per 50 videos.
    youtube_channels: list[str] = Field(default_factory=list)
    youtube_channel_videos: int = Field(100, ge=1, le=200)
    # Vimeo: restrict search to a Creative Commons license filter. None searches everything.
    vimeo_license_filter: str | None = None

    @field_validator("vimeo_license_filter")
    @classmethod
    def _vimeo_filter(cls, v: str | None) -> str | None:
        allowed = {None, "CC", "CC0", "CC-BY", "CC-BY-SA", "CC-BY-ND", "CC-BY-NC", "CC-BY-NC-SA", "CC-BY-NC-ND"}
        if v not in allowed:
            raise ValueError(f"vimeo_license_filter must be one of {sorted(x for x in allowed if x)}")
        return v


class RetryConfig(_Strict):
    max_attempts: int = Field(4, ge=1, le=10)
    base_seconds: float = Field(2, gt=0)
    max_seconds: float = Field(120, gt=0)
    jitter: bool = True


class AcquisitionConfig(_Strict):
    backends: dict[str, bool] = Field(
        default_factory=lambda: {"official_direct": True, "local_import": True, "ytdlp": False}
    )
    concurrency: int = Field(2, ge=1, le=8)
    rate_limit_per_minute: float = Field(6, gt=0)
    timeout_seconds: float = Field(600, gt=0)
    max_video_mb: float = Field(500, gt=0)
    # yt-dlp only: fetch just one clip of this many seconds, at most this height, so only the
    # bytes needed for frames come down. None fetches the whole video.
    ytdlp_clip_seconds: float | None = Field(240, gt=0)
    ytdlp_max_height: int = Field(480, ge=144, le=1080)
    min_duration_seconds: float = Field(3, ge=0)
    max_duration_seconds: float = Field(1800, gt=0)
    max_videos_per_run: int | None = Field(None, ge=1)
    # Source diversity: at most this many videos from one uploader. None disables the cap.
    max_videos_per_uploader: int | None = Field(2, ge=1)
    # Videos to hold per category. A category not listed is unlimited.
    max_videos_per_category: dict[str, int] = Field(default_factory=dict)
    # Usable (kept) frames wanted per category. When a category falls short, up to
    # `topup_rounds` extra rounds each fetch `topup_step` more videos for it.
    min_usable_frames_per_category: int = Field(50, ge=1)
    topup_rounds: int = Field(8, ge=0, le=40)
    topup_step: int = Field(3, ge=1, le=20)
    # Top-up never takes a category past this many videos, however short of frames it is.
    max_videos_hard_cap: int = Field(20, ge=1, le=200)
    # Download a candidate whose metadata only partly fits its category? Off: only full matches.
    allow_partial_category_match: bool = False
    # Keep the source video after its frames are extracted. Off: the video file is removed and the
    # record keeps the checksum, the time of removal and every frame's timestamp.
    retain_source_videos: bool = True

    @field_validator("max_videos_per_category")
    @classmethod
    def _per_category(cls, v: dict[str, int]) -> dict[str, int]:
        unknown = {c for c in v if not is_category(c)}
        if unknown or any(n < 0 for n in v.values()):
            raise ValueError(f"invalid per-category limits: {v}")
        return v
    retry: RetryConfig = Field(default_factory=RetryConfig)

    @field_validator("backends")
    @classmethod
    def _known_backends(cls, v: dict[str, bool]) -> dict[str, bool]:
        unknown = set(v) - set(KNOWN_BACKENDS)
        if unknown:
            raise ValueError(f"unknown backends: {sorted(unknown)}")
        return v


class ExtractionConfig(_Strict):
    mode: Literal["fixed", "scene", "motion"] = "fixed"
    interval_seconds: float = Field(2.0, gt=0)
    scene_threshold: float = Field(0.3, gt=0, lt=1)
    motion_threshold: float = Field(4.0, ge=0)
    motion_analysis_fps: float = Field(4, gt=0, le=30)
    image_format: Literal["jpg", "png"] = "jpg"
    jpeg_quality: int = Field(2, ge=1, le=31)
    max_side: int | None = Field(1280, ge=64)
    max_frames_per_video: int = Field(600, ge=1)
    max_frames_per_job: int = Field(50000, ge=1)
    segment_seconds: float = Field(120, gt=0)


class QualityConfig(_Strict):
    # Laplacian variance depends on content: a plain studio background or soft archive film scores
    # low while still being usable. 5 was chosen by viewing frames across score bands in a real run
    # (scores under 2 were black frames; frames from 5 up were all usable). The cctv value has not
    # been recalibrated.
    blur_min: dict[str, float] = Field(
        default_factory=lambda: {"cctv": 20, "ordinary_video": 5, "auxiliary_movie": 5}
    )
    brightness_min: float = Field(10, ge=0, le=255)
    brightness_max: float = Field(245, ge=0, le=255)
    contrast_min: float = Field(8, ge=0)
    min_height: dict[str, int] = Field(
        default_factory=lambda: {"cctv": 144, "ordinary_video": 240, "auxiliary_movie": 240}
    )

    @model_validator(mode="after")
    def _groups(self) -> "QualityConfig":
        for name, mapping in (("blur_min", self.blur_min), ("min_height", self.min_height)):
            missing = set(QUALITY_GROUPS) - set(mapping)
            extra = set(mapping) - set(QUALITY_GROUPS)
            if missing or extra:
                raise ValueError(f"{name} must have exactly the keys {QUALITY_GROUPS}")
        if self.brightness_min >= self.brightness_max:
            raise ValueError("brightness_min must be below brightness_max")
        return self


class EmbeddingConfig(_Strict):
    enabled: bool = False
    backend: Literal["descriptor", "open_clip"] = "descriptor"
    model: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    min_cosine: float = Field(0.95, gt=0, le=1)


class DedupConfig(_Strict):
    phash_max_distance: int = Field(6, ge=0, le=31)
    temporal_min_gap_seconds: float = Field(2, ge=0)
    temporal_phash_distance: int = Field(10, ge=0, le=63)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


class ScreeningConfig(_Strict):
    enabled: bool = False
    model_path: Path | None = None
    confidence: float = Field(0.25, gt=0, lt=1)
    device: str = "auto"
    # Scene relevance: keep only frames where the screening model sees a person
    # (or a potential-weapon object). Other frames are set aside, never deleted.
    keep_only_frames_with_person: bool = False
    # A second detector's opinion on the kept frames (stored apart from the primary detections),
    # and the YouTube-GDD benchmark report of the primary detector, copied into the dataset reports.
    second_opinion_model_path: Path | None = None
    benchmark_report: Path | None = None
    # A broad detector that vetoes weapon boxes lying on something it recognises as another object
    # (a jet, a camera, a hat). Its confidence and box overlap are the thresholds for a veto.
    # Folder of YouTube-GDD (images/ and labels/), used to score the detector on its held-out test split.
    benchmark_images_root: Path | None = None
    # CCTV categories only: set aside frames that do not look like camera footage (studio, mugshot,
    # title card, product shot), scored by CLIP zero-shot. A rule, not a label.
    scene_gate_enabled: bool = False
    scene_gate_threshold: float = Field(0.7, gt=0, lt=1)
    scene_gate_model: str = "ViT-B-32"
    scene_gate_pretrained: str = "laion2b_s34b_b79k"
    # CCTV weapon-positive only: a frame whose only gun boxes each cover more than this fraction of the
    # picture, with no person detected, is the detector reacting to a whole scene. None disables.
    cctv_max_gun_box_fraction: float | None = Field(0.4, gt=0, le=1)
    veto_model_path: Path | None = None
    veto_confidence: float = Field(0.5, gt=0, lt=1)
    veto_iou: float = Field(0.5, gt=0, le=1)
    # Stricter: in weapon-positive and movie categories, keep only frames where the model
    # saw a weapon-class object. Detectors miss weapons, so this drops useful frames too.
    require_weapon_object_in_weapon_categories: bool = False


class RankingConfig(_Strict):
    ideal_duration_seconds: tuple[float, float] = (10, 600)
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "relevance": 0.25,
            "concepts": 0.30,
            "category_fit": 0.10,
            "duration": 0.10,
            "resolution": 0.05,
            "license": 0.10,
            "diversity": 0.10,
        }
    )

    @field_validator("weights")
    @classmethod
    def _weights(cls, v: dict[str, float]) -> dict[str, float]:
        allowed = {"relevance", "concepts", "category_fit", "duration", "resolution", "license", "diversity"}
        if set(v) - allowed:
            raise ValueError(f"unknown ranking weights: {sorted(set(v) - allowed)}")
        if any(w < 0 for w in v.values()) or sum(v.values()) <= 0:
            raise ValueError("ranking weights must be non-negative and not all zero")
        return v


class ToolsConfig(_Strict):
    ffmpeg: str | None = None
    ffprobe: str | None = None


class Config(_Strict):
    storage: StorageConfig
    platforms: dict[str, PlatformConfig] = Field(
        default_factory=lambda: {p: PlatformConfig() for p in KNOWN_PLATFORMS}
    )
    search: SearchConfig = Field(default_factory=SearchConfig)
    acquisition: AcquisitionConfig = Field(default_factory=AcquisitionConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    screening: ScreeningConfig = Field(default_factory=ScreeningConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    queries_file: str | None = None
    queries: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("platforms")
    @classmethod
    def _platforms(cls, v: dict[str, PlatformConfig]) -> dict[str, PlatformConfig]:
        unknown = set(v) - set(KNOWN_PLATFORMS)
        if unknown:
            raise ValueError(f"unknown platforms: {sorted(unknown)}")
        return v

    @field_validator("queries")
    @classmethod
    def _queries(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        unknown = {c for c in v if not is_category(c)}
        if unknown:
            raise ValueError(f"unknown query categories: {sorted(unknown)}")
        for cat, items in v.items():
            if any(not isinstance(q, str) or not q.strip() for q in items):
                raise ValueError(f"empty query in category {cat}")
        return v

    def platform_enabled(self, name: str) -> bool:
        p = self.platforms.get(name)
        return bool(p and p.enabled)


def _read_yaml(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    """Load and validate a config file. Fails before any work starts if invalid."""
    path = Path(path)
    data = _read_yaml(path)
    if overrides:
        data = _deep_merge(data, overrides)
    qfile = data.get("queries_file")
    if qfile and not data.get("queries"):
        data["queries"] = _read_yaml((path.parent / qfile).resolve())
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        lines = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ConfigError("invalid configuration:\n  " + "\n  ".join(lines)) from exc


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


# --- secrets --------------------------------------------------------------

_SECRET_NAMES = ("YOUTUBE_API_KEY", "VIMEO_ACCESS_TOKEN", "PIXABAY_API_KEY")


def load_secrets(env_file: str | Path | None = None) -> dict[str, str]:
    """Read only the named platform credentials. Values are registered for log redaction."""
    found: dict[str, str] = {}
    if env_file is not None and Path(env_file).is_file():
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name, value = name.strip(), value.strip().strip("\"'")
            if name in _SECRET_NAMES and value:
                found[name] = value
    for name in _SECRET_NAMES:
        value = os.environ.get(name)
        if value:
            found[name] = value
    for value in found.values():
        register_secret(value)
    return found


# --- external tools -------------------------------------------------------


def find_tool(name: str, configured: str | None = None) -> str | None:
    """Locate ffmpeg/ffprobe: config, PATH, then the winget install locations."""
    if configured:
        return configured if Path(configured).is_file() else None
    found = shutil.which(name)
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA")
    if local:
        link = Path(local) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if link.is_file():
            return str(link)
        pattern = str(
            Path(local) / "Microsoft" / "WinGet" / "Packages" / "Gyan.FFmpeg*" / "**" / "bin" / f"{name}.exe"
        )
        hits = sorted(glob.glob(pattern, recursive=True))
        if hits:
            return hits[-1]
    return None
