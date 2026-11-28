"""Which acquisition methods each platform's terms permit.

This table lives in code. Configuration cannot change it, and enabling a
backend in configuration is not consulted here.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..models import NOT_PERMITTED, UNKNOWN

POLICY_VERSION = "2026-10-13.1"

# Registry status values
PERMITTED_WITH_EVIDENCE = "permitted_with_evidence"

METHODS = ("official_direct", "local_import", "ytdlp")


@dataclass(frozen=True)
class RegistryEntry:
    status: str  # permitted_with_evidence | not_permitted | unknown
    basis: str
    requires: tuple[str, ...] = ()  # evidence types that satisfy permitted_with_evidence


REGISTRY = MappingProxyType(
    {
        ("youtube", "ytdlp"): RegistryEntry(
            NOT_PERMITTED,
            "YouTube Terms of Service prohibit downloading except through features the service "
            "provides or with prior written permission.",
        ),
        ("vimeo", "official_direct"): RegistryEntry(
            UNKNOWN,
            "The Vimeo API may return download links for uploader-enabled downloads; the conditions "
            "and API terms are not yet verified.",
        ),
        ("vimeo", "ytdlp"): RegistryEntry(NOT_PERMITTED, "Not a platform-provided download feature."),
        ("bilibili", "ytdlp"): RegistryEntry(
            NOT_PERMITTED, "No platform-provided download mechanism for third parties is known."
        ),
        ("internet_archive", "official_direct"): RegistryEntry(
            PERMITTED_WITH_EVIDENCE,
            "The Internet Archive issues a download link for each public file of an item; reuse is "
            "governed by the item's own license.",
            requires=("platform_official_download",),
        ),
        ("wikimedia_commons", "official_direct"): RegistryEntry(
            PERMITTED_WITH_EVIDENCE,
            "Wikimedia Commons serves original files for download and reuse under each file's license.",
            requires=("platform_official_download",),
        ),
        ("pixabay", "official_direct"): RegistryEntry(
            PERMITTED_WITH_EVIDENCE,
            "The Pixabay API returns a download address for each video; reuse is governed by the "
            "Pixabay Content License, which forbids redistributing the content stand-alone.",
            requires=("platform_official_download",),
        ),
        ("pixabay", "ytdlp"): RegistryEntry(NOT_PERMITTED, "Not a platform-provided download feature."),
        ("peertube", "official_direct"): RegistryEntry(
            PERMITTED_WITH_EVIDENCE,
            "A PeerTube instance serves file download addresses through its API for videos whose "
            "uploader left downloads enabled; reuse is governed by each video's licence.",
            requires=("platform_official_download",),
        ),
        ("peertube", "ytdlp"): RegistryEntry(NOT_PERMITTED, "Not a platform-provided download feature."),
        ("frame_set", "local_import"): RegistryEntry(
            PERMITTED_WITH_EVIDENCE,
            "An existing frame set already held by the operator; its stored license text is the evidence.",
            requires=("stored_license_text",),
        ),
        ("local", "local_import"): RegistryEntry(
            PERMITTED_WITH_EVIDENCE,
            "The file does not come from a platform; it is supplied by the rights holder or the operator.",
            requires=("rights_holder_supplied_file", "own_content"),
        ),
    }
)


def methods_for(platform: str) -> list[tuple[str, RegistryEntry]]:
    return [(method, entry) for (plat, method), entry in REGISTRY.items() if plat == platform]
