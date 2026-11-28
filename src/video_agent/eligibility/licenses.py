"""License normalisation and the license table.

A license covers copyright only. It says nothing about the privacy of people
in the footage, and nothing about a platform's download rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType

from ..models import GRANTED, UNKNOWN


@dataclass(frozen=True)
class LicenseTerms:
    content_permission: str
    usage_restriction: str | None
    share_alike: bool


LICENSE_TABLE = MappingProxyType(
    {
        "cc0": LicenseTerms(GRANTED, "none", False),
        "public_domain": LicenseTerms(GRANTED, "none", False),
        "cc_by": LicenseTerms(GRANTED, "none", False),
        "cc_by_sa": LicenseTerms(GRANTED, "share_alike", True),
        "cc_by_nc": LicenseTerms(GRANTED, "private_research_only", False),
        "cc_by_nc_sa": LicenseTerms(GRANTED, "private_research_only", True),
        # No-derivatives: extracted frames may count as derivatives.
        "cc_by_nd": LicenseTerms(UNKNOWN, None, False),
        "cc_by_nc_nd": LicenseTerms(UNKNOWN, None, False),
        # Pixabay Content License: free to use, but its content may not be redistributed stand-alone.
        # It covers copyright only; entered here as private research only.
        "pixabay_license": LicenseTerms(GRANTED, "private_research_only", False),
        "platform_standard": LicenseTerms(UNKNOWN, None, False),
        "unknown": LicenseTerms(UNKNOWN, None, False),
    }
)

_VIMEO = {
    "cc0": "cc0",
    "by": "cc_by",
    "by-sa": "cc_by_sa",
    "by-nc": "cc_by_nc",
    "by-nc-sa": "cc_by_nc_sa",
    "by-nd": "cc_by_nd",
    "by-nc-nd": "cc_by_nc_nd",
}

# PeerTube licence ids: 1 BY, 2 BY-SA, 3 BY-ND, 4 BY-NC, 5 BY-NC-SA, 6 BY-NC-ND, 7 public domain dedication.
_PEERTUBE = {"1": "cc_by", "2": "cc_by_sa", "3": "cc_by_nd", "4": "cc_by_nc", "5": "cc_by_nc_sa",
             "6": "cc_by_nc_nd", "7": "cc0"}

# Wikimedia Commons machine-readable codes, e.g. "cc-by-sa-4.0", "cc-by-3.0-de", "cc0", "pd".
_COMMONS = re.compile(r"^cc-by(-nc)?(-sa|-nd)?-\d\.\d(-[a-z]{2,5})?$")


def normalize_license(platform: str, raw: str | None) -> str:
    """Map a platform-reported license string to a table key.

    Matching is exact per platform. Anything unrecognised is `unknown`;
    nothing is inferred from titles or descriptions.
    """
    if raw is None:
        return "platform_standard" if platform == "vimeo" else "unknown"
    if not isinstance(raw, str):
        return "unknown"
    value = raw.strip()
    if platform == "youtube":
        if value == "youtube":
            return "platform_standard"
        # `creativeCommon` does not name a variant. It stays unknown until the
        # variant is confirmed (see docs/platform_matrix.md).
        return "unknown"
    if platform == "vimeo":
        return _VIMEO.get(value, "unknown")
    if platform == "pixabay":
        return "pixabay_license" if value.lower() == "pixabay content license" else "unknown"
    if platform == "peertube":
        return _PEERTUBE.get(value, "unknown")
    if platform == "wikimedia_commons":
        code = value.lower()
        if code == "cc0":
            return "cc0"
        if code == "pd":
            return "public_domain"
        match = _COMMONS.match(code)
        if not match:
            return "unknown"
        nc, tail = match.group(1), match.group(2)
        key = "cc_by" + ("_nc" if nc else "") + {"-sa": "_sa", "-nd": "_nd", None: ""}[tail]
        return key if key in LICENSE_TABLE else "unknown"
    return "unknown"


# Most specific first: a BY-NC-ND text also contains the words of plain BY.
_TEXT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cc0", ("cc0 1.0 universal", "creative commons zero", "publicdomain/zero/")),
    ("cc_by_nc_nd", ("attribution-noncommercial-noderivatives", "attribution-noncommercial-noderivs",
                     "licenses/by-nc-nd/")),
    ("cc_by_nc_sa", ("attribution-noncommercial-sharealike", "licenses/by-nc-sa/")),
    ("cc_by_nc", ("attribution-noncommercial", "licenses/by-nc/")),
    ("cc_by_nd", ("attribution-noderivatives", "attribution-noderivs", "licenses/by-nd/")),
    ("cc_by_sa", ("attribution-sharealike", "licenses/by-sa/")),
    ("cc_by", ("creative commons attribution", "attribution 4.0 international", "attribution 3.0",
               "attribution 2.0", "licenses/by/")),
    ("public_domain", ("public domain mark", "publicdomain/mark/")),
)


def detect_license_from_text(text: str | None) -> str:
    """Identify a Creative Commons license from its stored text or deed URL.

    Returns a license-table key, or `unknown` when the text names no recognised
    license. Only fixed phrases are matched; nothing is guessed.
    """
    if not text or not isinstance(text, str):
        return "unknown"
    lowered = re.sub(r"\s+", " ", text.lower().replace("‐", "-").replace("‑", "-")
                     .replace("–", "-").replace("non-commercial", "noncommercial")
                     .replace("no derivatives", "noderivatives").replace("share alike", "sharealike"))
    for key, phrases in _TEXT_PATTERNS:
        if any(phrase in lowered for phrase in phrases):
            return key
    return "unknown"


def terms_for(license_normalized: str | None) -> LicenseTerms:
    return LICENSE_TABLE.get(license_normalized or "unknown", LICENSE_TABLE["unknown"])
