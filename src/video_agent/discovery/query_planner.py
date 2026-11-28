"""Turn a natural-language query into concept groups, boolean search strings, and a category check.

Why this exists: a long query such as "CCTV surveillance footage person carrying
rifle" requires every word to match on some platforms, so it returns almost
nothing, and on others it returns videos that match only half the idea. The
planner splits a query into the concepts it contains (footage type, weapon,
carried object, movie) and searches for those concepts with synonyms.

The category check compares a result's own title, description and tags with what
its category requires. It is a metadata check. It is not visual verification;
the frames are checked separately by the detector.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from ..models import is_topic

KINDS = ("footage", "weapon", "carried", "movie")
# Kinds that are only used to exclude a result: no category wants a video game or an adult film.
EXCLUDE_KINDS = ("synthetic", "adult", "product")
ALL_KINDS = KINDS + EXCLUDE_KINDS

# family -> (kind, terms). A query triggers a family when it contains any term.
# Body-worn and dash cameras are deliberately not "footage": the categories are CCTV and security cameras.
FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    # Bare "surveillance" is not here: "online surveillance" and "mass surveillance" are not cameras.
    "footage": ("footage", (
        "cctv", "closed circuit", "security camera", "security cameras", "security cam", "security footage",
        "surveillance camera", "surveillance cameras", "surveillance cam", "surveillance video",
        "surveillance footage", "surveillance tape", "night vision", "nightvision", "doorbell camera",
        "ip camera", "traffic camera", "caught on camera", "security video", "ring camera", "nest camera",
        "store camera", "surveillance video", "camera footage", "street camera",
        # Spanish, Portuguese, Turkish, Hindi, Bengali, Arabic, Chinese
        "cámara de seguridad", "camara de seguridad", "cámaras de seguridad", "cámara de vigilancia",
        "video de vigilancia", "câmera de segurança", "câmeras de segurança", "camera de seguranca",
        "imagens de segurança", "güvenlik kamerası", "güvenlik kamerası görüntüleri", "सीसीटीवी",
        "सीसीटीवी फुटेज", "সিসিটিভি", "সিসিটিভি ফুটেজ", "كاميرا مراقبة", "كاميرات المراقبة", "监控视频",
        "监控录像", "监控画面", "监控")),
    "synthetic": ("synthetic", (
        "gameplay", "playthrough", "walkthrough", "video game", "let's play", "lets play", "capcut", "template",
        "minecraft", "fortnite", "roblox", "call of duty", "cartoon", "anime", "animated", "animation",
        "3d render", "sega", "nintendo", "playstation", "xbox")),
    "adult": ("adult", (
        "exploitation film", "erotic", "nude", "nudity", "naked", "sexy", "xxx", "porn", "adult film",
        "sex scene", "striptease", "softcore")),
    # Product reviews, set-up guides and vendor demos: they show cameras and phones, not incidents.
    "product": ("product", (
        "unboxing", "unbox", "review", "reviews", "installation", "how to install", "set up", "setup",
        "eufy", "eufycam", "arlo", "wyze", "reolink", "blink", "ring doorbell", "nest cam", "camera system",
        "detection software", "ai gun detection", "weapon detection", "gun detection", "live demo",
        "fake camera", "dummy camera", "teardown", "what's inside", "ways to", "how to view", "upgrade",
        "ai powered", "motion detection", "product link", "comparison", "explained", "camera types",
        "system integration", "security solutions", "pricing")),
    "rifle": ("weapon", (
        "rifle", "rifles", "carbine", "long gun", "ar-15", "ar15", "ak-47", "ak47", "assault rifle", "sniper")),
    "handgun": ("weapon", ("handgun", "handguns", "pistol", "pistols", "revolver", "sidearm", "hand gun")),
    "shotgun": ("weapon", ("shotgun", "shotguns")),
    "knife": ("weapon", ("knife", "knives", "machete", "dagger")),
    "weapon": ("weapon", (
        "weapon", "weapons", "firearm", "firearms", "gun", "guns", "armed", "gunman", "gunmen",
        "marksmanship", "small arms", "gunfight", "shootout", "massacre", "shooter", "shooters",
        "mass shooting", "school shooting", "active shooter", "gunfire", "gunshot", "gunshots", "stabbing",
        "shooting", "shoots", "opens fire", "open fire",
        "robo armado", "asalto armado", "hombre armado", "arma de fuego", "pistola", "assalto à mão armada",
        "homem armado", "arma de fogo", "silahlı", "silahlı soygun", "tabanca", "बंदूक", "हथियारबंद",
        "पिस्तौल", "অস্ত্রধারী", "বন্দুক", "পিস্তল", "مسلح", "سطو مسلح", "مسدس", "持枪", "枪击", "抢劫", "持刀")),
    "umbrella": ("carried", ("umbrella", "umbrellas", "parasol")),
    "stick": ("carried", ("walking stick", "cane", "hiking pole", "trekking pole")),
    "pipe": ("carried", ("pipe", "rod", "pole", "metal bar", "long object", "long pipe")),
    "tripod": ("carried", ("tripod", "monopod")),
    "phone": ("carried", ("mobile phone", "cell phone", "cellphone", "smartphone", "phone")),
    "handheld": ("carried", (
        "broom", "mop", "crutch", "crutches", "selfie stick", "guitar", "guitar case", "skateboard", "flashlight",
        "drill", "microphone", "camera tripod", "rolled carpet", "branch", "bag", "backpack")),
    "tools": ("carried", ("tool", "tools", "toolbox", "hammer", "wrench", "shovel", "ladder", "power tool")),
    "sports": ("carried", (
        "sports equipment", "golf club", "golf clubs", "putter", "putters", "baseball bat", "hockey stick", "tennis racket",
        "fishing rod", "skis", "cricket bat")),
    "movie": ("movie", (
        "movie", "movies", "film", "films", "cinema", "feature film", "motion picture", "trailer",
        "action movie", "hollywood")),
}

# A "training film" is a kind of footage, not a movie; so is a film gauge.
_NOT_MOVIE = re.compile(
    r"\b(?:training|instructional|educational|safety|army|navy|military|documentary|newsreel)\s+films?\b"
    r"|\b\d+\s?mm\s+film\b|\bfilm\s+(?:bulletin|footage|stock|strip)\b", re.I)

# What each category needs from a result's metadata.
CATEGORY_RULES: dict[str, dict[str, tuple[str, ...]]] = {
    # The weapon has to be named in the title or the first words of the description, not only in tags.
    "cctv_weapon_positive": {"require": ("footage", "weapon"), "optional": (), "lead_required": ("weapon",),
                             "lead_firearms_only": True, "forbid": ("movie", "synthetic", "adult", "product")},
    "ordinary_weapon_positive": {"require": ("weapon",), "optional": (),
                                 "forbid": ("movie", "synthetic", "adult")},
    "cctv_hard_negative": {"require": ("footage",), "optional": ("carried",), "lead_required": ("footage",),
                           "forbid": ("weapon", "movie", "synthetic", "adult", "product")},
    "ordinary_hard_negative": {"require": ("carried",), "optional": (),
                               "forbid": ("weapon", "movie", "synthetic", "adult")},
    "auxiliary_movie": {"require": ("movie", "weapon"), "optional": (), "forbid": ("synthetic", "adult")},
    "ambiguous_toy_weapon": {"require": (), "optional": (), "forbid": ("synthetic", "adult")},
}

# Words that carry no search value in any query.
_STOP = frozenset("a an the of in on at with and or for to is are".split())


def _quote(term: str) -> str:
    return f'"{term}"' if re.search(r"[\s-]", term) else term


def _norm(text: str) -> str:
    """Lower-case with hyphens and underscores as spaces, so "night-vision" matches "night vision"."""
    return re.sub(r"[-_]+", " ", text.lower())


# Weapon words in senses that are not a hand-held weapon.
_NOT_WEAPON = re.compile(
    r"\bnuclear\b|\batomic\b|\bthermonuclear\b|\bchemical\b|\bbiological\b|\bmass destruction\b|\bcyber\b"
    r"|\bweapons? systems?\b|\bweapons? programs?\b|\bhiroshima\b|\bnagasaki\b", re.I)
_KNIFE_TERMS = re.compile(r"\b(?:knife|knives|knifepoint|knife point|stab|stabs|stabbed|stabbing|machete|dagger|sword)\b", re.I)
_GENERIC_WEAPON = re.compile(r"\bweapons?\b", re.I)
# Toy, airsoft and replica guns: a detector sees a weapon, a person would not call it one.
_TOY_WEAPON = re.compile(
    r"\bairsoft(?:ing)?\b|\btoy (?:gun|guns|pistol|pistols|rifle|rifles|weapon|weapons|firearm|knife)\b"
    r"|\bnerf\b|\bwater (?:gun|guns|pistol|pistols)\b|\bsquirt guns?\b|\bcap guns?\b|\bgel blasters?\b"
    r"|\bpaintball\b|\bbb guns?\b|\bpellet guns?\b|\blaser tag\b|\bfake (?:gun|guns|pistol|weapon)\b"
    r"|\b(?:replica|prop|imitation) (?:gun|guns|pistol|pistols|rifle|firearm|weapon|weapons)\b", re.I)


def toy_weapon_in_text(text: str | None) -> bool:
    """True when the text names a toy, airsoft, replica or prop gun."""
    return bool(text) and bool(_TOY_WEAPON.search(_norm(text)))
# "CCTV" is also a Chinese state broadcaster and the name of community TV studios: not camera footage.
_NOT_FOOTAGE = re.compile(
    r"\bcctv[\s:-]*(?:studio|studios|station|news|america|\d{1,2}|english|channel|network|tv|program|programme)\b"
    r"|\bcctv\s+(?:and\s+)?community\b|\bcommunity\s+(?:media|tv|television)\b|\bmedia\s+tools\b", re.I)
# "gun" in a title or tool name that is not a firearm ("Top Gun" is a film about jets).
_NOT_GUN = re.compile(
    r"\btop gun\b|\bglue guns?\b|\bnail guns?\b|\bstaple guns?\b|\bspray guns?\b|\bheat guns?\b"
    r"|\bwater guns?\b|\bnerf\b|\bray guns?\b|\bgun metal\b", re.I)


_CJK = re.compile("[\u3040-\u30ff\u3400-\u9fff]")


def _term_regex(term: str) -> str:
    """One term as a pattern. Chinese and Japanese have no spaces, so they match as substrings; other
    scripts need a boundary, and \\b is wrong for scripts whose words end in a combining mark."""
    if _CJK.search(term):
        return re.escape(term)
    return r"(?<!\w)" + re.escape(term) + r"(?!\w)"


@lru_cache(maxsize=None)
def _kind_pattern(kind: str) -> re.Pattern[str]:
    terms = sorted({_norm(t) for k, ts in FAMILIES.values() if k == kind for t in ts}, key=len, reverse=True)
    return re.compile("|".join(_term_regex(t) for t in terms), re.I)


@lru_cache(maxsize=None)
def _family_pattern(family: str) -> re.Pattern[str]:
    terms = sorted((_norm(t) for t in FAMILIES[family][1]), key=len, reverse=True)
    return re.compile("|".join(_term_regex(t) for t in terms), re.I)


def strong_text(title: str | None, description: str | None) -> str:
    """The part of the metadata that says what a video is: title, tags, and the start of the description.

    A long description can mention anything (a security tutorial's description mentions
    surveillance), so a concept only counts as the subject when it is in this part.
    """
    desc = description or ""
    head, _, tags = desc.partition("Tags:")
    return f"{title or ''} {head[:200]} {tags}".strip()


def kinds_in_text(text: str | None) -> frozenset[str]:
    """Which concept kinds a piece of metadata mentions."""
    if not text:
        return frozenset()
    found = set()
    text = _norm(text)
    for kind in ALL_KINDS:
        scan = text
        if kind == "footage":
            scan = _NOT_FOOTAGE.sub(" ", text)
        elif kind == "movie":
            scan = _NOT_MOVIE.sub(" ", text)
        elif kind == "weapon":
            scan = _NOT_GUN.sub(" ", text)
            if _NOT_WEAPON.search(text):
                # A nuclear, chemical or systems context: the bare word "weapon(s)" is not a hand-held
                # weapon. Firearm and knife words still count.
                scan = _GENERIC_WEAPON.sub(" ", scan)
        if _kind_pattern(kind).search(scan):
            found.add(kind)
    return frozenset(found)


@dataclass(frozen=True)
class QueryPlan:
    query: str
    families: tuple[str, ...]
    kinds: tuple[str, ...]
    content_tokens: tuple[str, ...]


def plan_query(query: str) -> QueryPlan:
    text = _NOT_MOVIE.sub(" ", _norm(query or ""))
    families = tuple(f for f in FAMILIES if _family_pattern(f).search(text))
    kinds = tuple(k for k in KINDS if any(FAMILIES[f][0] == k for f in families))
    tokens = tuple(dict.fromkeys(
        t for t in re.findall(r"[a-z0-9][a-z0-9-]+", (query or "").lower()) if t not in _STOP and len(t) > 2))
    return QueryPlan(query, families, kinds, tokens)


def _group_terms(plan: QueryPlan, kind: str) -> list[str]:
    seen: list[str] = []
    for f in plan.families:
        if FAMILIES[f][0] == kind:
            for t in FAMILIES[f][1]:
                if t not in seen:
                    seen.append(t)
    return seen


# --- free-text topics -------------------------------------------------------

# Words that describe the request, not what should be in the video.
_TOPIC_FILLER = _STOP | frozenset(
    "i me my we our you want wants need needs find get give show make create please some any all from by "
    "about into dataset datasets data video videos footage clip clips image images frame frames photo photos "
    "picture pictures that this these those which who not be do does can should would could like related "
    "query queries".split())

# Only unmistakable request wording: "show jumping" or "build a house" are subjects and stay whole.
_REQUEST_LEAD = re.compile(
    r"^\s*(?:please\s+)?(?:(?:i|we)\s+(?:want|need|would\s+like)(?:\s+to\s+(?:get|find|make|build|create|collect))?\s+"
    r"|(?:find|get|give|show)\s+me\s+"
    r"|(?:find|get|make|build|create|collect|search\s+for)\s+(?=(?:(?:a|an|the)\s+)?(?:(?:image|video|frame)\s+)?data\s?set))",
    re.I)
_DATASET_LEAD = re.compile(r"^\s*(?:(?:a|an|the)\s+)?(?:(?:image|video|frame)\s+)?data\s?set\s+(?:of|for|about|on|with)\s+",
                           re.I)
_DATASET_TAIL = re.compile(r"\s+data\s?sets?\s*$", re.I)


def clean_query(text: str) -> str:
    """Drop request wording ("I want a dataset of ...") so only the subject is searched.

    Returns the text unchanged (apart from spacing) when nothing but request wording would remain.
    """
    original = " ".join((text or "").split())
    out = _REQUEST_LEAD.sub("", original)
    out = _DATASET_LEAD.sub("", out)
    out = _DATASET_TAIL.sub("", out).strip(" .,:;!?")
    return out or original


def _words(text: str) -> list[str]:
    """Lower-case words in any script. Punctuation and symbols separate them; combining marks stay."""
    cleaned = "".join(" " if unicodedata.category(c)[0] in "PSZC" else c for c in (text or "").casefold())
    return cleaned.split()


def _stem(word: str) -> str:
    """Enough to match plurals and -ing forms in English: "cars"/"car", "riding"/"ride"."""
    if not word.isascii():
        return word
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "zes")):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 2 and word[-1] == word[-2] and word[-1] not in "lsz":
            word = word[:-1]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def topic_terms(query: str) -> list[str]:
    """The words of a free-text query that a result should mention."""
    words = [w for w in _words(query) if len(w) > 1 or not w.isascii()]
    kept = [w for w in words if w not in _TOPIC_FILLER]
    return list(dict.fromkeys(kept or words))


def check_topic(query: str, text: str | None, strong: str | None = None) -> "CategoryCheck":
    """Compare a result's metadata with the words of a free-text query. Metadata only.

    "match" needs at least 60% of the query's words (rounded up) in the title, tags or start of the
    description; "partial" needs at least one. Adult results are always excluded, and games and
    animation are excluded unless the query asks for them.
    """
    terms = topic_terms(query)
    if not terms:
        return CategoryCheck("not_checked", 0.5, (), (), ())
    subject = strong if strong is not None else (text or "")
    have = {_stem(w) for w in _words(subject)}
    # Chinese and Japanese have no spaces between words, so they match as substrings.
    folded = subject.casefold()
    found = tuple(t for t in terms if (t in folded if _CJK.search(t) else _stem(t) in have))
    missing = tuple(t for t in terms if t not in found)
    asked = kinds_in_text(query)
    everywhere = kinds_in_text(text)
    conflicts = tuple(k for k in ("synthetic", "adult") if k in everywhere and (k == "adult" or k not in asked))
    if conflicts:
        return CategoryCheck("mismatch", 0.0, found, missing, conflicts)
    coverage = len(found) / len(terms)
    if len(found) >= max(1, math.ceil(0.6 * len(terms))):
        return CategoryCheck("match", round(0.8 + 0.2 * coverage, 3), found, missing, ())
    if found:
        return CategoryCheck("partial", round(0.4 * coverage, 3), found, missing, ())
    return CategoryCheck("mismatch", 0.0, found, missing, ())


def lucene_variants(query: str, category: str | None = None) -> list[str]:
    """Boolean search strings, strictest first.

    Strict: one OR-group of synonyms for every concept in the query, joined by
    AND. Relaxed (only when the strict form has more than one group): the object
    concepts alone, without the footage-type or movie group.
    """
    if is_topic(category):
        # A free-text topic is searched with its own words, not the weapon and camera synonym families.
        terms = topic_terms(query)[:6]
        if len(terms) > 1:
            return [" AND ".join(terms), " OR ".join(terms)]
        return terms
    plan = plan_query(query)
    groups = []
    for kind in KINDS:
        terms = _group_terms(plan, kind)
        if terms:
            groups.append("(" + " OR ".join(_quote(t) for t in terms) + ")")
    if not groups:
        tokens = list(plan.content_tokens)[:5]
        if not tokens:
            return []
        return [" AND ".join(tokens), " OR ".join(tokens)] if len(tokens) > 1 else [tokens[0]]
    variants = [" AND ".join(groups)]
    objects = [g for kind, g in zip([k for k in KINDS if _group_terms(plan, k)], groups)
               if kind in ("weapon", "carried")]
    if len(groups) > 1 and objects:
        relaxed = " AND ".join(objects)
        if relaxed != variants[0]:
            variants.append(relaxed)
    return variants


def short_queries(query: str, limit: int = 2, category: str | None = None) -> list[str]:
    """Two- or three-word concept queries for engines that need every word to match.

    "CCTV surveillance footage person carrying rifle" becomes "cctv rifle" (and
    "surveillance rifle"). Uses the words the query itself used, plus one alternate
    footage word. Returns [] when the query has no object concept to pair.
    """
    if is_topic(category):
        terms = topic_terms(query)
        return [" ".join(terms[:2])] if len(terms) > 2 else []
    text = _NOT_MOVIE.sub(" ", _norm(query or ""))
    plan = plan_query(query)

    def surface(family: str) -> str | None:
        m = _family_pattern(family).search(text)
        return m.group(0).lower() if m else None

    anchors = [w for f in plan.families if FAMILIES[f][0] in ("footage", "movie") and (w := surface(f))]
    objects = [w for f in plan.families if FAMILIES[f][0] in ("weapon", "carried") and (w := surface(f))]
    if not objects:
        return []
    out: list[str] = []
    if anchors:
        out.append(f"{anchors[0]} {objects[0]}")
        alt = {"cctv": "surveillance", "surveillance": "cctv", "movie": "film", "film": "movie"}.get(anchors[0])
        if alt and limit > 1:
            out.append(f"{alt} {objects[0]}")
    else:
        out.append(objects[0])
    return list(dict.fromkeys(out))[:limit]


@dataclass(frozen=True)
class CategoryCheck:
    verdict: str            # match | partial | mismatch | not_checked
    score: float            # 0..1, used in ranking
    found: tuple[str, ...]
    missing: tuple[str, ...]
    conflicts: tuple[str, ...]

    def describe(self) -> str:
        parts = []
        if self.found:
            parts.append("mentions " + ", ".join(self.found))
        if self.missing:
            parts.append("does not mention " + ", ".join(self.missing))
        if self.conflicts:
            parts.append("conflicts: mentions " + ", ".join(self.conflicts))
        return "; ".join(parts) or "no concepts found"


def check_category(category: str, text: str | None, strong: str | None = None,
                   lead: str | None = None, query: str | None = None) -> CategoryCheck:
    """Compare a result's metadata with what its category requires. Metadata only.

    `text` is everything known about the result. `strong` is the part that states the
    subject (see strong_text); required concepts must appear there to count as a full
    match, while a conflicting concept anywhere in `text` is disqualifying.
    """
    if is_topic(category) and query is not None:
        return check_topic(query, text, strong)
    rule = CATEGORY_RULES.get(category)
    if rule is None:
        return CategoryCheck("not_checked", 0.5, (), (), ())
    everywhere = kinds_in_text(text)
    present = kinds_in_text(strong) if strong is not None else everywhere
    conflicts = tuple(k for k in rule["forbid"] if k in everywhere)
    found = tuple(k for k in rule["require"] + rule["optional"] if k in present)
    missing = tuple(k for k in rule["require"] if k not in present)
    if lead is not None:
        if rule.get("lead_firearms_only"):
            # The detector for this category finds firearms, not knives, so a knife or stabbing
            # title cannot be confirmed by it: leave those out of the title rule.
            lead = _KNIFE_TERMS.sub(" ", lead)
        lead_kinds = kinds_in_text(lead)
        missing = missing + tuple(k for k in rule.get("lead_required", ()) if k not in lead_kinds and k not in missing)
    if conflicts:
        return CategoryCheck("mismatch", 0.0, found, missing, conflicts)
    if not missing:
        optional = rule["optional"]
        bonus = 1.0 if not optional else sum(k in present for k in optional) / len(optional)
        return CategoryCheck("match", round(0.8 + 0.2 * bonus, 3), found, missing, ())
    got = len(rule["require"]) - len(missing)
    if got:
        return CategoryCheck("partial", round(0.4 * got / len(rule["require"]), 3), found, missing, ())
    return CategoryCheck("mismatch", 0.0, found, missing, ())
