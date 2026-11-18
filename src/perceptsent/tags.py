"""The perception tag map: raw label → lexical key → category → form option.

Why a map is needed
-------------------
PerceptSent annotators ticked perception options on a form and could add free
text.  37 form options hold 98% of all tag uses by people.  The 593-label
vocabulary of the workshop prompt, however, is every distinct string anyone
ever entered, so most of its entries are one-off free-text labels.  Models pick
those heavily ("Abandoned", "Calm environment", "Dark tones"), and two form
options are not even in the list verbatim ("Animals", "Bad weather").  Comparing
raw strings would therefore say more about spelling than about perception.

Four levels, from literal to interpreted
----------------------------------------
``raw``       the string as written
``lexical``   case, spacing, quotes and a trailing ``(Positive)``/``(Negative)``
              removed.  No judgement involved.
``category``  the perception the label expresses: one of the 37 form options or
              one of the extra categories below, for ideas the form lacks.
``form``      the form option, or None when the category is not on the form.
``form_rollup``  as ``form``, but a few extra categories are folded into their
              nearest form option (``ROLLUP``), which is a judgement call.

How a label gets its category, in this order
--------------------------------------------
1. ``data/perception_tag_overrides.csv`` — corrections made by hand.
2. Its lexical key is a form option.                          basis ``lexical``
3. ``SEMANTIC`` — assignments made by reading the label.      basis ``semantic``
4. ``RULES`` — the first keyword pattern that matches.        basis ``keyword``
5. Otherwise ``Other``.                                       basis ``unmapped``

**Status: draft.**  Steps 3 and 4 are one person's reading and have not been
checked by a second.  ``scripts/build_tag_map.py`` writes every label with its
category, basis and usage counts to ``data/perception_tag_map.csv``, sorted by
use, so the rows that matter can be reviewed; corrections go into the overrides
file.  Analyses report the literal levels beside the interpreted ones.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from perceptsent.data import ROOT

OVERRIDES_CSV = ROOT / "data" / "perception_tag_overrides.csv"
TAG_MAP_CSV = ROOT / "data" / "perception_tag_map.csv"

LEVELS = ("raw", "lexical", "category", "form", "form_rollup")

MIXED = "Mixed elements"
"""Short name of the form option 'It has positive and negative elements
(please indicate which in "Comments")'."""

FORM_OPTIONS = (
    "Nature", "Everyday image", "Colors", "Lack of Maintenance",
    "Pleasant environment", "Sky", "Art/Architecture", "Debris/Destruction",
    "Meaningless", "Trash", "Unpleasant colors", "Low resolution/quality",
    "Confusion", "Introspective", "Lack of colors", "Accident",
    "Leisure/Fun/Rest", "Bad weather", "Animals", "Violence", "Panoramic view",
    "Poverty", "Tourist Attractions", "Night Lights", "Sunrise/Sunset",
    "Pollution", "Organization", "Graffiti", MIXED, "Morbid", "Fire",
    "Happiness/Smiles", "Celebration", "Sports", "Negative text message",
    "Fireworks", "Positive text message",
)
"""The 37 options annotators ticked.  Identified from the data: every label used
at least 35 times by people; together they hold 98% of human tag uses."""

OTHER = "Other"

EXTRA_CATEGORIES = (
    "Abandonment", "Calm/Peaceful", "Emptiness/Isolation", "Dark tones", "Dirt",
    "Disorder", "Cleanliness/Order", "Police/Military", "Protest", "Danger",
    "Safety", "Traffic/Transport", "Construction/Work", "Industrial",
    "Urban environment", "Old/Historical", "Home/Nostalgia", "Good weather",
    "Lighting", "People", "Activity/Crowds", "Interesting", "Simplicity",
    "Closed/Narrow", "Atmosphere", "Texture/Materials", "Technology/Modernity",
    "Gloomy/Dull", "Photography/Composition", "Emergency/Disaster", OTHER,
)
"""Ideas that labels express and the form does not offer."""

CATEGORIES = FORM_OPTIONS + EXTRA_CATEGORIES

ROLLUP = {
    "Calm/Peaceful": "Pleasant environment",
    "Abandonment": "Lack of Maintenance",
    "Dirt": "Trash",
    "Disorder": "Confusion",
    "Cleanliness/Order": "Organization",
}
"""Extra category → nearest form option, used only by ``form_rollup``.  Each is
a judgement: "Confusion" and "Organization" read as the form's words for a
disorderly and an orderly scene (Portuguese "confusão" and "organização")."""


# ── Lexical level ─────────────────────────────────────────────────────────────

_VALENCE_SUFFIX = re.compile(r"\s*\((positive|negative)\)\s*$")


def lexical_key(label: str) -> str:
    """Normalise spelling without interpreting the label."""
    key = str(label).strip().lower()
    key = key.replace("“", '"').replace("”", '"').replace("’", "'")
    key = _VALENCE_SUFFIX.sub("", key)
    key = key.replace('"', "").replace("*", "")
    key = re.sub(r"\s*/\s*", "/", key)
    key = re.sub(r"\s*,\s*", ", ", key)
    key = re.sub(r"\s+", " ", key)
    return key.strip(" .")


_FORM_BY_KEY = {lexical_key(option): option for option in FORM_OPTIONS}
_FORM_BY_KEY[
    lexical_key('It has positive and negative elements (please indicate which in "Comments")')
] = MIXED


# ── Category level ────────────────────────────────────────────────────────────

SEMANTIC: dict[str, str] = {
    # Read one by one: labels with heavy use by people or models where a
    # keyword would mislead, or where no keyword applies.
    "animal": "Animals",
    "cute": "Animals",
    "maintenance": "Construction/Work",
    "construction/maintenance": "Construction/Work",
    "maintained": "Cleanliness/Order",
    "colorful wall paintings": "Art/Architecture",
    "great buildings. good weather": "Art/Architecture",
    "positive: architecture": "Art/Architecture",
    "architecture": "Art/Architecture",
    "pleasant urbanism": "Pleasant environment",
    "clear sky": "Sky",
    "smoke": "Pollution",
    "disrespect for the environment, human impact": "Pollution",
    "human impact": "Urban environment",
    "human impact, urbanization": "Urban environment",
    "damage": "Debris/Destruction",
    "broken item": "Debris/Destruction",
    "car crash": "Accident",
    "pileup/traffic": "Accident",
    "possibility of riots/violence": "Violence",
    "conflict, middle east": "Violence",
    "war": "Violence",
    "social inequality": "Poverty",
    "eerie and depressing": "Gloomy/Dull",
    "unpleasant scene": "Gloomy/Dull",
    "didn't arouse feelings": "Meaningless",
    "did not generate feelings": "Meaningless",
    "creating": OTHER,
    "path": "Urban environment",
    "outdoor scene": "Everyday image",
    "outdoor environment": "Everyday image",
    "indoor/outdoor scene, like a courtyard": "Everyday image",
    "the old and the new": "Old/Historical",
    "old world charm": "Old/Historical",
    "horizon, hope, direction": "Sky",
    "contrast, nature, modernity": MIXED,
    "apparently it's a historical piece": "Old/Historical",
    "appropriately it's a historical piece": "Old/Historical",
    "apparent it's a historical piece": "Old/Historical",
    "apparent historical piece": "Old/Historical",
    "people in a situation that doesn't seem to be positive": "People",
    "people in the image appear neutral": "People",
    "isolation, prison": "Emptiness/Isolation",
    "mask/disease": "Emergency/Disaster",
    "fun": "Leisure/Fun/Rest",
    "leisure": "Leisure/Fun/Rest",
    "funny": "Happiness/Smiles",
    "work place, organisation": "Cleanliness/Order",
    "organisation": "Cleanliness/Order",
    "industrialized/run down": "Lack of Maintenance",
    "narrow": "Closed/Narrow",
    "dry trees": "Nature",
    "trees - positive/cut wood - negative": MIXED,
}

RULES: tuple[tuple[str, str], ...] = (
    # First match wins, so the order resolves labels that fit two ideas.
    (MIXED, r"positive.*negative|negative.*positive|^positive:|^negative:"),
    ("Abandonment", r"abandon"),
    ("Lack of Maintenance", r"maintenance|decay|dilapidat|deteriorat|corro|rust|run[- ]?down|\bworn\b|neglect"),
    ("Calm/Peaceful", r"\bcalm|peaceful|serene|\bquiet|tranquil|relax"),
    ("Everyday image", r"everyday|\bdaily\b|\bcommon\b|normal (picture|activit)|ordinary|street shot|routine"),
    ("Emptiness/Isolation", r"absence of people|lack of people|no people|\bempty\b|isolat|lonel|vacan|lack of life|deserted"),
    ("Dark tones", r"\bdark|gloomy|lack of light|shadow"),
    ("Lack of colors", r"black and white|colou?rless|absence of colou?rs|lack of colou?rs|monochrom"),
    ("Unpleasant colors", r"unpleasant colou?rs"),
    ("Colors", r"colou?rful|saturated|vibrant|\bcolou?rs?\b"),
    ("Graffiti", r"graffiti"),
    ("Trash", r"trash|garbage|litter|rubbish"),
    ("Dirt", r"\bdirt"),
    ("Disorder", r"disorder|disorgani|\bmess\b|messy|chaos|chaotic|clutter|lack of organi"),
    ("Cleanliness/Order", r"\bclean|tidy|well[- ]kept|organi[sz]ed|orderly|\bneat\b"),
    ("Police/Military", r"police|\bcops?\b|militar|\barmy\b|\barmed\b|soldier|riot gear|arrest|custody|patrol"),
    ("Protest", r"protest|\briot|demonstrat|confrontation"),
    ("Violence", r"violen|weapon|\bguns?\b|\bcrime|\bwar\b|fight|attack"),
    ("Danger", r"danger|caution|hazard|\bfear|unsafe|threat"),
    ("Safety", r"\bsafe|security"),
    ("Accident", r"accident|\bcrash|collision"),
    ("Construction/Work", r"construct|\bwork|repair|engineering"),
    ("Industrial", r"industr|factory"),
    ("Old/Historical", r"\bold\b|histor|museum|ancient|heritage|antique"),
    ("Traffic/Transport", r"traffic|transport|vehicle|\bcars?\b|\btrain|locomotive|\bbus\b"),
    ("Urban environment", r"urban|\bcity|cityscape|street|\bbuildings?\b|\btown"),
    ("Home/Nostalgia", r"\bhome\b|nostalg|childhood"),
    ("Sunrise/Sunset", r"sunrise|sunset|\bdusk|\bdawn"),
    ("Good weather", r"sunny|good weather|\bsun\b|sunshine"),
    ("Bad weather", r"\brain|storm|flood|\bsnow|\bfog|overcast|bad weather"),
    ("Lighting", r"\blight(ing|s)?\b|well-lit|illuminat"),
    ("Sky", r"\bsky|\bclouds?\b|\bmoon\b|horizon"),
    ("Nature", r"nature|natural|green|\btrees?\b|forest|landscape|\bwater\b|\bsea\b|river|\blake|flower|\bplants?\b|mountain|garden|beach|autumn|winter|weeds"),
    ("Animals", r"animal|\bdogs?\b|\bcats?\b|\bbirds?\b|horse"),
    ("Activity/Crowds", r"activity|crowd|dynamism|\bbusy|lively"),
    ("People", r"people|person|children|\bkids?\b|\bhumans?\b|characters"),
    ("Interesting", r"interesting|curious|intrigu"),
    ("Simplicity", r"simpl|minimal"),
    ("Closed/Narrow", r"closed|narrow|tunnel|claustroph|confined"),
    ("Atmosphere", r"atmosphere|ambian?ce"),
    ("Texture/Materials", r"textur|concrete|\bstone|\bwood|brick"),
    ("Technology/Modernity", r"technolog|modern"),
    ("Gloomy/Dull", r"\bdull|boring|eerie|depress|spooky|\bsad\b|melanchol|bleak"),
    ("Photography/Composition", r"photo|perspective|symmetr|\bbalance|composition|bokeh|picturesque"),
    ("Art/Architecture", r"architect|\bart\b|artistic|sculpt|statue|monument"),
    ("Fire", r"\bfire\b|flames?\b|burn"),
    ("Poverty", r"povert|\bpoor\b|inequalit|homeless"),
    ("Pollution", r"pollut|smog|deforest"),
    ("Tourist Attractions", r"touris|attraction|landmark"),
    ("Leisure/Fun/Rest", r"leisure|recreation|vacation|holiday|travel"),
    ("Celebration", r"celebrat|\bparty|festiv|halloween"),
    ("Happiness/Smiles", r"\bhapp|smil|\bjoy"),
    ("Meaningless", r"meaningless"),
    ("Introspective", r"introspect|contemplat"),
    ("Morbid", r"morbid|\bdeath|\bdead\b|cemetery|funeral"),
    ("Low resolution/quality", r"resolution|blur|low quality|out of focus"),
    ("Sports", r"\bsports?\b|soccer|football|stadium"),
    ("Panoramic view", r"panoram|\bview\b|vista|aerial"),
    ("Debris/Destruction", r"debris|destruct|destroy|rubble|\bruins?\b|collapse|demolish"),
    ("Emergency/Disaster", r"emergenc|disaster|catastroph|pandemic"),
)

_COMPILED_RULES = tuple((category, re.compile(pattern)) for category, pattern in RULES)


def load_overrides(path: Path | str | None = None) -> dict[str, str]:
    """Hand corrections: a CSV with columns ``label`` and ``category``.

    The label is matched on its lexical key.  An unknown category is an error,
    so a typo cannot silently create a new category.
    """
    target = Path(path or OVERRIDES_CSV)
    if not target.exists():
        return {}
    overrides: dict[str, str] = {}
    with open(target, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            label, category = (row.get("label") or "").strip(), (row.get("category") or "").strip()
            if not label or label.startswith("#"):
                continue
            if category not in CATEGORIES:
                raise ValueError(
                    f"{target}: unknown category '{category}' for label '{label}'. "
                    f"Use one of the names in perceptsent.tags.CATEGORIES."
                )
            overrides[lexical_key(label)] = category
    return overrides


@lru_cache(maxsize=1)
def _default_overrides() -> tuple[tuple[str, str], ...]:
    return tuple(load_overrides().items())


@lru_cache(maxsize=None)
def _categorise_default(label: str) -> tuple[str, str]:
    return categorise(label, dict(_default_overrides()))


def categorise(label: str, overrides: dict[str, str] | None = None) -> tuple[str, str]:
    """Return ``(category, basis)`` for a raw label; see the module docstring.

    With the default overrides the result is cached per label: corpora repeat a
    few hundred labels tens of thousands of times.
    """
    if overrides is None:
        return _categorise_default(str(label))
    key = lexical_key(label)
    table = overrides
    if key in table:
        return table[key], "override"
    if key in _FORM_BY_KEY:
        return _FORM_BY_KEY[key], "lexical"
    if key in SEMANTIC:
        return SEMANTIC[key], "semantic"
    for category, pattern in _COMPILED_RULES:
        if pattern.search(key):
            return category, "keyword"
    return OTHER, "unmapped"


def map_label(label: str, level: str, overrides: dict[str, str] | None = None) -> str | None:
    """Map one raw label to *level*.  ``form`` levels return None off the form."""
    if level == "raw":
        return str(label)
    if level == "lexical":
        return lexical_key(label)
    category, _ = categorise(label, overrides)
    if level == "category":
        return category
    if level == "form":
        return category if category in FORM_OPTIONS else None
    if level == "form_rollup":
        if category in FORM_OPTIONS:
            return category
        return ROLLUP.get(category)
    raise ValueError(f"level must be one of {LEVELS}, got '{level}'")


def map_tags(
    tags: Iterable[str], level: str, overrides: dict[str, str] | None = None
) -> tuple[str, ...]:
    """Map the tags of one annotation to *level*, without repeats.

    Two raw labels of one annotation that fall in the same category count once:
    the unit is "this annotation mentions the perception".  Labels with no value
    at the level (off-form labels at a ``form`` level) are dropped.
    """
    seen: list[str] = []
    for tag in tags:
        mapped = map_label(tag, level, overrides)
        if mapped is not None and mapped not in seen:
            seen.append(mapped)
    return tuple(seen)


def build_tag_map(usage: dict[str, dict[str, int]]) -> list[dict]:
    """One row per raw label with its mapping and usage counts, most used first.

    Args:
        usage: source name → {raw label → number of uses}.
    """
    labels = sorted({label for counts in usage.values() for label in counts})
    totals = {source: max(1, sum(counts.values())) for source, counts in usage.items()}
    rows = []
    for label in labels:
        category, basis = categorise(label)
        row = {
            "label": label,
            "lexical": lexical_key(label),
            "category": category,
            "form": category if category in FORM_OPTIONS else "",
            "form_rollup": category if category in FORM_OPTIONS else ROLLUP.get(category, ""),
            "basis": basis,
        }
        weight = 0.0
        for source, counts in usage.items():
            row[f"uses_{source}"] = counts.get(label, 0)
            weight += counts.get(label, 0) / totals[source]
        row["_weight"] = weight
        rows.append(row)
    rows.sort(key=lambda r: (-r["_weight"], r["label"]))
    for row in rows:
        del row["_weight"]
    return rows
