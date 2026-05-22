from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import re
import time
COLOR_NAMES = [
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "orange",
    "pink",
    "purple",
    "gray",
    "brown",
]

COLOR_SYNONYMS = {
    "grey": "gray",
    "navy": "blue",
    "maroon": "red",
    "violet": "purple",
    "magenta": "pink",
    "beige": "brown",
    "tan": "brown",
}

COLOR_NEIGHBORS = {
    "red": {"orange", "pink", "brown"},
    "orange": {"red", "yellow", "brown"},
    "yellow": {"orange", "green"},
    "green": {"yellow", "blue"},
    "blue": {"green", "purple"},
    "purple": {"blue", "pink"},
    "pink": {"red", "purple"},
    "brown": {"orange", "red"},
    "black": {"gray"},
    "white": {"gray"},
    "gray": {"black", "white"},
}

UPPER_KEYWORDS = {
    "shirt",
    "hoodie",
    "top",
    "jacket",
    "sweater",
    "tee",
    "tshirt",
    "t-shirt",
}

LOWER_KEYWORDS = {
    "pant",
    "pants",
    "trouser",
    "trousers",
    "jeans",
    "shorts",
    "skirt",
}

BACKPACK_KEYWORDS = {
    "backpack",
    "bag",
    "rucksack",
}

SIZE_KEYWORDS = {
    "small": {"small", "short", "tiny", "little", "kid", "child"},
    "medium": {"medium", "average"},
    "tall": {"tall", "big", "large"},
}

AGE_KEYWORDS = {
    "child": {"child", "kid", "toddler"},
    "teen": {"teen", "teenager"},
    "adult": {"adult", "grown"},
}

GENDER_KEYWORDS = {
    "male": {"male", "boy", "man"},
    "female": {"female", "girl", "woman"},
}


@dataclass
class OperatorProfile:
    upper_color: Optional[str] = None
    lower_color: Optional[str] = None
    backpack_color: Optional[str] = None
    size_label: Optional[str] = None
    age_group: Optional[str] = None
    gender: Optional[str] = None
    raw_text: str = ""
    text_upper_color: Optional[str] = None
    text_lower_color: Optional[str] = None
    text_backpack_color: Optional[str] = None
    text_size_label: Optional[str] = None
    text_age_group: Optional[str] = None
    text_gender: Optional[str] = None

    def has_description(self) -> bool:
        return any(
            [
                self.upper_color,
                self.lower_color,
                self.backpack_color,
                self.size_label,
                self.text_upper_color,
                self.text_lower_color,
                self.text_backpack_color,
                self.text_size_label,
            ]
        )


@dataclass
class TargetState:
    target_id: Optional[int] = None
    state: str = "ACQUIRING"
    tracking_confidence: float = 0.0
    missing_frames: int = 0
    last_seen_position: Optional[Tuple[int, int]] = None
    last_seen_time: Optional[float] = None
    last_seen_frame: int = 0
    last_bbox_height: Optional[int] = None
    last_snapshot_path: str = ""
    alert_sent: bool = False
    alert_error: str = ""
    message: str = ""
    last_seen_colors: Dict[str, Optional[str]] = None


def normalize_optional(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if value.lower() in {"any", "unknown", "none"}:
        return None
    return value


def normalize_color_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    name = name.strip().lower()
    name = COLOR_SYNONYMS.get(name, name)
    if name in COLOR_NAMES:
        return name
    return None


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    normalized = []
    for token in tokens:
        normalized.append(COLOR_SYNONYMS.get(token, token))
    return normalized


def _color_for_keywords(tokens: list[str], keywords: set[str]) -> Optional[str]:
    color_set = set(COLOR_NAMES)
    for i, token in enumerate(tokens):
        if token not in color_set:
            continue
        window = tokens[max(0, i - 3) : min(len(tokens), i + 4)]
        if any(word in keywords for word in window):
            return token
    return None


def _first_color(tokens: list[str]) -> Optional[str]:
    color_set = set(COLOR_NAMES)
    for token in tokens:
        if token in color_set:
            return token
    return None


def _infer_size(tokens: list[str]) -> Optional[str]:
    for label, keys in SIZE_KEYWORDS.items():
        if any(token in keys for token in tokens):
            return label
    return None


def _infer_age(tokens: list[str]) -> Optional[str]:
    for label, keys in AGE_KEYWORDS.items():
        if any(token in keys for token in tokens):
            return label
    return None


def _infer_gender(tokens: list[str]) -> Optional[str]:
    for label, keys in GENDER_KEYWORDS.items():
        if any(token in keys for token in tokens):
            return label
    return None


def parse_description(text: str) -> OperatorProfile:
    tokens = _tokenize(text)

    upper_color = _color_for_keywords(tokens, UPPER_KEYWORDS)
    lower_color = _color_for_keywords(tokens, LOWER_KEYWORDS)
    backpack_color = _color_for_keywords(tokens, BACKPACK_KEYWORDS)

    if not upper_color:
        upper_color = _first_color(tokens)

    size_label = _infer_size(tokens)
    age_group = _infer_age(tokens)
    gender = _infer_gender(tokens)

    return OperatorProfile(
        upper_color=normalize_color_name(upper_color),
        lower_color=normalize_color_name(lower_color),
        backpack_color=normalize_color_name(backpack_color),
        size_label=size_label,
        age_group=age_group,
        gender=gender,
        raw_text=text,
    )


def merge_profiles(primary: OperatorProfile, parsed: OperatorProfile) -> OperatorProfile:
    return OperatorProfile(
        upper_color=primary.upper_color or parsed.upper_color,
        lower_color=primary.lower_color or parsed.lower_color,
        backpack_color=primary.backpack_color or parsed.backpack_color,
        size_label=primary.size_label or parsed.size_label,
        age_group=primary.age_group or parsed.age_group,
        gender=primary.gender or parsed.gender,
        raw_text=primary.raw_text or parsed.raw_text,
        text_upper_color=parsed.upper_color,
        text_lower_color=parsed.lower_color,
        text_backpack_color=parsed.backpack_color,
        text_size_label=parsed.size_label,
        text_age_group=parsed.age_group,
        text_gender=parsed.gender,
    )


def detect_profile_conflicts(primary: OperatorProfile, parsed: OperatorProfile) -> list[str]:
    conflicts = []

    def _check(field: str, label: str) -> None:
        primary_value = getattr(primary, field)
        parsed_value = getattr(parsed, field)
        if primary_value and parsed_value and primary_value != parsed_value:
            conflicts.append(f"{label}: dropdown '{primary_value}' vs text '{parsed_value}'")

    _check("upper_color", "Upper color")
    _check("lower_color", "Lower color")
    _check("backpack_color", "Backpack color")
    _check("size_label", "Size")
    _check("age_group", "Age")
    _check("gender", "Gender")
    return conflicts


def profile_to_text(profile: OperatorProfile) -> str:
    parts = []
    if profile.raw_text:
        raw_text = " ".join(profile.raw_text.split())
        if raw_text:
            parts.append(f"text: {raw_text}")
    if profile.upper_color:
        parts.append(f"upper: {profile.upper_color}")
    if profile.lower_color:
        parts.append(f"lower: {profile.lower_color}")
    if profile.backpack_color:
        parts.append(f"backpack: {profile.backpack_color}")
    if profile.size_label:
        parts.append(f"size: {profile.size_label}")
    if profile.age_group:
        parts.append(f"age: {profile.age_group}")
    if profile.gender:
        parts.append(f"gender: {profile.gender}")
    if not parts:
        return "No description provided"
    return ", ".join(parts)


def size_from_ratio(height_ratio: float) -> str:
    if height_ratio < 0.35:
        return "small"
    if height_ratio < 0.55:
        return "medium"
    return "tall"


def size_similarity(expected: Optional[str], height_ratio: float) -> float:
    if not expected:
        return 0.0
    observed = size_from_ratio(height_ratio)
    if observed == expected:
        return 1.0
    if observed == "medium" and expected in {"small", "tall"}:
        return 0.5
    if expected == "medium" and observed in {"small", "tall"}:
        return 0.5
    return 0.0


def color_similarity(expected: Optional[str], observed: Optional[str]) -> float:
    if not expected:
        return 0.0
    if not observed or observed == "unknown":
        return 0.0
    if expected == observed:
        return 1.0
    neighbors = COLOR_NEIGHBORS.get(expected, set())
    if observed in neighbors:
        return 0.6
    return 0.0


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_timestamp(ts: Optional[float]) -> str:
    if not ts:
        return "--"
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))