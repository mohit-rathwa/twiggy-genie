"""Safety, dietary/allergen normalization, ETA calculation, and rate limiting."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from typing import Iterable

from pydantic import BaseModel

KNOWN_ALLERGENS = frozenset(
    {"tree_nut", "peanut", "shellfish", "gluten", "egg", "dairy", "soy"}
)

ALLERGEN_ALIASES = {
    "milk": "dairy",
    "cheese": "dairy",
    "butter": "dairy",
    "ghee": "dairy",
    "cream": "dairy",
    "curd": "dairy",
    "yogurt": "dairy",
    "yoghurt": "dairy",
    "paneer": "dairy",
    "lassi": "dairy",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "soya": "soy",
    "soybean": "soy",
    "soyabean": "soy",
    "tofu": "soy",
    "wheat": "gluten",
    "maida": "gluten",
    "barley": "gluten",
    "rye": "gluten",
    "treenut": "tree_nut",
    "tree_nut": "tree_nut",
    "cashew": "tree_nut",
    "almond": "tree_nut",
    "walnut": "tree_nut",
    "pistachio": "tree_nut",
    "hazelnut": "tree_nut",
    "prawn": "shellfish",
    "shrimp": "shellfish",
    "crab": "shellfish",
    "lobster": "shellfish",
    "seafood": "shellfish",
    "eggs": "egg",
}

DISH_HAZARD_KEYWORDS = (
    ("paneer", "dairy"),
    ("butter", "dairy"),
    ("ghee", "dairy"),
    ("malai", "dairy"),
    ("rasmalai", "dairy"),
    ("gulab", "dairy"),
    ("custard", "dairy"),
    ("cheese", "dairy"),
    ("cream", "dairy"),
    ("lassi", "dairy"),
    ("kheer", "dairy"),
    ("egg", "egg"),
    ("omelette", "egg"),
    ("peanut", "peanut"),
    ("chikki", "peanut"),
    ("prawn", "shellfish"),
    ("crab", "shellfish"),
    ("shrimp", "shellfish"),
)

# Higher number means strictly more permissive diet.
DIET_RANK = {"jain": 0, "veg": 1, "eggetarian": 2, "nonveg": 3}


def norm_allergen(raw: str) -> str:
    """Normalize an allergen token into its canonical name."""
    cleaned = raw.lower().strip().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return ""
    if cleaned in ALLERGEN_ALIASES:
        return ALLERGEN_ALIASES[cleaned]
    singular = cleaned.rstrip("s") if len(cleaned) > 3 else cleaned
    return ALLERGEN_ALIASES.get(singular, singular)


def expand_allergens(avoid: Iterable[str]) -> tuple[set[str], set[str]]:
    """Expand allergen list into (known_canonical, unknown_tokens)."""
    canonical = {norm_allergen(item) for item in avoid if item and item.strip()}
    canonical.discard("")
    if "nut" in canonical:
        canonical.discard("nut")
        canonical.update({"tree_nut", "peanut"})
    unknown = canonical - KNOWN_ALLERGENS
    return canonical, unknown


def dish_hazards(dish: dict) -> set[str]:
    """Return structured allergens plus conservative dish-name keyword hazards."""
    hazards = {norm_allergen(a) for a in dish.get("allergens", [])}
    name_lower = dish["name"].lower()
    for word, allergen in DISH_HAZARD_KEYWORDS:
        if word in name_lower:
            hazards.add(allergen)
    return hazards


def is_dish_safe(dish: dict, diet: str, avoid: Iterable[str]) -> bool:
    """Return True only when a dish satisfies diet and has zero excluded or unknown allergens."""
    canonical, unknown = expand_allergens(avoid)
    if unknown:
        return False
    if dish_hazards(dish) & canonical:
        return False
    veg_type = dish["veg_type"]
    if diet == "nonveg":
        return True
    if diet == "eggetarian":
        return veg_type != "nonveg"
    if diet == "veg":
        return veg_type == "veg"
    if diet == "jain":
        return veg_type == "veg" and bool(dish.get("jain_friendly"))
    return False


def is_dish_allowed(dish: dict, restaurants: dict[str, dict], profile: dict) -> bool:
    """Return True when restaurant is open in user's city and dish meets profile restrictions."""
    restaurant = restaurants.get(dish["restaurant_id"])
    if not restaurant:
        return False
    return (
        bool(restaurant["is_open"])
        and restaurant["city"] == profile["city"]
        and is_dish_safe(dish, profile["diet"], profile.get("allergens", []))
    )


def compute_eta_minutes(
    dish: dict, restaurant: dict, restaurants: dict[str, dict], profile: dict
) -> int:
    """Calculate prep time plus 3 min/km straight-line travel time, rounded up."""
    city_restaurants = [r for r in restaurants.values() if r["city"] == profile["city"]]
    count = len(city_restaurants) or 1
    lat = (
        profile["lat"]
        if profile.get("lat") is not None
        else sum(r["lat"] for r in city_restaurants) / count
    )
    lng = (
        profile["lng"]
        if profile.get("lng") is not None
        else sum(r["lng"] for r in city_restaurants) / count
    )
    km = 111.0 * math.hypot(
        lat - restaurant["lat"],
        (lng - restaurant["lng"]) * math.cos(math.radians(lat)),
    )
    return int(dish["prep_minutes"]) + math.ceil(km * 3)


def strictest_diet(diets: Iterable[str]) -> str:
    """Return the most restrictive diet across multiple user profiles."""
    valid = [d for d in diets if d in DIET_RANK]
    return min(valid, key=lambda d: DIET_RANK[d]) if valid else "jain"


def merge_group_constraints(profiles: list[dict]) -> dict:
    """Combine multiple user profiles into the intersection of safe food rules."""
    if not profiles:
        return {"diet": "jain", "allergens": [], "budget": 500, "city": ""}
    allergens: set[str] = set()
    for p in profiles:
        allergens.update(p.get("allergens", []))
    return {
        "city": profiles[0]["city"],
        "diet": strictest_diet(p["diet"] for p in profiles),
        "allergens": sorted(allergens),
        "budget": min(int(p["budget"]) for p in profiles),
    }


class RateLimitResult(BaseModel):
    allowed: bool
    limit: int
    remaining: int
    retry_after: int = 0


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by bucket + client."""

    def __init__(self) -> None:
        self._events: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def check(self, bucket: str, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - window_seconds
        composite = (bucket, key)
        with self._lock:
            q = self._events[composite]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry = max(1, math.ceil(q[0] + window_seconds - now))
                return RateLimitResult(
                    allowed=False, limit=limit, remaining=0, retry_after=retry
                )
            q.append(now)
            return RateLimitResult(
                allowed=True, limit=limit, remaining=max(0, limit - len(q)), retry_after=0
            )
