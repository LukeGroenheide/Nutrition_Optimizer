"""Luke's narrow recommendation preferences and one approved personal estimate."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import re

from .fdmealplanner.catalog import FDMenuOccurrence
from .nutrition.models import (
    NutrientProfile, NutritionProvenance, NutritionRecord, Serving, SourceIdentifier,
)


DERIVED_BISCUIT_PROVIDER = "personal_derived_estimate"
_BISCUIT_ESTIMATE_VERSION = "luke-biscuit-v1"
_BISCUIT_PARENT_NAME = "biscuits and gravy"
# Explicitly selected dishes, matched by stable provider identities and exact names.
_EXCLUDED_MENU_DISHES = {
    "Jackfruit BBQ": ("7:181:75037",),
    "Impossible Burger": ("7:181:72412",),
    "Impossible Chicken Nuggets": ("7:181:65852",),
    "Hot Honey Plant Based Chicken": ("7:181:75659",),
    "Lemon Garlic Plant-Based Chicken": ("7:181:72642",),
    "Plant Based General Tso's Chicken": ("7:181:68236",),
    "Plant Based Chicken Pesto": ("7:181:72633",),
    "Vegan Chicken Filet Sandwich": ("7:181:63852",),
    "Vegetarian Southwest Lime Chicken": ("7:181:61047",),
    "Honey Garlic Plant Based Meatballs": ("7:181:65207",),
    "Plant Based Gochujang Meatballs": ("7:181:61083",),
    "Plant Based Meatballs and Spaghetti": ("7:181:56296",),
    "Plant Based Beef Bolognese": ("7:181:56293", "7:181:76637"),
    "Plant Based Marsala": ("7:181:72645",),
    "Grilled Za'atar Plant Based Steak": ("7:181:75030",),
    "Hot Honey Plant Based Meati Cutlet": ("7:181:70590",),
    "Cauliflower Steaks with Plant Based Chorizo": ("7:181:70852",),
    "Smothered Vegan Patty": ("7:181:55092",),
    "Vegetarian Atomic Rooster Wrap": ("7:181:61721",),
    "Vegetarian Rodeo Wraps": ("7:181:61037",),
    "Vegan Jambalaya": ("7:181:68985",),
    "Vegan Spicy Pakora": ("7:181:63205",),
    "Vegan Sweet Potato Hash": ("7:181:75968",),
    "Vegetarian Pot Pie-HC-Res": ("7:181:75594", "7:181:76020"),
    "Veggie Pizza": ("7:181:75382", "7:181:75786"),
    "Dashi Sesame Ginger Roasted Tofu": ("7:181:65133",),
    "Green Curried Tofu": ("7:181:68321", "7:181:76739"),
    "Hunan Tofu with Shiitake Mushrooms": ("7:181:71614",),
    "Pan Seared Chesapeake Tofu and Tomatoes": ("7:181:46525",),
    "Sesame Broccoli and Tofu": ("7:181:65134",),
    "Tofu Sofritas": ("7:181:71754",),
    "Vegan Mapo Tofu": ("7:181:69041",),
}
_EXCLUDED_MENU_IDENTITIES = frozenset(
    ("FDMealPlanner", "component", identity)
    for identities in _EXCLUDED_MENU_DISHES.values() for identity in identities
)
_EXCLUDED_DISH_NAMES = frozenset(
    " ".join(re.findall(r"[a-z0-9]+", name.casefold())) for name in _EXCLUDED_MENU_DISHES
) | {"vegetarian pot pie"}


def is_biscuit_parent(occurrence: FDMenuOccurrence) -> bool:
    """Only the approved FD composite can offer the personal biscuit estimate."""

    return (
        occurrence.nutrition_record.provenance.provider == "FDMealPlanner"
        and " ".join(occurrence.nutrition_record.name.casefold().split()) == _BISCUIT_PARENT_NAME
    )


def is_personally_excluded(record: NutritionRecord) -> bool:
    """Recommendation-only personal exclusions; reporting remains unrestricted."""

    name = " ".join(re.findall(r"[a-z0-9]+", record.name.casefold()))
    if name in _EXCLUDED_DISH_NAMES or any(
        (record.provenance.provider, identity.kind, identity.value) in _EXCLUDED_MENU_IDENTITIES
        for identity in record.provenance.identifiers
    ):
        return True
    qualifier = r"(?:vegan|plant based|meatless|vegetarian|veggie|beyond(?: meat)?|impossible)"
    nearby = r"(?:\s+(?:scrambled|liquid|breakfast|style)){0,2}\s+"
    return bool(
        re.search(r"\btofu\b", name)
        or re.search(rf"\b{qualifier}{nearby}eggs?\b|\bjust egg\b", name)
        or re.search(
            rf"\b{qualifier}{nearby}(?:sausages?|breakfast patt(?:y|ies))\b",
            name,
        )
    )


def derived_biscuit_definition(
    parent: FDMenuOccurrence,
) -> tuple[NutritionRecord, SourceIdentifier, str]:
    """Return the immutable per-biscuit estimate and parent-linked identity."""

    if not is_biscuit_parent(parent):
        raise ValueError("personal biscuit estimate requires Biscuits and Gravy")
    source = SourceIdentifier(
        "personal_biscuit",
        f"{parent.source_identifier.kind}:{parent.source_identifier.value}",
    )
    signature = sha256(
        f"{_BISCUIT_ESTIMATE_VERSION}:{parent.content_signature}".encode("utf-8")
    ).hexdigest()
    record = NutritionRecord(
        name="Biscuit",
        serving=Serving(Decimal("1"), "Each", "1 Each"),
        nutrients=NutrientProfile(
            calories_kcal=Decimal("200"), protein_g=Decimal("5"),
            carbohydrates_g=Decimal("24"), fat_g=Decimal("10"),
            dietary_fiber_g=Decimal("1"),
        ),
        provenance=NutritionProvenance(
            provider=DERIVED_BISCUIT_PROVIDER,
            retrieved_at=datetime(2026, 9, 29, tzinfo=timezone.utc),
            record_type="approximate_personal_estimate",
            source_reference=(
                "Approved per-biscuit estimate; parent FDMealPlanner "
                f"{_BISCUIT_PARENT_NAME} {parent.source_identifier.kind}:"
                f"{parent.source_identifier.value} {parent.content_signature}"
            ),
            identifiers=(source,),
        ),
    )
    return record, source, signature
