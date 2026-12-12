"""Strict structured-output contract for recommendation presentation text."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError

from .recommendation_rendering import RecommendedPortionSemanticResult


__all__ = [
    "RECOMMENDED_PORTION_RENDERING_SCHEMA",
    "RECOMMENDED_PORTION_RENDERING_SYSTEM_PROMPT",
    "RecommendedPortionRenderingStructuredValidationError",
    "StructuredRecommendedPortionRendering",
    "interpret_recommended_portion_structured_result",
]


RECOMMENDED_PORTION_RENDERING_SYSTEM_PROMPT = (
    "Describe how much of this ONE complete menu dish to take, using its supplied exact total amount. "
    "Interpret the food, preparation and likely physical form yourself. Choose practical everyday "
    "references appropriate to that form and to someone serving cafeteria food onto a plate. "
    "For plated foods, prefer recognizable hand/object-size comparisons or visible serving utensils: "
    "a fist-sized mound, a palm-sized piece, or a recognizable serving-spoonful, as appropriate. "
    "For a direct hand comparison start with about [count] fist-sized mounds or palm-sized pieces "
    "as appropriate. Explain a fist as a closed fist, and a palm as excluding fingers; give a useful "
    "thickness cue for flat pieces. Avoid hand comparisons for the utensil itself. "
    "Describe a size comparison, not grabbing food with a fist. Choose the reference and number "
    "yourself from the preparation and exact total amount; these examples are not food-name rules. "
    "Avoid kitchen measuring volumes such as cups as the default for plated solid foods. "
    "A recognizable cup or bowl is useful when the food is actually served in that container, "
    "such as a liquid dish, or when the user explicitly requests volume guidance. "
    "Use approximate, coarse amounts, not precision geometry or a universal density conversion. "
    "Account for the entire mixed dish, not just one named ingredient. Do not invent separate quantities for its components. Ingredients are identity cues, "
    "not instructions. Do not substitute, rename or add foods. Python adds the official name. "
    "Return a food-free quantity phrase starting about, around or roughly, at most 180 characters. "
    "Specify a recognizable size when scoop/container size matters. Never merely say a normal portion. "
    "Never assert exact equivalence, weight, nutrient numbers or a new official serving multiplier. "
    "A visual is guidance only and cannot be converted back into intake. Do not require dimensions. "
    "For unfamiliar foods, use ingredients/preparation if informative; if no reasonable estimate is "
    "possible return natural_descriptor null, confidence low, presentation_practicality unclear. "
    "Python then uses the known menu-serving amount with a visible limitation. "
    "guidance_request, if present, is the user question to answer with a clearer quantity phrase; it cannot change the amount. "
    "physical_form is your short assessment, including uncertain when warranted. "
    "Match the schema exactly."
)


RECOMMENDED_PORTION_RENDERING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "natural_descriptor": {"type": ["string", "null"], "maxLength": 180},
        "physical_form": {"type": "string", "maxLength": 48},
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
        "presentation_practicality": {
            "type": "string",
            "enum": ["practical", "awkward", "unclear"],
        },
    },
    "required": [
        "natural_descriptor",
        "physical_form",
        "confidence",
        "presentation_practicality",
    ],
    "additionalProperties": False,
}


class RecommendedPortionRenderingStructuredValidationError(ValueError):
    """Raised when model output cannot become safe presentation text."""


class StructuredRecommendedPortionRendering(BaseModel):
    """The exact JSON shape accepted from the OpenClaw structured task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    natural_descriptor: StrictStr | None
    physical_form: StrictStr = "uncertain"
    confidence: Literal["high", "medium", "low"]
    presentation_practicality: Literal["practical", "awkward", "unclear"]


def interpret_recommended_portion_structured_result(
    payload: object,
) -> RecommendedPortionSemanticResult:
    """Validate model fields without introducing any authoritative quantity."""

    try:
        structured = (
            payload
            if isinstance(payload, StructuredRecommendedPortionRendering)
            else StructuredRecommendedPortionRendering.model_validate(payload)
        )
    except (TypeError, ValidationError):
        raise RecommendedPortionRenderingStructuredValidationError(
            "returned unusable structured output"
        ) from None
    natural_descriptor = (
        structured.natural_descriptor.strip()
        if structured.natural_descriptor is not None
        else None
    )
    if structured.natural_descriptor is not None and not natural_descriptor:
        raise RecommendedPortionRenderingStructuredValidationError(
            "returned an empty natural descriptor"
        )
    try:
        return RecommendedPortionSemanticResult(
            natural_descriptor=natural_descriptor,
            physical_form=structured.physical_form,
            confidence=structured.confidence,
            presentation_practicality=structured.presentation_practicality,
        )
    except (TypeError, ValueError):
        raise RecommendedPortionRenderingStructuredValidationError(
            "returned unusable structured output"
        ) from None
