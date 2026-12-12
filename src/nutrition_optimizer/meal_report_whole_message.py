"""Typed, semantic-only contract for a whole-message meal report."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictStr, StrictBool, ValidationError, model_validator

from .visual_comparison import COMPARISON_GUIDANCE


WHOLE_MESSAGE_REPORT_PROMPT = (
    "Interpret the whole user message using only supplied food_id, active plan_item_id, "
    "and draft_fact_id values. Attach each quantity to its own food. When a food matches "
    "one active recommendation item, include that supplied plan_item_id, including explicit "
    "counts, measures and skips; a targeted additional draft fact keeps plan_item_id null. "
    "Additional current-menu or superseded predecessor-only food has plan_item_id null. "
    "Predecessor food grants identity only, never an active recommended amount. "
    "All/recommended amount of a planned food means as_recommended. A whole-food pronoun "
    "may refer to the sole active planned food when unambiguous; other menu candidates do "
    "not by themselves make that recommendation ambiguous. Never guess genuinely ambiguous identity. "
    "For count, value is a positive decimal string and unit is null: count 2 has value '2'. "
    "For fraction_of_recommended, normalize semantic fractions: half = '0.5', quarter = '0.25'; "
    "unit is null and plan_item_id is required. Python computes the frozen plan fraction. "
    "Prefer presentation_unit for a reported count/household/calibrated unit when a supplied reportable_units entry matches. "
    "Set unit to that exact unit_id and value to the user's positive numeric amount, optionally an exact rational like 1/3. "
    "Python validates ownership and performs conversion. Never invent an ID or calculate servings. "
    "Use recommendation_relative with unit null for explicit fractions/multipliers of the recommendation: "
    "half=1/2, quarter=1/4, one third=1/3, 1.5x=3/2, twice=2, 25% more=5/4, 25% less=3/4. "
    "It requires the active plan_item_id. Never derive this multiplier by comparing a physical visual amount with a rounded display. "
    + COMPARISON_GUIDANCE +
    "If direct_measure_units offers standard US volumes, cups/tablespoons/teaspoons/fluid ounces "
    "are measure quantities with the user's literal number and unit, not visual. Python converts "
    "between authoritative volume units; never calculate that conversion yourself. An unspecified "
    "vessel, scoop, ladle or hand-size estimate grants no standard volume or weight conversion. "
    "For visual, return a positive numeric value string, a nonblank unit naming the visual "
    "descriptor without the number, and literal quantity text when useful. Size portions, "
    "scoops, and food pieces described by a presentation are visual, not official Each counts. "
    "Python decides presentation authority, including descriptive-only wording. "
    "For skipped foods, quantity is null. For eaten foods, quantity is an object. "
    "as_recommended, same_as_draft and unspecified use value null and unit null. "
    "Use unspecified for a known food with no quantity, or unresolved for genuine ambiguity. "
    "For corrections and answers to pending draft questions, select the supplied target_draft_fact_id; "
    "preserve that fact's planned/additional relationship. Explicit changes use correction. "
    "A bare quantity answer may use state with its target. When resolving an unidentified draft "
    "food, keep its stated quantity as semantic count/measure/visual if clear; same_as_draft "
    "requires an explicit reference to an already resolved draft amount. Unrelated new statements "
    "have target_draft_fact_id null. Corrections within this message may target a preceding "
    "same-food state without a draft ID. Do not invent a draft target. "
    "Non-report requests have intent unsupported, claims [], unresolved []. "
    "Set report_scope complete for a finished enumeration, partial for an update, unknown "
    "when completion is unclear. Copy short literal reference and quantity wording. "
    "Do not compute nutrition, authoritative servings, or physical amounts from plan displays. "
    "Historical nutrition references can only be selected from the target fact's frozen offer. "
    "Set historical_recipe_selected true only when the user explicitly chooses that offered "
    "recipe as the matching historical nutrition reference. Similar preparations may describe "
    "multiple exact recipes: preserve ambiguity until the user distinguishes them. "
    "A vague similarity, yes, or repetition must remain unresolved. For I don't know "
    "use unresolved reason unknown_preparation and retain its target and amount. "
    "Require target_draft_fact_id and plan_item_id null. Never use recommendation-relative "
    "quantities for historical foods. On an identity answer retain the pending fact's stated "
    "amount as measure/count/visual; don't turn it into same_as_draft while its amount is unresolved. "
    "Other preparations not offered remain unresolved. historical_recipe_selected is false "
    "for ordinary current-menu facts or an already selected recipe's quantity clarification. "
    "unresolved.reference_text is the food reference only, with the separate amount in quantity. "
    "For an unrecognized food, preserve its literal quantity in unresolved.quantity "
    "and target_draft_fact_id when answering an existing fact. If the user cannot "
    "identify it, retain the pending food reference and its quantity rather than inventing identity. "
    "For a clarification, preserve pending_draft.report_scope unless the user changes completion. "
    "Return JSON matching the schema."
)


def _object(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


def _pattern(value: str) -> dict:
    # Strict end assertion also rejects a trailing newline in JSON-schema engines.
    return {"type": "string", "pattern": rf"^(?:{value})$(?![\s\S])"}


POSITIVE_DECIMAL_PATTERN = r"(?:[1-9][0-9]*(?:\.[0-9]+)?|0\.[0-9]*[1-9][0-9]*)"
FRACTION_PATTERN = r"(?:1(?:\.0+)?|0\.[0-9]*[1-9][0-9]*)"
RATIONAL_PATTERN = rf"(?:{POSITIVE_DECIMAL_PATTERN}|[1-9][0-9]{{0,35}}/[1-9][0-9]{{0,35}})"
_NONBLANK = {"type": "string", "pattern": r"\S"}
_NULL = {"type": "null"}
_FOOD_ID = _pattern(r"food_[1-9][0-9]*")
_ITEM_ID = _pattern(r"item_[1-9][0-9]*")
_DRAFT_ID = _pattern(r"draft_fact_[1-9][0-9]*")


def _quantity_schema(kind: str, value: dict, unit: dict, *, text=None) -> dict:
    return _object({"kind": {"const": kind}, "value": value, "unit": unit,
                    "text": text if text is not None else {"anyOf": [_NONBLANK, _NULL]}})


# Phase 3B allowed nullable arbitrary strings for all kinds. These alternatives
# express the *existing* Pydantic invariants; they grant no quantity authority.
_QUANTITY = {"oneOf": [
    *[_quantity_schema(kind, _NULL, _NULL)
      for kind in ("as_recommended", "same_as_draft", "unspecified")],
    _quantity_schema("presentation_unit", {**_pattern(RATIONAL_PATTERN), "maxLength": 80}, _pattern(r"unit_[a-f0-9]{24}")),
    _quantity_schema("recommendation_relative", {**_pattern(RATIONAL_PATTERN), "maxLength": 80}, _NULL),
    _quantity_schema("visual_serving_estimate", _pattern(POSITIVE_DECIMAL_PATTERN),
                     {"enum": ["palm", "fist"]}, text=_NONBLANK),
    _quantity_schema("count", _pattern(POSITIVE_DECIMAL_PATTERN), _NULL),
    _quantity_schema("fraction_of_recommended", _pattern(FRACTION_PATTERN), _NULL),
    *[_quantity_schema(kind, _pattern(POSITIVE_DECIMAL_PATTERN), _NONBLANK)
      for kind in ("measure", "visual")],
]}
_CLAIM = _object({
    "action": {"enum": ["eaten", "skipped"]},
    "food_id": _FOOD_ID,
    "plan_item_id": {"anyOf": [_ITEM_ID, _NULL]},
    "target_draft_fact_id": {"anyOf": [_DRAFT_ID, _NULL]},
    "reference_text": _NONBLANK,
    "operation": {"enum": ["state", "correction"]},
    "historical_recipe_selected": {"type": "boolean"},
    "quantity": {"anyOf": [{"$ref": "#/definitions/quantity"}, _NULL]},
})
_CLAIM["allOf"] = [
    {"if": {"properties": {"action": {"const": "skipped"}}},
     "then": {"properties": {"quantity": _NULL}},
     "else": {"properties": {"quantity": {"$ref": "#/definitions/quantity"}}}},
    {"if": {"properties": {"quantity": {"type": "object", "properties": {
        "kind": {"enum": ["as_recommended", "fraction_of_recommended", "recommendation_relative"]}}}}},
     "then": {"properties": {"plan_item_id": _ITEM_ID}}},
]
WHOLE_MESSAGE_REPORT_SCHEMA = _object({
    "intent": {"enum": ["meal_report", "unsupported"]},
    "report_scope": {"enum": ["complete", "partial", "unknown"]},
    "claims": {"type": "array", "items": _CLAIM},
    "unresolved": {"type": "array", "items": _object({
        "reference_text": _NONBLANK,
        "reason": {"enum": ["ambiguous_food", "ambiguous_quantity_ownership", "missing_quantity", "contradiction", "unrecognized_reference", "unknown_preparation"]},
        "candidate_ids": {"type": "array", "items": _FOOD_ID, "uniqueItems": True},
        "quantity": {"anyOf": [{"$ref": "#/definitions/quantity"}, _NULL]},
        "target_draft_fact_id": {"anyOf": [_DRAFT_ID, _NULL]},
    })},
})
WHOLE_MESSAGE_REPORT_SCHEMA["definitions"] = {"quantity": _QUANTITY}
WHOLE_MESSAGE_REPORT_SCHEMA["allOf"] = [
    {"if": {"properties": {"intent": {"const": "unsupported"}}},
     "then": {"properties": {"claims": {"maxItems": 0}, "unresolved": {"maxItems": 0}}}},
]


class WholeMessageReportValidationError(ValueError):
    """The model returned an unusable semantic structure."""


class SemanticQuantity(BaseModel):
    # Publish the same strict alternatives to generated continuation schemas
    # that the legacy schema and runtime validator already enforce.
    model_config = ConfigDict(extra="forbid", frozen=True, json_schema_extra=_QUANTITY)

    kind: Literal["as_recommended", "count", "measure", "visual", "fraction_of_recommended", "same_as_draft", "unspecified", "presentation_unit", "recommendation_relative", "visual_serving_estimate"]
    value: StrictStr | None
    unit: StrictStr | None
    text: StrictStr | None

    @model_validator(mode="after")
    def valid_shape(self) -> "SemanticQuantity":
        if self.kind in {"as_recommended", "same_as_draft", "unspecified"}:
            if self.value is not None or self.unit is not None:
                raise ValueError("non-numeric quantity cannot include value or unit")
        elif self.kind in {'presentation_unit','recommendation_relative'}:
            if self.value is None or len(self.value)>80 or not re.fullmatch(RATIONAL_PATTERN,self.value) or Fraction(self.value)<=0:
                raise ValueError('invalid positive rational quantity')
            if self.kind=='presentation_unit':
                if self.unit is None or not re.fullmatch(r'unit_[a-f0-9]{24}',self.unit):
                    raise ValueError('supplied presentation unit ID required')
            elif self.unit is not None:
                raise ValueError('relative multiplier cannot have a physical unit')
        else:
            if self.value is None or not re.fullmatch(POSITIVE_DECIMAL_PATTERN, self.value):
                raise ValueError("numeric quantity needs a plain positive decimal string")
            try:
                number = Decimal(self.value)
            except InvalidOperation:
                raise ValueError("invalid decimal") from None
            if not number.is_finite() or number <= 0:
                raise ValueError("quantity must be finite and positive")
            if self.kind == "visual_serving_estimate" and (
                self.unit not in {"palm", "fist"} or not self.text
                or (Fraction(number) * 4).denominator != 1
            ):
                raise ValueError("visual estimate requires original hand-size wording and quarter-serving increments")
            if self.kind == "fraction_of_recommended" and number > 1:
                raise ValueError("fraction cannot exceed one")
            if self.kind in {"measure", "visual"} and not self.unit:
                raise ValueError("measure and visual quantities need a unit")
            if self.kind in {"count", "fraction_of_recommended"} and self.unit is not None:
                raise ValueError("count and fraction cannot include a unit")
        if self.text is not None and not self.text.strip():
            raise ValueError("quantity text cannot be blank")
        if self.unit is not None and not self.unit.strip():
            raise ValueError("quantity unit cannot be blank")
        return self


class SemanticFoodClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["eaten", "skipped"]
    food_id: StrictStr
    plan_item_id: StrictStr | None
    target_draft_fact_id: StrictStr | None
    reference_text: StrictStr
    operation: Literal["state", "correction"]
    historical_recipe_selected: StrictBool = False
    quantity: SemanticQuantity | None

    @model_validator(mode="after")
    def valid_claim(self) -> "SemanticFoodClaim":
        if not re.fullmatch(r"food_[1-9][0-9]*", self.food_id):
            raise ValueError("invalid food ID")
        if self.plan_item_id is not None and not re.fullmatch(r"item_[1-9][0-9]*", self.plan_item_id):
            raise ValueError("invalid plan item ID")
        if self.target_draft_fact_id is not None and not re.fullmatch(r"draft_fact_[1-9][0-9]*", self.target_draft_fact_id):
            raise ValueError("invalid draft fact ID")
        if not self.reference_text.strip():
            raise ValueError("reference text cannot be blank")
        if self.action == "skipped" and self.quantity is not None:
            raise ValueError("skipped claim cannot have quantity")
        if self.action == "eaten" and self.quantity is None:
            raise ValueError("eaten claim needs semantic quantity")
        if self.quantity is not None and self.quantity.kind in {"as_recommended", "fraction_of_recommended", "recommendation_relative"} and self.plan_item_id is None:
            raise ValueError("plan-relative quantity needs active plan item")
        return self


class SemanticUnresolved(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_text: StrictStr
    reason: Literal["ambiguous_food", "ambiguous_quantity_ownership", "missing_quantity", "contradiction", "unrecognized_reference", "unknown_preparation"]
    candidate_ids: tuple[StrictStr, ...]
    quantity: SemanticQuantity | None = None
    target_draft_fact_id: StrictStr | None = None
    operation: Literal["state", "correction"] = "state"
    # Set by the continuation normalizer, not an extra model protocol field.
    identity_preserved: StrictBool = False

    @model_validator(mode="after")
    def valid_reference(self) -> "SemanticUnresolved":
        if self.target_draft_fact_id is not None and not re.fullmatch(r"draft_fact_[1-9][0-9]*", self.target_draft_fact_id):
            raise ValueError("invalid unresolved draft target")
        if not self.reference_text.strip():
            raise ValueError("unresolved reference cannot be blank")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("candidate IDs cannot repeat")
        if any(not re.fullmatch(r"food_[1-9][0-9]*", item) for item in self.candidate_ids):
            raise ValueError("invalid candidate ID")
        return self


class WholeMessageReportResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    intent: Literal["meal_report", "unsupported"]
    report_scope: Literal["complete", "partial", "unknown"]
    claims: tuple[SemanticFoodClaim, ...]
    unresolved: tuple[SemanticUnresolved, ...]

    @model_validator(mode="after")
    def valid_intent(self) -> "WholeMessageReportResult":
        if self.intent == "unsupported" and (self.claims or self.unresolved):
            raise ValueError("unsupported intent cannot contain report claims")
        return self


def validate_whole_message_report(payload: object, semantic_world: dict) -> WholeMessageReportResult:
    """Validate the schema and local references; no quantity authority is resolved."""

    try:
        result = WholeMessageReportResult.model_validate(payload)
        supplied_ids = {item["food_id"] for item in semantic_world["candidates"]}
        active_links = {
            item["plan_item_id"]: item["food_id"]
            for item in semantic_world["active_recommendation"]
        }
        draft_ids = {item["draft_fact_id"] for item in (semantic_world.get("pending_draft") or {}).get("facts", [])}
        for claim in result.claims:
            if claim.target_draft_fact_id is not None and claim.target_draft_fact_id not in draft_ids:
                raise ValueError("draft fact ID is outside the world")
            if claim.food_id not in supplied_ids:
                raise ValueError("claim food ID is outside the world")
            if claim.plan_item_id is not None and active_links.get(claim.plan_item_id) != claim.food_id:
                raise ValueError("plan item does not identify this active food")
        for item in result.unresolved:
            if any(candidate_id not in supplied_ids for candidate_id in item.candidate_ids):
                raise ValueError("unresolved candidate ID is outside the world")
    except (ValidationError, ValueError, KeyError, TypeError):
        raise WholeMessageReportValidationError("returned unusable whole-message report output") from None
    return result
