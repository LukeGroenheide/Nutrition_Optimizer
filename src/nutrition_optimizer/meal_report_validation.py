"""Pure authority boundary for a whole-message meal-report proposal.

No user sentence is parsed here. The proposal is accepted only with the exact
world object supplied to its interpreter call; request-local IDs have no
meaning across worlds, even when their strings happen to match.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation, localcontext
from typing import Literal

from .missing_catalog import offered_food, choice_matches_food
from .food_resolution import ResolvedFood
from .meal_report_whole_message import SemanticFoodClaim, SemanticQuantity, WholeMessageReportResult
from .meal_report_world import MealReportWorld, ReportFoodCandidate, ReportPlanItem, ReportDraftFact, report_draft_facts
from .personal_foods import derived_biscuit_definition, is_biscuit_parent
from .portion_interpretation import MAX_OFFICIAL_SERVING_MULTIPLIER, _canonical_ounce_unit
from .presentation_binding import PresentationKind
from .quantity_units import authoritative_decimal
from fractions import Fraction
import json


class ReportWorldInvariantError(RuntimeError):
    """Frozen report-world or authoritative source state is inconsistent."""


class ReportProposalBindingError(ValueError):
    """A result was paired with a different request-local report world."""


@dataclass(frozen=True, slots=True)
class BoundSemanticReport:
    """Trusted transport wrapper; the model does not create this binding."""

    world: MealReportWorld
    result: WholeMessageReportResult


FailureClass = Literal["user_ambiguity", "authority_limit", "model_proposal"]
Authority = Literal[
    "planned_quantity", "planned_fraction", "count_each", "direct_ounce",
    "frozen_calibration", "visual_comparison", "visual_serving_estimate", "resolved_draft", "skipped",
]


@dataclass(frozen=True, slots=True)
class UnresolvedReportFact:
    reason: str
    failure_class: FailureClass
    food_id: str | None
    plan_item_id: str | None
    reference_text: str
    candidate_ids: tuple[str, ...] = ()
    quantity_text: str | None = None
    action: Literal["eaten", "skipped"] = "eaten"
    operation: Literal["state", "correction"] = "state"
    target_draft_fact_id: str | None = None
    quantity: SemanticQuantity | None = None
    quantity_evidence_json: str | None = None
    identity_preserved: bool = False


@dataclass(frozen=True, slots=True)
class RejectedReportClaim:
    reason: str
    food_id: str
    plan_item_id: str | None
    reference_text: str


@dataclass(frozen=True, slots=True)
class ValidatedReportFact:
    """One identity-checked fact with a Python-derived official serving amount."""

    food_id: str
    candidate: ReportFoodCandidate
    plan_item_id: str | None
    action: Literal["eaten", "skipped"]
    operation: Literal["state", "correction"]
    reference_text: str
    quantity_text: str | None
    official_servings: Decimal | None
    authority: Authority
    resolved_food: ResolvedFood | None
    materialization_required: bool = False
    target_draft_fact_id: str | None = None
    target_draft_fact: ReportDraftFact | None = None
    quantity_evidence_json: str | None = None
    exact_official_servings: Fraction | None = None


@dataclass(frozen=True, slots=True)
class ValidatedMealReport:
    world: MealReportWorld
    intent: Literal["meal_report", "unsupported"]
    report_scope: Literal["complete", "partial", "unknown"]
    accepted: tuple[ValidatedReportFact, ...]
    unresolved: tuple[UnresolvedReportFact, ...]
    rejected: tuple[RejectedReportClaim, ...]


def validate_report_claims(world: MealReportWorld, proposal: BoundSemanticReport, *, allow_identity_corrections: bool = False, retain_unsupported_quantities: bool = False,
                           visual_estimate_message: str | None = None) -> ValidatedMealReport:
    """Resolve typed claims against one retained world, without database writes."""

    if not isinstance(world, MealReportWorld) or not isinstance(proposal, BoundSemanticReport) or proposal.world is not world:
        raise ReportProposalBindingError("semantic result is not bound to this report world")
    if not isinstance(proposal.result, WholeMessageReportResult):
        raise ReportProposalBindingError("semantic result is not typed")
    candidates, active = _validated_world_maps(world)
    targets = _validated_draft_targets(world, candidates, active)
    result = proposal.result
    if result.intent != "meal_report":
        return ValidatedMealReport(world, result.intent, result.report_scope, (), (), ())

    accepted: list[ValidatedReportFact] = []
    unresolved: list[UnresolvedReportFact] = []
    rejected: list[RejectedReportClaim] = []
    for item in result.unresolved:
        # A model-supplied ambiguity may narrow IDs, but cannot expand the world.
        if any(candidate_id not in candidates for candidate_id in item.candidate_ids):
            rejected.append(RejectedReportClaim("unknown_unresolved_candidate", "", None, item.reference_text))
            continue
        target = targets.get(item.target_draft_fact_id)
        if item.target_draft_fact_id is not None and (target is None or target.fact_kind != "additional" or (target.identity_status != "unresolved" and not (allow_identity_corrections and item.operation == "correction"))):
            rejected.append(RejectedReportClaim("invalid_unresolved_target", "", None, item.reference_text))
            continue
        unresolved.append(UnresolvedReportFact(
            item.reason, "user_ambiguity", None, None,
            target.fact.food_text if target is not None else item.reference_text,
            item.candidate_ids,
            quantity_text=(item.quantity.text or (f"{item.quantity.value} {item.quantity.unit}" if item.quantity.kind in {"measure", "visual"} else item.quantity.value) if item.quantity is not None else None) or (target.fact.quantity_text if target else None),
            target_draft_fact_id=item.target_draft_fact_id, operation=item.operation, quantity=item.quantity,
            identity_preserved=item.identity_preserved,
            quantity_evidence_json=json.dumps(dict(version=1,expression=item.quantity.model_dump(mode='json'),
                food=None,unit=None,baseline_item_id=None),sort_keys=True,separators=(',',':')) if item.quantity else None,
        ))

    seen_claims: dict[str, list[tuple[SemanticFoodClaim, ValidatedReportFact | UnresolvedReportFact | RejectedReportClaim]]] = {}
    for claim in result.claims:
        from .standard_volume import normalize_volume_claim
        claim = normalize_volume_claim(claim,candidates.get(claim.food_id),active.get(claim.plan_item_id))
        key = claim.food_id
        target = targets.get(claim.target_draft_fact_id)
        target_error = _target_error(claim, target, allow_identity_corrections=allow_identity_corrections)
        outcome = (RejectedReportClaim(target_error, claim.food_id, claim.plan_item_id, claim.reference_text)
                   if target_error else _validate_claim(world, candidates, active, claim, target, visual_estimate_message))
        if (retain_unsupported_quantities and isinstance(outcome, RejectedReportClaim)
            and outcome.reason in {"count_authority_unsupported", "measure_authority_unsupported"}):
            outcome = _unresolved(claim, outcome.reason, "authority_limit")
        from .quantity_evidence import evidence_for_claim
        if isinstance(outcome, ValidatedReportFact) and outcome.official_servings is not None:
            from .exact_quantity import exact_for_claim
            exact=exact_for_claim(world,claim,target,outcome)
            if exact<=0 or exact>Fraction(MAX_OFFICIAL_SERVING_MULTIPLIER):
                outcome=_unresolved(claim,'quantity_outside_supported_range','authority_limit')
            else:
                outcome=replace(outcome,official_servings=authoritative_decimal(exact),exact_official_servings=exact)
        if isinstance(outcome, (ValidatedReportFact, UnresolvedReportFact)):
            outcome = replace(outcome, quantity_evidence_json=evidence_for_claim(world, claim, target, outcome))
        if isinstance(outcome, ValidatedReportFact):
            outcome = replace(outcome, target_draft_fact_id=claim.target_draft_fact_id, target_draft_fact=target)
        seen_claims.setdefault(key, []).append((claim, outcome))

    for group in seen_claims.values():
        # Correction may supersede only the same candidate's preceding state or
        # a matching durable draft fact. Otherwise do not let it overwrite facts.
        last_claim, last = group[-1]
        had_preceding_state = any(claim.operation == "state" for claim, _ in group[:-1])
        if len(group) > 1:
            same = all(_equivalent_outcomes(first, outcome, last_claim, last) for first, outcome in group)
            if same:
                group = group[:1]
            elif last_claim.operation == "correction" and all(
                claim.food_id == last_claim.food_id and claim.plan_item_id == last_claim.plan_item_id
                and claim.target_draft_fact_id == last_claim.target_draft_fact_id
                for claim, _ in group
            ):
                group = group[-1:]
            else:
                unresolved.append(UnresolvedReportFact(
                    "contradictory_claims", "user_ambiguity", last_claim.food_id,
                    last_claim.plan_item_id, last_claim.reference_text,
                    quantity_text=last_claim.quantity.text if last_claim.quantity else None,
                    action=last_claim.action, operation=last_claim.operation,
                ))
                continue
        claim, outcome = group[0]
        if claim.operation == "correction" and not had_preceding_state:
            if claim.target_draft_fact_id is None:
                rejected.append(RejectedReportClaim("correction_target_missing", claim.food_id, claim.plan_item_id, claim.reference_text))
                continue
        if isinstance(outcome, ValidatedReportFact):
            accepted.append(outcome)
        elif isinstance(outcome, UnresolvedReportFact):
            unresolved.append(outcome)
        else:
            rejected.append(outcome)
    validated = ValidatedMealReport(world, result.intent, result.report_scope, tuple(accepted), tuple(unresolved), tuple(rejected))
    from .interaction_observer import observe
    observe("validation", validated)
    return validated


def _equivalent_outcomes(a_claim, a, b_claim, b) -> bool:
    if (type(a) is not type(b) or a_claim.food_id != b_claim.food_id
        or a_claim.plan_item_id != b_claim.plan_item_id
        or a_claim.target_draft_fact_id != b_claim.target_draft_fact_id):
        return False
    if isinstance(a, ValidatedReportFact):
        return a.action == b.action and a.official_servings == b.official_servings and a.authority == b.authority
    if isinstance(a, UnresolvedReportFact):
        return a.reason == b.reason and a.action == b.action
    return a.reason == b.reason


def _validated_world_maps(world: MealReportWorld) -> tuple[dict[str, ReportFoodCandidate], dict[str, ReportPlanItem]]:
    if world.active_plan.status != "active" or world.service_date != world.active_plan.plan.service_date:
        raise ReportWorldInvariantError("active report plan is inconsistent")
    if len(world.active_items) != len(world.active_plan.plan.items):
        raise ReportWorldInvariantError("active report item links are incomplete")
    candidates: dict[str, ReportFoodCandidate] = {}
    for candidate in world.candidates:
        if candidate.candidate_id in candidates:
            raise ReportWorldInvariantError("duplicate report candidate ID")
        candidates[candidate.candidate_id] = candidate
        if (candidate.serving != candidate.nutrition_record.serving
            or candidate.canonical_name != candidate.nutrition_record.name
            or candidate.provenance_provider != candidate.nutrition_record.provenance.provider):
            raise ReportWorldInvariantError("candidate record identity is inconsistent")
        if candidate.personal_derived:
            _validate_personal_candidate(world, candidate)
        elif not candidate.materialized:
            raise ReportWorldInvariantError("official candidate has no frozen snapshot")
        if candidate.materialized:
            if candidate.primary_food is None or not candidate.contains_food(candidate.primary_food) or candidate.nutrition_snapshot_id is None:
                raise ReportWorldInvariantError("materialized candidate lacks primary frozen snapshot")
            for food in candidate.foods:
                if (food.source_identifier != candidate.source_identifier
                    or food.content_signature != candidate.content_signature
                    or food.nutrition_snapshot_id != candidate.nutrition_snapshot_id
                    or food.nutrition_record != candidate.nutrition_record
                    or (food.occurrence.service_date != world.service_date and not (
                        "historical_off_menu" in candidate.contexts and food.occurrence.service_date < world.service_date
                        and world.draft is not None and any(
                            fact.historical_offer is not None and any(choice_matches_food(choice, food) for choice in fact.historical_offer.choices)
                            for fact in (*world.draft.resolved_unplanned, *world.draft.unresolved_unplanned))
                    ))):
                    raise ReportWorldInvariantError("candidate frozen food identity changed")
    active: dict[str, ReportPlanItem] = {}
    for item in world.active_items:
        if item.plan_item_id in active or item.candidate_id not in candidates:
            raise ReportWorldInvariantError("active plan link is inconsistent")
        planned = world.active_plan.plan.item_for_id(item.plan_item_id)
        if planned is None or planned != item.item or not candidates[item.candidate_id].contains_food(planned.food):
            raise ReportWorldInvariantError("active plan item does not match frozen candidate")
        active[item.plan_item_id] = item
    if world.prior_plan is None:
        if world.prior_items:
            raise ReportWorldInvariantError("prior links exist without a predecessor")
    else:
        if len(world.prior_items) != len(world.prior_plan.plan.items):
            raise ReportWorldInvariantError("prior report item links are incomplete")
        for prior, planned in zip(world.prior_items, world.prior_plan.plan.items):
            if (prior.candidate_id not in candidates or prior.prior_plan_id != world.prior_plan.plan_id
                or not candidates[prior.candidate_id].contains_food(planned.food)):
                raise ReportWorldInvariantError("prior link is inconsistent")
    return candidates, active


def _validate_personal_candidate(world: MealReportWorld, candidate: ReportFoodCandidate) -> None:
    parent = candidate.derivation_parent
    if parent is None or not is_biscuit_parent(parent) or parent.service_date != world.service_date:
        raise ReportWorldInvariantError("personal Biscuit parent is invalid")
    if not any(parent == food.occurrence for other in world.candidates
               if "current_menu" in other.contexts for food in other.foods):
        raise ReportWorldInvariantError("personal Biscuit parent is outside current report world")
    record, source, signature = derived_biscuit_definition(parent)
    if (candidate.nutrition_record != record or candidate.source_identifier != source
        or candidate.content_signature != signature or not candidate.count_authoritative):
        raise ReportWorldInvariantError("personal Biscuit definition is inconsistent")
    if not candidate.materialized and (candidate.nutrition_snapshot_id is not None or candidate.primary_food is not None):
        raise ReportWorldInvariantError("virtual Biscuit carries unexpected snapshot")


def _validated_draft_targets(world, candidates, active):
    targets = {}
    for target in report_draft_facts(world):
        if target.draft_fact_id in targets:
            raise ReportWorldInvariantError("duplicate draft target")
        if target.fact_kind == "planned":
            link = active.get(target.plan_item_id)
            if link is None or link.candidate_id != target.food_id:
                raise ReportWorldInvariantError("draft planned target is outside active plan")
        elif target.identity_status == "resolved":
            candidate = candidates.get(target.food_id)
            if candidate is None or not _food_matches_candidate(target.fact.food, candidate):
                raise ReportWorldInvariantError("resolved draft target is outside frozen food world")
        elif target.fact.food is not None or target.food_id is not None:
            raise ReportWorldInvariantError("unresolved draft target carries identity authority")
        targets[target.draft_fact_id] = target
    return targets


def _target_error(claim, target, *, allow_identity_corrections=False):
    if claim.target_draft_fact_id is None:
        return None
    if target is None:
        return "unknown_draft_fact_id"
    if claim.plan_item_id != target.plan_item_id:
        return "draft_target_plan_mismatch"
    if (target.identity_status == "resolved" and claim.food_id != target.food_id
        and not (allow_identity_corrections and claim.operation == "correction" and target.fact_kind == "additional")):
        return "draft_target_food_mismatch"
    # Unidentified additional food can acquire a supplied candidate through
    # explicit semantic clarification. The target supplies only fact ownership;
    # _validate_claim still owns all candidate/count/measure/visual authority.
    return None


def _food_matches_candidate(food: ResolvedFood, candidate: ReportFoodCandidate) -> bool:
    return (food.source_identifier == candidate.source_identifier
            and food.content_signature == candidate.content_signature
            and food.nutrition_snapshot_id == candidate.nutrition_snapshot_id
            and food.nutrition_record == candidate.nutrition_record)


def _validate_claim(world, candidates, active, claim, target=None, visual_estimate_message=None):
    candidate = candidates.get(claim.food_id)
    if candidate is None:
        return RejectedReportClaim("unknown_food_id", claim.food_id, claim.plan_item_id, claim.reference_text)
    historical_only = "historical_off_menu" in candidate.contexts and not any(c in candidate.contexts for c in ("current_menu", "active_plan", "prior_plan"))
    from .quantity_evidence import historical_offer_applies
    if historical_only or claim.historical_recipe_selected or historical_offer_applies(target, candidate, claim.operation):
        if target is None or target.fact_kind != "additional" or target.fact.historical_offer is None or claim.plan_item_id is not None:
            return RejectedReportClaim("historical_offer_target_required", claim.food_id, claim.plan_item_id, claim.reference_text)
        offer = target.fact.historical_offer
        try:
            choice, food = offered_food(offer, candidate)
        except ValueError:
            return RejectedReportClaim("historical_offer_membership_required", claim.food_id, claim.plan_item_id, claim.reference_text)
        if target.identity_status == "unresolved" and not claim.historical_recipe_selected:
            return RejectedReportClaim("explicit_historical_selection_required", claim.food_id, claim.plan_item_id, claim.reference_text)
        if target.identity_status == "resolved" and (offer.selected_occurrence_id != choice.occurrence_id or offer.selected_snapshot_id != choice.snapshot_id):
            return RejectedReportClaim("historical_selection_changed", claim.food_id, claim.plan_item_id, claim.reference_text)
        # Retain the offered occurrence as provenance even if a refresh now lists the same snapshot.
        candidate = replace(candidate, primary_food=food)
    item = None
    if claim.plan_item_id is not None:
        item = active.get(claim.plan_item_id)
        if item is None or item.candidate_id != claim.food_id:
            return RejectedReportClaim("plan_item_mismatch", claim.food_id, claim.plan_item_id, claim.reference_text)
    quantity_text = claim.quantity.text if claim.quantity is not None else None
    if claim.action == "skipped":
        return _fact(candidate, item, claim, None, "skipped", quantity_text)
    q = claim.quantity
    assert q is not None
    if q.kind == "unspecified":
        return _unresolved(claim, "missing_quantity", "user_ambiguity")
    if q.kind in {"as_recommended", "fraction_of_recommended", "recommendation_relative"}:
        if item is None:
            return RejectedReportClaim("active_plan_authority_missing", claim.food_id, claim.plan_item_id, claim.reference_text)
        planned = item.planned_official_servings
        if not _positive(planned):
            raise ReportWorldInvariantError("active plan has invalid frozen amount")
        if q.kind == "as_recommended":
            return _fact(candidate, item, claim, planned, "planned_quantity", quantity_text)
        from .exact_quantity import baseline
        multiplier = authoritative_decimal(baseline(item.item)*Fraction(q.value))
        return _bounded_fact(candidate,item,claim,multiplier,"planned_fraction",quantity_text)
    if q.kind == "same_as_draft" and target is not None and target.identity_status == "resolved" and target.food_id != claim.food_id:
        from .quantity_evidence import compatible_quantity
        revalidated = compatible_quantity(target.fact, candidate)
        if revalidated is None:
            unresolved = _unresolved(claim, 'identity_changed_quantity_unverified', 'authority_limit')
            return replace(unresolved, quantity_text=target.fact.quantity_text)
        replacement = claim.model_copy(update={'quantity': revalidated})
        return _validate_claim(world, candidates, active, replacement, target)
    if q.kind == "same_as_draft":
        matches = [target.fact] if target is not None else []
        resolved = [fact for fact in matches if fact.action == "eaten" and fact.quantity_status == "resolved"
                    and fact.official_servings is not None] if claim.plan_item_id is not None else [
                        fact for fact in matches if fact.quantity_status == "resolved" and fact.official_servings is not None]
        if len(resolved) != 1:
            return _unresolved(claim, "draft_quantity_unavailable", "user_ambiguity")
        if (visual_estimate_message is not None and item is None
            and resolved[0].quantity_source == "explicit_semantic_estimate"
            and json.loads(resolved[0].quantity_evidence_json or "{}").get("authority_kind") == "visual_serving_estimate"):
            return _fact(candidate, item, claim, resolved[0].official_servings, "visual_serving_estimate",
                         resolved[0].quantity_text)
        if resolved[0].quantity_source not in {"planned_quantity", "explicit_deterministic"}:
            return RejectedReportClaim("draft_quantity_authority_unsupported", claim.food_id, claim.plan_item_id, claim.reference_text)
        return _fact(candidate, item, claim, resolved[0].official_servings, "resolved_draft", quantity_text)
    if q.kind == 'presentation_unit':
        units = candidate.reportable_units
        if item is not None and item.presentation_binding is not None:
            item.presentation_binding.validate(item.item.food,item.planned_official_servings,item.display_quantity)
            units = item.presentation_binding.units
        unit = next((u for u in units if u.unit_id==q.unit),None)
        if unit is None or not unit.reverse_allowed:
            return RejectedReportClaim('presentation_unit_not_owned',claim.food_id,claim.plan_item_id,claim.reference_text)
        value = Fraction(q.value)
        multiplier=authoritative_decimal(value*unit.official_servings_per_unit)
        return _bounded_fact(candidate,item,claim,multiplier,'frozen_presentation_unit',quantity_text)
    amount = Decimal(q.value)
    if q.kind == "visual_serving_estimate":
        from .visual_comparison import visual_serving_estimate_allowed
        def normalized(text):
            return " ".join(text.casefold().split())
        retained = (target.fact.quantity_text if target is not None and target.fact_kind == "additional"
                    and target.food_id in {None, claim.food_id} else None)
        if (visual_estimate_message is None or item is not None or candidate.personal_derived
            or "current_menu" not in candidate.contexts or candidate.primary_food is None
            or candidate.primary_food.occurrence.service_date != world.service_date
            or claim.historical_recipe_selected
            or not visual_serving_estimate_allowed(candidate.reportable_units)
            or (normalized(q.text) not in normalized(visual_estimate_message)
                and (retained is None or normalized(q.text) != normalized(retained)))):
            return _unresolved(claim, "visual_authority_unavailable", "authority_limit")
        return _bounded_fact(candidate, item, claim, amount, "visual_serving_estimate", quantity_text)
    if q.kind == "count":
        if not candidate.count_authoritative:
            return RejectedReportClaim("count_authority_unsupported", claim.food_id, claim.plan_item_id, claim.reference_text)
        multiplier=authoritative_decimal(Fraction(q.value)/Fraction(candidate.serving.quantity))
        return _bounded_fact(candidate, item, claim, multiplier, "count_each", quantity_text)
    if q.kind == "measure":
        if q.unit is None or _canonical_ounce_unit(q.unit) is None or "oz" not in candidate.explicit_measure_units:
            return RejectedReportClaim("measure_authority_unsupported", claim.food_id, claim.plan_item_id, claim.reference_text)
        serving_amount = candidate.serving.quantity
        if serving_amount is None or not _positive(serving_amount):
            raise ReportWorldInvariantError("direct measure lacks exact serving")
        with localcontext() as context:
            context.prec = 36
            multiplier = amount / serving_amount
        return _bounded_fact(candidate, item, claim, multiplier, "direct_ounce", quantity_text)
    if q.kind == "visual":
        if item is None or item.presentation_binding is None or candidate.primary_food is None:
            return _unresolved(claim, "visual_authority_unavailable", "authority_limit")
        from .visual_comparison import relative_amount
        relative = relative_amount(item.presentation_binding, q.unit, q.value)
        if relative is not None:
            from .exact_quantity import baseline
            amount = authoritative_decimal(baseline(item.item) * relative)
            return _bounded_fact(candidate, item, claim, amount, "visual_comparison", quantity_text)
        if item.presentation_kind not in {PresentationKind.REVERSIBLE_CALIBRATED,PresentationKind.CALIBRATED_VISUAL}:
            return _unresolved(claim, "descriptive_visual_not_reversible", "authority_limit")
        phrase = f"{q.value} {q.unit}"
        try:
            multiplier = item.presentation_binding.official_servings_for_phrase(
                item.item.food, item.planned_official_servings, phrase,
            )
        except (TypeError, ValueError) as error:
            raise ReportWorldInvariantError("frozen presentation binding is inconsistent") from error
        if multiplier is None:
            return _unresolved(claim, "visual_phrase_not_calibrated", "authority_limit")
        return _bounded_fact(candidate, item, claim, multiplier, "frozen_calibration", quantity_text)
    raise ReportWorldInvariantError("unrecognized typed quantity kind")


def _fact(candidate, item, claim, amount, authority, quantity_text):
    if amount is not None and not _positive(amount):
        raise ReportWorldInvariantError("resolved amount is not positive")
    return ValidatedReportFact(
        claim.food_id, candidate, claim.plan_item_id, claim.action, claim.operation,
        claim.reference_text, quantity_text, amount, authority,
        candidate.primary_food, candidate.personal_derived and not candidate.materialized,
    )


def _bounded_fact(candidate, item, claim, amount, authority, quantity_text):
    if not _positive(amount) or amount > MAX_OFFICIAL_SERVING_MULTIPLIER:
        return _unresolved(claim, "quantity_outside_supported_range", "authority_limit")
    return _fact(candidate, item, claim, amount, authority, quantity_text)


def _unresolved(claim, reason, failure_class):
    return UnresolvedReportFact(
        reason, failure_class, claim.food_id, claim.plan_item_id,
        claim.reference_text, quantity_text=claim.quantity.text if claim.quantity else None,
        action=claim.action, operation=claim.operation, target_draft_fact_id=claim.target_draft_fact_id,
    )


def _positive(value: Decimal | None) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value > 0


def _multiply(left: Decimal, right: Decimal) -> Decimal:
    try:
        with localcontext() as context:
            context.prec = 36
            return left * right
    except (InvalidOperation, ValueError) as error:
        raise ReportWorldInvariantError("frozen quantity arithmetic failed") from error
