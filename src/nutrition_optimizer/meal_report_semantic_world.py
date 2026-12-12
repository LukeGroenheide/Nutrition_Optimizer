"""Small, nutrition-free model view of one bounded meal report world."""

from __future__ import annotations

from typing import Any

from .missing_catalog import choice_matches_food
from .meal_report_world import MealReportWorld, ReportFoodCandidate, report_draft_facts


def _food_id_for_draft(world: MealReportWorld, food: object) -> str | None:
    if food is None:
        return None
    for candidate in world.candidates:
        if any(item == food for item in candidate.foods):
            return candidate.candidate_id
    return None


def _candidate(candidate: ReportFoodCandidate, active_ids: list[str], prior: bool) -> dict[str, Any]:
    serving = candidate.serving
    return {
        "food_id": candidate.candidate_id,
        "name": candidate.canonical_name,
        "identity_cues": [cue for cue in candidate.identity_cues if cue.casefold() != candidate.canonical_name.casefold()],
        "station": candidate.primary_food.occurrence.station_name if candidate.primary_food else None,
        "source_class": "personal_derived" if candidate.personal_derived else "official_menu",
        "serving": {
            "quantity": str(serving.quantity) if serving.quantity is not None else None,
            "unit": serving.unit,
            "text": serving.text,
        },
        "quantity_capabilities": {
            "count": candidate.count_authoritative,
            "direct_measure_units": list(candidate.explicit_measure_units),
        },
        "reportable_units": [u.semantic() for u in candidate.reportable_units],
        "active_plan_item_ids": active_ids,
        "from_superseded_prior_recommendation": prior,
        **({"historical_nutrition_reference": True} if "historical_off_menu" in candidate.contexts else {}),
    }


def build_semantic_report_world(world: MealReportWorld) -> dict[str, Any]:
    """Select only identity, wording, and semantic quantity cues for one model call.

    The returned dictionary is JSON-ready. It carries no internal source IDs,
    snapshot IDs, nutrition, stored plan multipliers, or draft database IDs.
    """

    active_by_food: dict[str, list[str]] = {}
    for item in world.active_items:
        active_by_food.setdefault(item.candidate_id, []).append(item.plan_item_id)
    prior_ids = {item.candidate_id for item in world.prior_items}
    names = {candidate.candidate_id: candidate.canonical_name for candidate in world.candidates}
    view: dict[str, Any] = {
        "service_date": world.service_date.isoformat(),
        "meal_slot": world.meal_slot,
        "candidates": [
            _candidate(candidate, active_by_food.get(candidate.candidate_id, []), candidate.candidate_id in prior_ids)
            for candidate in world.candidates
        ],
        "active_recommendation": [
            {
                "plan_item_id": item.plan_item_id,
                "food_id": item.candidate_id,
                "name": names[item.candidate_id],
                "displayed_amount": item.display_quantity,
                **({"priority":item.item.priority} if item.item.priority else {}),
                **({"priority_reason":item.item.priority_reason} if item.item.priority_reason else {}),
                "has_exact_stored_amount": item.planned_official_servings is not None,
                "presentation_authority": item.presentation_kind.value if item.presentation_kind else "unbound",
                "displayed_unit_reportable": item.presentation_kind is not None and item.presentation_kind.value != 'descriptive_only' and bool(item.presentation_binding and item.presentation_binding.units),
                "reportable_units": [u.semantic() for u in item.presentation_binding.units] if item.presentation_binding else [],
                **_hand_comparison(item.presentation_binding),
                "reportable_baseline": "recommended amount; fractions or multiples of that recommendation",

            }
            for item in world.active_items
        ],
        "superseded_prior_recommendation": [
            {
                "food_id": item.candidate_id,
                "name": names[item.candidate_id],
                "displayed_amount": item.display_quantity,
                "presentation_authority": item.presentation_kind.value if item.presentation_kind else "unbound",
            }
            for item in world.prior_items
        ],
        "pending_draft": None,
    }
    if world.draft is not None:
        draft = world.draft
        active_lookup = {item.plan_item_id: item.candidate_id for item in world.active_items}
        facts: list[dict[str, Any]] = []
        for target in report_draft_facts(world):
            item = target.fact
            common = {
                "draft_fact_id": target.draft_fact_id,
                "fact_kind": target.fact_kind,
                "identity_status": target.identity_status,
                "food_id": target.food_id,
                "plan_item_id": target.plan_item_id,
                "quantity_status": item.quantity_status,
            }
            if item.quantity_evidence_json:
                import json
                common['reported_quantity_expression'] = json.loads(item.quantity_evidence_json)['expression']
            if target.fact_kind == "planned":
                common.update(name=names.get(target.food_id), action=item.action,
                              reference_text=item.original_reference_text,
                              quantity_text=item.original_quantity_text)
            else:
                common.update(name=item.food_text, action="eaten",
                              reference_text=item.food_text, quantity_text=item.quantity_text)
            if target.fact_kind == "additional" and item.historical_offer is not None:
                common["historical_recipe_offer"] = {
                    "revision": item.historical_offer.revision,
                    "policy_version": item.historical_offer.policy_version,
                    "authority_state": "selected" if item.historical_offer.selection_event_id else "offered",
                    "choices": [{
                        "food_id": next(c.candidate_id for c in world.candidates if any(choice_matches_food(choice, f) for f in c.foods)),
                        "name": choice.name, "preparation": choice.preparation,
                        "historical_service_date": choice.historical_date,
                    } for choice in item.historical_offer.choices],
                    "instruction": "Only an explicit choice authorizes this historical recipe as a nutrition reference for this fact. Similarity, yes, repetition, or uncertainty do not select it.",
                }
            facts.append(common)
        view["pending_draft"] = {
            "facts": facts,
            "unresolved": [
                {
                    "reason": item.reason,
                    "plan_item_id": item.plan_item_id,
                    "food_text": item.food_text,
                    "quantity_text": item.quantity_text,
                }
                for item in draft.clarifications
            ],
            "last_question": draft.last_question,
        }
        if any(item.historical_offer is not None
               for item in (*draft.resolved_unplanned, *draft.unresolved_unplanned)):
            view["pending_draft"]["report_scope"] = "partial" if any(q.reason == "completion_required" for q in draft.clarifications) else "complete"
    return view


def _hand_comparison(binding):
    from .visual_comparison import anchor
    comparison = anchor(binding)
    if comparison is None:
        return {}
    unit, count = comparison
    return {"approximate_visual_comparison": {"unit": unit, "suggested_count": str(count)}}
