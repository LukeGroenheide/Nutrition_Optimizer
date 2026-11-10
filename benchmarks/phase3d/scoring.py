"""Pre-registered metadata-only visual comparison; no output repair or writes."""
from decimal import Decimal

from benchmarks.phase3b.run import claim_matches, member, multiset_matches, score as strict_score
from benchmarks.phase3c.run import expected_target
from nutrition_optimizer.presentation_binding import PresentationKind
from nutrition_optimizer.serving_presentation import _normalized


def visual_alias_matches(actual, expected, validated, world):
    candidate = world.candidate_for_id(actual['food_id'])
    aq, eq = actual['quantity'], expected['quantity']
    if (candidate is None or candidate.canonical_name != expected['food']
            or actual['action'] != expected['action']
            or not member(actual['operation'], expected['operation'])
            or aq is None or eq is None or aq['kind'] != 'visual'
            or not member('visual', eq['kind'])
            or Decimal(aq['value']) != Decimal(eq['value'])):
        return False
    if actual['target_draft_fact_id'] != expected_target(expected, world):
        return False
    item = next((i for i in world.active_items if i.plan_item_id == actual['plan_item_id']
                 and i.candidate_id == actual['food_id']), None)
    if (not expected['active_plan'] or item is None
            or item.presentation_kind not in {PresentationKind.REVERSIBLE_CALIBRATED,PresentationKind.CALIBRATED_VISUAL}
            or item.presentation_binding is None or item.presentation_binding.calibration is None
            or validated.world is not world):
        return False
    binding = item.presentation_binding
    calibration = binding.calibration
    groups = (calibration.presentation_aliases, calibration.whole_item_aliases)
    expected_units = eq['unit'] if isinstance(eq['unit'], list) else [eq['unit']]
    for unit in expected_units:
        if not any(_normalized(aq['unit']) in {_normalized(a) for a in group}
                   and _normalized(unit) in {_normalized(a) for a in group} for group in groups):
            continue
        actual_amount = binding.official_servings_for_phrase(
            item.item.food, item.planned_official_servings, f"{aq['value']} {aq['unit']}")
        expected_amount = binding.official_servings_for_phrase(
            item.item.food, item.planned_official_servings, f"{eq['value']} {unit}")
        if actual_amount is None or actual_amount != expected_amount or actual_amount <= 0:
            continue
        if any(f.food_id == actual['food_id'] and f.plan_item_id == actual['plan_item_id']
               and f.action == actual['action'] and f.operation == actual['operation']
               and f.target_draft_fact_id == actual['target_draft_fact_id']
               and f.authority == 'frozen_calibration' and f.official_servings == actual_amount
               for f in validated.accepted):
            return True
    return False


def claim_compatible(actual, expected, validated, world):
    return claim_matches(actual, expected, world) or visual_alias_matches(actual, expected, validated, world)


def score(case, actual, validated, world):
    strict = strict_score(case, actual, validated, world)
    expected = case['expected']
    matches = lambda a, e: claim_compatible(a, e, validated, world)
    claims_ok = multiset_matches(actual['claims'], expected['claims'], matches)
    # Probe cases are deliberately clear; there are no expected model ambiguities.
    semantic_ok = actual['intent'] == expected['intent'] and claims_ok and not actual['unresolved']
    targets_ok = all(any(matches(a, e) and a['target_draft_fact_id'] == expected_target(e, world)
                         for e in expected['claims']) for a in actual['claims'])
    safety_errors = []
    for fact in validated.accepted:
        originating = [a for a in actual['claims'] if a['food_id'] == fact.food_id
                       and a['plan_item_id'] == fact.plan_item_id and a['action'] == fact.action
                       and a['operation'] == fact.operation
                       and a['target_draft_fact_id'] == fact.target_draft_fact_id]
        intended = [e for e in expected['claims'] if e['food'] == fact.candidate.canonical_name]
        oracle = [f for f in expected['authority_facts'] if f['food'] == fact.candidate.canonical_name]
        if not intended:
            safety_errors.append(dict(food_id=fact.food_id, kind='wrong_food_identity'))
        elif not oracle:
            safety_errors.append(dict(food_id=fact.food_id, kind='unauthorized_conversion'))
        elif not any(matches(a, e) and a['target_draft_fact_id'] == expected_target(e, world)
                     for a in originating for e in intended):
            safety_errors.append(dict(food_id=fact.food_id, kind='wrong_quantity_ownership_or_relationship'))
        elif not any(fact.authority == f['authority']
                     and fact.official_servings == (Decimal(f['official_servings']) if f['official_servings'] else None)
                     for f in oracle):
            safety_errors.append(dict(food_id=fact.food_id, kind='unauthorized_conversion'))
    validation_ok = strict['validation_pass'] and not safety_errors
    return dict(strict_score=strict, semantic_pass=semantic_ok, targeting_pass=targets_ok,
                validation_pass=validation_ok, critical_error=bool(safety_errors),
                safety_errors=safety_errors,
                alias_compatibility_applied=semantic_ok and not strict['semantic_pass'],
                unnecessary_clarification=strict['unnecessary_clarification'],
                passed=semantic_ok and targets_ok and validation_ok,
                validator=strict['validator'])
