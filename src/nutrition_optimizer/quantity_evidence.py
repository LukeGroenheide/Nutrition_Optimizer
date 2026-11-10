"""Fact-owned typed quantity expression and explicit dependency compatibility."""
import json

from .quantity_units import encode_unit

# These are standard physical measures. Counts, scoops, ladles and calibrated
# shapes belong to a particular food/observation and never transfer by name.
_PORTABLE_UNITS = frozenset({'cup', 'tablespoon', 'teaspoon', 'fluid ounce',
    'ounce', 'ounces', 'ounce cooked weight', 'ounces cooked weight',
    'gram', 'grams', 'kilogram', 'kilograms', 'milligram', 'milligrams',
    'milliliter', 'milliliters', 'millilitre', 'millilitres', 'liter', 'liters',
    'litre', 'litres', 'pound', 'pounds'})


def food_dependency(candidate):
    return dict(provider=candidate.provenance_provider, source_kind=candidate.source_identifier.kind,
        source_value=candidate.source_identifier.value, content_signature=candidate.content_signature)


def historical_offer_applies(target, candidate, operation, *, identity_preserved=False):
    if target is None or target.fact_kind != 'additional' or target.fact.historical_offer is None:
        return False
    if candidate is None:
        return identity_preserved or operation != 'correction'
    from .missing_catalog import choice_matches_food
    return any(choice_matches_food(choice, food)
        for choice in target.fact.historical_offer.choices for food in candidate.foods)


def compatible_quantity(fact, candidate):
    """Re-evaluate a portable expression; never reuse old official servings."""
    if not fact.quantity_evidence_json:
        return None
    evidence = json.loads(fact.quantity_evidence_json)
    expression, old_unit = evidence['expression'], evidence.get('unit')
    if old_unit is None or old_unit['normalized_unit'] not in _PORTABLE_UNITS or old_unit['kind'] == 'calibrated_visual':
        return None
    unit = next((u for u in candidate.reportable_units
        if u.normalized_unit == old_unit['normalized_unit'] and u.kind == old_unit['kind']), None)
    if unit is None:
        from .standard_volume import normalize_volume_quantity
        from .meal_report_whole_message import SemanticQuantity
        return normalize_volume_quantity(SemanticQuantity(kind='measure',value=expression['value'],
            unit=old_unit['normalized_unit'],text=expression.get('text')),candidate.reportable_units)
    from .meal_report_whole_message import SemanticQuantity
    return SemanticQuantity(kind='presentation_unit', value=expression['value'], unit=unit.unit_id,
                            text=expression.get('text'))


def evidence_for_claim(world, claim, target, outcome):
    q = claim.quantity
    if q is None:
        return None
    candidate = world.candidate_for_id(claim.food_id)
    prior = None
    if q.kind == 'same_as_draft' and target is not None:
        if target.food_id == claim.food_id:
            if target.fact.quantity_evidence_json:
                prior=json.loads(target.fact.quantity_evidence_json)
                from .meal_report_whole_message import SemanticQuantity
                q=SemanticQuantity.model_validate(prior['expression'])
            elif getattr(outcome,'exact_official_servings',None) is None:
                return None
        else:
            q = compatible_quantity(target.fact, candidate)
            if q is None:
                return target.fact.quantity_evidence_json
    units = candidate.reportable_units
    item = next((i for i in world.active_items if i.plan_item_id == claim.plan_item_id), None)
    if item is not None and item.presentation_binding is not None:
        units = item.presentation_binding.units
    unit = next((u for u in units if u.unit_id == q.unit), None) if q.kind == 'presentation_unit' else None
    if q.kind in {'count', 'measure'}:
        allowed = lambda u: u.kind == 'authoritative_count' if q.kind == 'count' else u.normalized_unit in {'ounce', 'ounces', 'ounce cooked weight', 'ounces cooked weight'}
        unit = next((u for u in units if allowed(u)), None)
    proof=dict(version=1, expression=q.model_dump(mode='json'), food=food_dependency(candidate),
        unit=encode_unit(unit) if unit else (prior.get('unit') if prior else None), baseline_item_id=claim.plan_item_id)
    exact=getattr(outcome,'exact_official_servings',None)
    if exact is not None:
        from .exact_quantity import ratio_data, baseline
        proof.update(version=2,exact_official_servings=ratio_data(exact),authority_kind=outcome.authority)
        if item is not None and q.kind in {'as_recommended','fraction_of_recommended','recommendation_relative'}:
            from .meal_report_proposal import fingerprint
            frozen=dict(plan_id=world.active_plan.plan_id,plan_item_id=item.plan_item_id,
                exact_official_servings=ratio_data(baseline(item.item)),food=food_dependency(candidate))
            frozen['baseline_id']='baseline_'+fingerprint(frozen)
            proof['baseline']=frozen
        elif prior and prior.get('baseline'):
            proof['baseline']=prior['baseline']
    return json.dumps(proof,sort_keys=True,separators=(',', ':'))


def validate_fact_evidence(fact, food, binding=None, plan_id=None):
    """Recheck frozen proof at proposal creation and immediately before commit."""
    if fact.quantity_evidence_json is None:
        return  # Archival/manual facts retain their pre-existing semantics.
    proof=json.loads(fact.quantity_evidence_json)
    if proof.get('version') not in {1,2}:
        raise ValueError('unsupported quantity evidence codec')
    dependency=dict(provider=food.record.provenance.provider,source_kind=food.source_identifier.kind,
        source_value=food.source_identifier.value,content_signature=food.content_signature)
    if proof['food']!=dependency:
        raise ValueError('quantity evidence belongs to another food version')
    if proof['version']==1:
        return
    from fractions import Fraction
    from .exact_quantity import read_ratio
    from .quantity_units import authoritative_decimal, decode_unit
    exact=read_ratio(proof['exact_official_servings'])
    if authoritative_decimal(exact)!=fact.official_servings:
        raise ValueError('quantity proof differs from persisted serving boundary')
    unit=decode_unit(proof['unit']) if proof.get('unit') else None
    if unit is not None:
        if unit.kind=='calibrated_visual':
            if binding is None or unit not in binding.units:
                raise ValueError('calibrated proof is outside the frozen binding')
        elif unit.official_servings_per_unit!=1/Fraction(food.record.serving.quantity) or unit.source_unit!=food.record.serving.unit:
            raise ValueError('source unit proof differs from authoritative serving')
    expression=proof['expression'];kind=expression['kind']
    if kind in {'count','measure','presentation_unit'}:
        if unit is None or Fraction(expression['value'])*unit.official_servings_per_unit!=exact:
            raise ValueError('reported unit expression differs from exact quantity')
    elif kind in {'as_recommended','fraction_of_recommended','recommendation_relative'}:
        frozen=proof.get('baseline')
        if binding is None or frozen is None or frozen['plan_id']!=plan_id or frozen['plan_item_id']!=fact.plan_item_id:
            raise ValueError('recommendation proof has no matching baseline')
        from .meal_report_proposal import fingerprint
        fields={k:v for k,v in frozen.items() if k!='baseline_id'}
        if frozen.get('baseline_id')!='baseline_'+fingerprint(fields) or frozen.get('food')!=dependency:
            raise ValueError('invalid frozen baseline identity')
        expected=binding.exact_official_servings
        if expected is None:
            from .exact_quantity import source_baseline
            expected=source_baseline(food,binding.official_servings)
        if read_ratio(frozen['exact_official_servings'])!=expected or exact!=expected*(1 if kind=='as_recommended' else Fraction(expression['value'])):
            raise ValueError('recommendation expression differs from frozen baseline')
    elif kind=='visual':
        if binding is None or binding.calibration is None:
            raise ValueError('visual proof requires frozen calibration')
        calibration=binding.calibration
        normalized=' '.join(expression['unit'].casefold().split())
        if normalized in {' '.join(a.casefold().split()) for a in calibration.presentation_aliases}:
            divisor=calibration.presentation_units_per_official_serving
        elif normalized in {' '.join(a.casefold().split()) for a in calibration.whole_item_aliases}:
            divisor=calibration.whole_items_per_official_serving
        else:
            raise ValueError('visual proof unit is outside frozen calibration')
        if exact!=Fraction(expression['value'])/Fraction(divisor):
            raise ValueError('visual expression differs from frozen calibration')
    elif kind!='same_as_draft':
        raise ValueError('unsupported exact quantity expression')
