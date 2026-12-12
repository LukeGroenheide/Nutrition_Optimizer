"""Exact arithmetic over frozen source units and recommendation baselines."""
from fractions import Fraction

from .physical_quantity import physical_quantity_for, PhysicalQuantityError
from .quantity_units import authoritative_decimal, rational_text


def ratio_data(value):
    return dict(numerator=str(value.numerator),denominator=str(value.denominator))


def read_ratio(value):
    if (not isinstance(value,dict) or set(value)!={'numerator','denominator'}
        or any(not isinstance(v,str) or not v.isdigit() or len(v)>256 for v in value.values())):
        raise ValueError('invalid exact quantity ratio')
    result=Fraction(int(value['numerator']),int(value['denominator']))
    if result<=0:
        raise ValueError('exact quantity must be positive')
    return result


def source_baseline(food, amount):
    """Recover a source-count invariant, never a guessed display fraction.

    The optimizer already guarantees whole physical counts. Reconstruct their
    exact serving ratio and require its Decimal boundary to equal stored state.
    Continuous/legacy amounts without such evidence retain their exact Decimal.
    """
    try:
        physical=physical_quantity_for(food.record.serving,amount)
    except PhysicalQuantityError:
        return Fraction(amount)
    if physical.is_discrete_count:
        exact=Fraction(physical.amount)/Fraction(food.record.serving.quantity)
        if authoritative_decimal(exact)!=amount:
            raise ValueError('source-count baseline does not round-trip')
        return exact
    return Fraction(amount)


def baseline(item):
    binding=item.presentation_binding
    exact=getattr(binding,'exact_official_servings',None)
    return exact if exact is not None else source_baseline(item.food,item.recommended_official_servings)


def exact_for_claim(world,claim,target,outcome):
    from .quantity_evidence import compatible_quantity
    import json
    candidate=world.candidate_for_id(claim.food_id); q=claim.quantity
    item=next((i for i in world.active_items if i.plan_item_id==claim.plan_item_id),None)
    if q.kind=='same_as_draft':
        if target is None:
            raise ValueError('resolved draft authority missing')
        if target.food_id!=claim.food_id:
            q=compatible_quantity(target.fact,candidate)
            if q is None:
                raise ValueError('incompatible quantity authority')
        elif target.fact.quantity_evidence_json:
            prior=json.loads(target.fact.quantity_evidence_json)
            if prior['version']==2:
                return read_ratio(prior['exact_official_servings'])
            expression=prior['expression'];unit=prior.get('unit')
            if unit is not None and expression['kind'] in {'count','measure','presentation_unit'}:
                return Fraction(expression['value'])*read_ratio(unit['official_servings_per_unit'])
            return Fraction(outcome.official_servings)
        else:
            # Archival amounts keep their stored semantics, without inventing
            # a historical reported expression or calibrated inverse.
            return Fraction(outcome.official_servings)
    if q.kind in {'as_recommended','fraction_of_recommended','recommendation_relative'}:
        exact=baseline(item.item)
        return exact if q.kind=='as_recommended' else exact*Fraction(q.value)
    if q.kind=='presentation_unit':
        units=item.presentation_binding.units if item is not None and item.presentation_binding is not None else candidate.reportable_units
        unit=next(u for u in units if u.unit_id==q.unit)
        return Fraction(q.value)*unit.official_servings_per_unit
    if q.kind in {'count','measure'}:
        return Fraction(q.value)/Fraction(candidate.serving.quantity)
    if q.kind == 'visual_serving_estimate':
        return Fraction(q.value)
    if q.kind=='visual':
        from .visual_comparison import relative_amount
        relative = relative_amount(item.presentation_binding, q.unit, q.value)
        if relative is not None:
            return baseline(item.item) * relative
        calibration=item.presentation_binding.calibration
        normalize=lambda s:' '.join(s.casefold().split())
        if normalize(q.unit) in {normalize(a) for a in calibration.presentation_aliases}:
            divisor=calibration.presentation_units_per_official_serving
        elif normalize(q.unit) in {normalize(a) for a in calibration.whole_item_aliases}:
            divisor=calibration.whole_items_per_official_serving
        else:
            raise ValueError('visual quantity lacks an exact frozen unit')
        return Fraction(q.value)/Fraction(divisor)
    raise ValueError('quantity has no exact authority')


def render_unit(unit,amount):
    number=rational_text(amount)
    if unit.normalized_unit=='item':
        return number+' ×'
    if unit.normalized_unit in {'ounce','ounces','ounce cooked weight','ounces cooked weight'}:
        return number+(' oz cooked weight' if 'cooked' in unit.normalized_unit else ' oz')
    return f'{number} {unit.singular if amount==1 else unit.plural} of'


def evidence_amount(food,fact,binding):
    import json
    from .quantity_units import decode_unit, source_units
    proof=json.loads(fact.quantity_evidence_json)
    exact=read_ratio(proof['exact_official_servings']);expression=proof['expression']
    if proof.get('unit') is not None and expression['kind'] in {'count','measure','presentation_unit'}:
        return render_unit(decode_unit(proof['unit']),Fraction(expression['value']))
    if binding is not None and binding.kind.value=='descriptive_only':
        base=binding.exact_official_servings or source_baseline(food,binding.official_servings)
        relative=exact/base
        if proof.get('approximate_hand_comparison'):
            label = {Fraction(1): 'the suggested portion', Fraction(1, 2): 'half the suggested portion',
                     Fraction(1, 4): 'a quarter of the suggested portion',
                     Fraction(1, 3): 'a third of the suggested portion',
                     Fraction(2, 3): 'two thirds of the suggested portion',
                     Fraction(3, 4): 'three quarters of the suggested portion'}.get(relative)
            return 'about ' + (label or rational_text(relative) + ' × the suggested portion') + ' of'
        return 'the recommended portion of' if relative==1 else f'{rational_text(relative)} × the recommended portion of'
    units=binding.units if binding is not None else source_units(food.source_identifier,food.record.serving,food.nutrition_snapshot_id,food.content_signature)
    amount = rational_text(exact) + ' official servings of'
    if units:
        unit=next((u for u in units if u.kind=='calibrated_visual'),units[0])
        amount = render_unit(unit,exact/unit.official_servings_per_unit)
    return 'about ' + amount if expression['kind'] == 'visual_serving_estimate' else amount
