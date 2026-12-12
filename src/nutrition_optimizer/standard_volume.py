"""Exact US customary volume normalization for the US dining catalog.

Only typed measures, plain numeric quantity fragments and authoritative units
participate. No food names, full sentences, densities or utensil sizes are interpreted.
"""
from fractions import Fraction
import re

_US_FL_OUNCES = {
    'fluid ounce': Fraction(1), 'fluid ounces': Fraction(1), 'fl oz': Fraction(1),
    'fl. oz.': Fraction(1), 'floz': Fraction(1),
    'cup': Fraction(8), 'cups': Fraction(8), 'cup (fl)': Fraction(8),
    'tablespoon': Fraction(1,2), 'tablespoons': Fraction(1,2), 'tbsp': Fraction(1,2),
    'teaspoon': Fraction(1,6), 'teaspoons': Fraction(1,6), 'tsp': Fraction(1,6),
}


def volume_factor(unit):
    return _US_FL_OUNCES.get(' '.join((unit or '').casefold().split()))


def supported_volume_units(serving):
    if serving.quantity is None or serving.quantity<=0 or volume_factor(serving.unit) is None:
        return ()
    return ('cup','tablespoon','teaspoon','fluid ounce')


def normalize_volume_quantity(quantity, units):
    """Use an existing owned native unit; preserve the original literal wording."""
    if quantity is None or quantity.kind!='measure':
        return None
    source_factor=volume_factor(quantity.unit)
    if source_factor is None:
        return None
    for unit in units:
        native_factor=volume_factor(unit.normalized_unit)
        if unit.kind!='authoritative_household' or native_factor is None:
            continue
        value=Fraction(quantity.value)*source_factor/native_factor
        if len(str(value.numerator))>36 or len(str(value.denominator))>36:
            return None
        from .meal_report_whole_message import SemanticQuantity
        from .quantity_units import rational_text
        return SemanticQuantity(kind='presentation_unit',value=rational_text(value),
                                unit=unit.unit_id,text=quantity.text)
    return None


def normalize_volume_claim(claim,candidate,item):
    if candidate is None:
        return claim
    units = (item.presentation_binding.units if item is not None and item.presentation_binding is not None
             else candidate.reportable_units)
    owned=next((u for u in units if claim.quantity and u.unit_id==claim.quantity.unit),None)
    literal=literal_measure(claim.quantity)
    # Foreign IDs still fail ordinary ownership validation. An owned ID whose
    # native unit already matches the literal amount follows its existing path.
    use_literal=(literal is not None and (owned is not None and owned.normalized_unit!=literal.unit
        or claim.quantity is not None and not (claim.quantity.unit or '').startswith('unit_')))
    quantity=literal if use_literal else claim.quantity
    normalized=normalize_owned_unit(quantity,units) or normalize_volume_quantity(quantity,units)
    return claim.model_copy(update={'quantity':normalized or quantity})


def literal_measure(quantity):
    """A copied plain physical amount cannot acquire another unit via an ID.

    This parses only an entire numeric quantity fragment, never food identity or
    report intent. The ordinary authority validator still decides conversions.
    """
    if quantity is None or quantity.kind not in {'measure','presentation_unit'}:
        return None
    match=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(oz\.?|ounces?|fl\.?\s*oz\.?|fluid ounces?|cups?|tablespoons?|tbsp|teaspoons?|tsp)\s*',quantity.text or '',re.IGNORECASE)
    if match is None:
        return None
    value,unit=match.groups()
    try:
        if Fraction(value)<=0:return None
    except (ValueError,ZeroDivisionError):
        return None
    unit=' '.join(unit.lower().replace('.','').split())
    if unit in {'oz','ounce','ounces'}:unit='ounce'
    unit={'cups':'cup','tablespoons':'tablespoon','tbsp':'tablespoon',
          'teaspoons':'teaspoon','tsp':'teaspoon','fluid ounces':'fluid ounce',
          'fl oz':'fluid ounce'}.get(unit,unit)
    from .meal_report_whole_message import SemanticQuantity
    return SemanticQuantity(kind='measure',value=value,unit=unit,text=quantity.text)


def normalize_owned_unit(quantity,units):
    """A model may label an owned unit ID as measure; its authority is unchanged."""
    if quantity is None or quantity.kind!='measure':
        return None
    unit=next((u for u in units if u.unit_id==quantity.unit and u.kind!='calibrated_visual'),None)
    if unit is None:
        return None
    from .meal_report_whole_message import SemanticQuantity
    return SemanticQuantity(kind='presentation_unit',value=quantity.value,unit=unit.unit_id,text=quantity.text)
