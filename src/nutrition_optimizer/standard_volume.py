"""Exact US customary volume normalization for the US dining catalog.

Only explicit typed measures and authoritative volume units participate. No food
names, user sentences, weight densities or serving-utensil sizes are interpreted.
"""
from fractions import Fraction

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
    normalized=normalize_volume_quantity(claim.quantity,units)
    return claim.model_copy(update={'quantity':normalized}) if normalized is not None else claim
