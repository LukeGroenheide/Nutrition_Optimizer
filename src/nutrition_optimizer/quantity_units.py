"""Recipe-scoped reportable units. No report English or display text is parsed."""
from dataclasses import dataclass, asdict
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from fractions import Fraction
import hashlib
import json

from .physical_quantity import classify_serving_unit, DISCRETE_COUNT_UNIT_CATEGORY


@dataclass(frozen=True, slots=True)
class PresentationUnit:
    unit_id: str
    kind: str
    normalized_unit: str
    singular: str
    plural: str
    source_unit: str
    official_servings_per_unit: Fraction
    recommended_quantity: Fraction | None
    provenance: str
    reverse_allowed: bool = True

    def __post_init__(self):
        if self.kind not in {'exact_authoritative','authoritative_count','authoritative_household','calibrated_visual'}:
            raise ValueError('unreportable unit classification')
        if not self.reverse_allowed or not isinstance(self.official_servings_per_unit, Fraction) or self.official_servings_per_unit <= 0:
            raise ValueError('invalid unit authority')
        if self.recommended_quantity is not None and (not isinstance(self.recommended_quantity,Fraction) or self.recommended_quantity<=0):
            raise ValueError('invalid recommended unit quantity')
        for value in (self.unit_id,self.normalized_unit,self.singular,self.plural,self.source_unit,self.provenance):
            if not isinstance(value,str) or not value.strip(): raise ValueError('unit metadata required')

    def semantic(self):
        return dict(unit_id=self.unit_id,classification=self.kind,unit=self.normalized_unit,
                    singular=self.singular,plural=self.plural,reportable=True,
                    recommended_quantity=rational_text(self.recommended_quantity) if self.recommended_quantity is not None else None)


def rational_text(value):
    return str(value.numerator) if value.denominator==1 else f'{value.numerator}/{value.denominator}'


def authoritative_decimal(value):
    """One final, fixed-precision conversion after all rational arithmetic."""
    with localcontext() as context:
        context.prec=36
        context.rounding=ROUND_HALF_EVEN
        return Decimal(value.numerator)/Decimal(value.denominator)


def units_for_authoritative_amount(amount, ratio):
    """Remove only rational noise that round-trips to the frozen Decimal."""
    value=Fraction(amount)/ratio
    if isinstance(amount,Fraction):
        return value
    compact=value.limit_denominator(1000000)
    return compact if authoritative_decimal(compact*ratio)==amount else value


def _unit(identity, serving, snapshot, signature, kind, normalized, singular, plural, ratio, amount, provenance):
    key=(identity.kind,identity.value,snapshot,signature,serving.quantity,serving.unit,
         kind,normalized,singular,plural,rational_text(ratio),provenance)
    unit_id='unit_'+hashlib.sha256(json.dumps(key,default=str,separators=(',',':')).encode()).hexdigest()[:24]
    return PresentationUnit(unit_id,kind,normalized,singular,plural,serving.unit,ratio,
                            units_for_authoritative_amount(amount,ratio) if amount is not None else None,provenance)


# These describe provider units, never user phrases. No density/shape conversion.
_COUNT_NAMES={'each':('item','items'),'ea':('item','items'),'count':('item','items'),
              'item':('item','items'),'items':('item','items'),'piece':('piece','pieces'),'pieces':('piece','pieces'),
              'slice':('slice','slices'),'slices':('slice','slices'),'stick':('stick','sticks'),'sticks':('stick','sticks'),
              'patty':('patty','patties'),'patties':('patty','patties'),'roll':('roll','rolls'),'rolls':('roll','rolls')}
_HOUSEHOLD={alias:names for names,aliases in [
    (('cup','cups'),('cup','cups','cup (fl)')),
    (('tablespoon','tablespoons'),('tablespoon','tablespoons','tbsp')),
    (('teaspoon','teaspoons'),('teaspoon','teaspoons','tsp')),
    (('scoop','scoops'),('scoop','scoops')),
    (('ladle','ladles'),('ladle','ladles')),
    (('fluid ounce','fluid ounces'),('fluid ounce','fluid ounces')),
] for alias in aliases}


def source_units(identity, serving, snapshot, signature, amount=None):
    if serving.quantity is None or serving.quantity<=0 or not serving.unit:
        return ()
    unit=serving.unit.strip().casefold()
    if classify_serving_unit(unit)==DISCRETE_COUNT_UNIT_CATEGORY:
        singular,plural=_COUNT_NAMES[unit];kind='authoritative_count'
    elif unit in _HOUSEHOLD:
        singular,plural=_HOUSEHOLD[unit];kind='authoritative_household'
    elif classify_serving_unit(unit)=='continuous':
        singular=plural=unit;kind='exact_authoritative'
    else:
        return ()
    return (_unit(identity,serving,snapshot,signature,kind,singular,singular,plural,
                  1/Fraction(serving.quantity),amount,'authoritative source serving'),)


def binding_units(binding):
    units=list(source_units(binding.source_identifier,binding.official_serving,binding.nutrition_snapshot_id,
                            binding.content_signature,binding.exact_official_servings or binding.official_servings))
    return tuple(units)+_calibrated_units(binding)


def _calibrated_units(binding):
    units=[]
    calibration=binding.calibration
    if calibration is not None:
        units.append(_unit(binding.source_identifier,binding.official_serving,binding.nutrition_snapshot_id,binding.content_signature,
            'calibrated_visual',calibration.presentation_unit_singular,calibration.presentation_unit_singular,
            calibration.presentation_unit_plural,1/Fraction(calibration.presentation_units_per_official_serving),
            binding.exact_official_servings or binding.official_servings,calibration.provenance))
        if calibration.whole_items_per_official_serving is not None:
            units.append(_unit(binding.source_identifier,binding.official_serving,binding.nutrition_snapshot_id,binding.content_signature,
                'calibrated_visual',calibration.whole_item_singular,calibration.whole_item_singular,calibration.whole_item_plural,
                1/Fraction(calibration.whole_items_per_official_serving),binding.exact_official_servings or binding.official_servings,calibration.provenance))
    return tuple(units)


def validate_binding_units(binding):
    units=binding.reportable_units
    if not isinstance(units,tuple) or len({u.unit_id for u in units})!=len(units):
        raise ValueError('duplicate or invalid frozen units')
    native=tuple(u for u in units if u.kind!='calibrated_visual')
    source=source_units(binding.source_identifier,binding.official_serving,binding.nutrition_snapshot_id,binding.content_signature)
    if binding.format_version >= 3 and len(native)!=len(source):
        raise ValueError('native unit authority missing or invented')
    for unit in native:
        expected=source[0]
        if (unit.kind!=expected.kind or unit.source_unit!=binding.official_serving.unit
                or unit.official_servings_per_unit!=expected.official_servings_per_unit
                or unit.provenance!='authoritative source serving'):
            raise ValueError('unit differs from authoritative source serving')
        # Frozen names and IDs survive vocabulary changes. Their ratio and
        # recommendation still have to match this exact source and binding.
        frozen=_unit(binding.source_identifier,binding.official_serving,binding.nutrition_snapshot_id,binding.content_signature,
            unit.kind,unit.normalized_unit,unit.singular,unit.plural,unit.official_servings_per_unit,
            binding.exact_official_servings or binding.official_servings,unit.provenance)
        if unit!=frozen:
            raise ValueError('invalid frozen unit identity or recommendation')
    if units!=native+_calibrated_units(binding):
        raise ValueError('unit differs from frozen calibration')


def encode_unit(unit):
    result=asdict(unit)
    for key in ('official_servings_per_unit','recommended_quantity'):
        ratio=result[key]
        result[key]=None if ratio is None else dict(numerator=str(ratio.numerator),denominator=str(ratio.denominator))
    return result


def decode_unit(data):
    values=dict(data)
    for key in ('official_servings_per_unit','recommended_quantity'):
        value=values[key]
        if value is not None:
            if set(value)!={'numerator','denominator'} or any(not isinstance(v,str) or not v.isdigit() or len(v)>256 for v in value.values()):
                raise ValueError('invalid rational unit metadata')
            values[key]=Fraction(int(value['numerator']),int(value['denominator']))
    return PresentationUnit(**values)
