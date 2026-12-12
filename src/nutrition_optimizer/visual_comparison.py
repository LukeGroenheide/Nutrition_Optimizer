"""Compare reported hand portions only to the same item's frozen description."""
from fractions import Fraction
import re

from .presentation_binding import PresentationKind

_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "half": Fraction(1, 2)}
# This reads the app's outbound descriptor. The user's words go through OpenClaw.
_SIZE = re.compile(
    r"^(?:(?:about|around|roughly|approximately) )?(?:a (?=two-|one-|half-))?"
    r"(?P<count>an?|one|two|three|half|(?:[1-9]\d?|0)(?:\.\d+)?)"
    r"(?:[- ](?:small|generous|rounded),?)?[- ](?:closed[- ])?(?P<hand>palm|fist)"
    r"(?P<extra>-and-a-half)?[- ]sized,? "
    r"(?:(?:thin|thick|square|rounded) )*(?:mounds?|portions?|pieces?|slices?|stacks?|piles?|groups?)\b")
_SHAPE = re.compile(
    r"^(?:(?:about|roughly|approximately|around) )?(?:a|one) (?:mound|stack|pile|piece|portion) "
    r"(?:(?:roughly|about) )?(?:the size of|as big as) "
    r"(?P<count>a|one|two|three|[1-9](?:\.\d+)?) (?:closed )?(?P<hand>palm|fist)s?\b")
_HAND = re.compile(r"\b(?:palm|fist)s?\b")


def anchor(binding):
    if binding is None or binding.kind != PresentationKind.DESCRIPTIVE_ONLY:
        return None
    text = binding.display_text.casefold().split(';', 1)[0]
    text = text.replace("one and a half", "1.5")
    for glyph, decimal in (("½", ".5"), ("¼", ".25"), ("¾", ".75")):
        text = re.sub(r"(\d*)"+glyph, lambda m: (m[1] or "0")+decimal, text)
    if len(_HAND.findall(text)) != 1 or re.search(r"\b(?:or|each|per)\b", text):
        return None
    match = _SIZE.match(text) or _SHAPE.match(text)
    if not match:
        return None
    token = match["count"]
    count = Fraction(_NUMBERS[token]) if token in _NUMBERS else Fraction(token)
    if match.groupdict().get("extra"):
        count *= Fraction(3, 2)
    return (match["hand"], count) if count > 0 else None


def relative_amount(binding, unit, value):
    comparison = anchor(binding)
    if comparison and unit == comparison[0]:
        return Fraction(value) / comparison[1]
    return None


COMPARISON_GUIDANCE = (
    "When an active item supplies approximate_visual_comparison, interpret natural shorthand in context. "
    "For a reported amount in that same hand comparison use visual, canonical unit fist or palm, "
    "value the decimal number the user ate, and text their original wording. Python compares it to the "
    "displayed amount. One instead of the two shown is value 1; half my palm is 0.5 palm. "
    "Half of what you suggested means half the entire suggested quantity; when that suggestion has a hand "
    "comparison you may express it in those units. Never infer a precise fraction from 'a little less'. "
    "Carry forward an unambiguous food reference on correction. Ask which food or how much only when "
    "needed. For a planned item without a matching comparison keep the visual wording unresolved. "
    "Handfuls, thickness alone and grabbing food do not imply a fist or palm measurement. "
)

ESTIMATE_GUIDANCE = (
    "For an additional food with visual_serving_estimate_allowed, use visual_serving_estimate "
    "only when the user describes a concrete palm or closed-fist size and you can make a reasonable "
    "food-specific estimate from the shape, preparation and listed serving. Interpret natural wording "
    "such as 'covered half my palm' or 'a mound the size of my fist'. A palm excludes fingers. "
    "Use unit palm or fist and value as a coarse multiple of the listed menu serving, in quarter-serving "
    "increments. Copy the user's actual visual wording to text, including from the same pending fact if "
    "the user asks you to estimate it. The user will see and confirm the estimate. A palm has no "
    "universal weight or thickness. If preparation, thickness, or size makes the estimate too uncertain, "
    "keep the original visual amount unresolved. Do not estimate implicit amounts, count-based foods, "
    "unknown foods, or amounts given as actual physical measurements. "
)


def visual_serving_estimate_allowed(units):
    return any(unit.reverse_allowed and unit.normalized_unit in {
        "ounce", "ounces", "ounce cooked weight", "ounces cooked weight", "cup",
    } for unit in units)
