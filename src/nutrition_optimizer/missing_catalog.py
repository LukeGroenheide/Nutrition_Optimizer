"""Frozen generic historical recipe provenance, independent of consumption context."""
from __future__ import annotations

from dataclasses import dataclass, replace, asdict
import unicodedata
import json
from datetime import date, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .durable_state import MealReportDraft, DraftUnplannedItem, PersistedMealPlan
    from .fdmealplanner.catalog import OfficialNutritionCatalog
    from .food_resolution import ResolvedFood
    from .meal_report_world import MealReportWorld, ReportFoodCandidate
    from .meal_report_validation import ValidatedMealReport


HISTORICAL_POLICY_VERSION = 2


def normalize_food_reference(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split()).strip(" .!?")


def identify_missing_catalog(report):
    # Only a typed zero-match identity is eligible; current ambiguity is not.
    return replace(report,unresolved=tuple(replace(item,reason='missing_catalog',failure_class='authority_limit')
        if item.food_id is None and not item.candidate_ids and item.reason=='unrecognized_reference' else item
        for item in report.unresolved))


def preparation_routing_context(draft):
    pending=[item for item in draft.unplanned_items if item.identity_status=='unresolved' and item.historical_offer is not None]
    if not pending:return None
    return dict(meal_slot=draft.persisted_plan.meal_slot,question_type='missing_catalog_food_preparation',
        foods=[item.food_text for item in pending],last_question=draft.last_prompt)


@dataclass(frozen=True, slots=True)
class HistoricalRecipeChoice:
    occurrence_id: int
    snapshot_id: int
    provider: str
    source_kind: str
    source_value: str
    content_signature: str
    name: str
    preparation: str
    historical_date: str
    historical_meal: str | None = None
    serving_text: str | None = None


@dataclass(frozen=True, slots=True)
class HistoricalRecipeOffer:
    policy_version: int
    revision: int
    choices: tuple[HistoricalRecipeChoice, ...]
    selected_occurrence_id: int | None = None
    selected_snapshot_id: int | None = None
    selection_event_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.policy_version) is not int or type(self.revision) is not int or self.policy_version not in {1,HISTORICAL_POLICY_VERSION} or self.revision != 1:
            raise ValueError("unsupported frozen historical offer version")
        if not isinstance(self.choices, tuple) or any(not isinstance(c, HistoricalRecipeChoice) for c in self.choices):
            raise ValueError("historical offer choices must be typed")
        if len(self.choices) > 12 or len({(c.provider,c.source_kind,c.source_value,c.content_signature) for c in self.choices}) != len(self.choices):
            raise ValueError("historical offer membership is not bounded and unique")
        for choice in self.choices:
            validate_choice_identity(choice)
        selected = (self.selected_occurrence_id, self.selected_snapshot_id, self.selection_event_id)
        if any(x is not None for x in selected):
            if not all(x is not None for x in selected) or type(self.selected_occurrence_id) is not int or type(self.selected_snapshot_id) is not int or not isinstance(self.selection_event_id, str) or not self.selection_event_id.strip():
                raise ValueError("historical selection needs complete authority state")
            if not any((c.occurrence_id, c.snapshot_id) == selected[:2] for c in self.choices):
                raise ValueError("selected recipe is outside frozen offer")

    def to_json(self) -> str:
        data=asdict(self)
        if self.policy_version==1:
            for choice in data['choices']:
                choice.pop('historical_meal',None);choice.pop('serving_text',None)
        return json.dumps(data,sort_keys=True,separators=(',',':'))

    @classmethod
    def from_json(cls, text: str) -> HistoricalRecipeOffer:
        value = json.loads(text)
        value["choices"] = tuple(HistoricalRecipeChoice(**c) for c in value["choices"])
        return cls(**value)


def validate_choice_identity(choice: HistoricalRecipeChoice) -> None:
    if (choice.provider != 'FDMealPlanner' or not all(isinstance(x,str) and x.strip() for x in
            (choice.source_kind,choice.source_value,choice.content_signature,choice.name,choice.preparation))
        or len(choice.content_signature)!=64 or any(c not in '0123456789abcdef' for c in choice.content_signature)
        or type(choice.occurrence_id) is not int or choice.occurrence_id<=0
        or type(choice.snapshot_id) is not int or choice.snapshot_id<=0):
        raise ValueError('historical choice lacks exact provenance')
    date.fromisoformat(choice.historical_date)


def choice_matches_food(choice: HistoricalRecipeChoice, food: ResolvedFood) -> bool:
    return (food.occurrence.occurrence_id == choice.occurrence_id
            and food.nutrition_snapshot_id == choice.snapshot_id
            and food.source_identifier.kind == choice.source_kind
            and food.source_identifier.value == choice.source_value
            and food.content_signature == choice.content_signature
            and food.record.provenance.record_type == "recipe"
            and food.source_identifier in food.record.provenance.identifiers
            and food.record.provenance.provider == choice.provider
            and food.record.name == choice.name
            and food.occurrence.service_date.isoformat() == choice.historical_date)


def load_offered_food(catalog: OfficialNutritionCatalog, choice: HistoricalRecipeChoice, report_date: date) -> ResolvedFood:
    from .food_resolution import ResolvedFood
    validate_choice_identity(choice)
    occurrence = catalog.get_occurrence_by_id(choice.occurrence_id)
    snapshot = catalog.get_snapshot_by_id(choice.snapshot_id)
    if occurrence is None or snapshot is None or occurrence.service_date >= report_date:
        raise ValueError("historical offer provenance is unavailable or not historical")
    food = ResolvedFood(choice.name, occurrence, (occurrence,), occurrence.source_identifier,
                        occurrence.content_signature, occurrence.nutrition_snapshot_id,
                        occurrence.nutrition_record, "exact_name")
    if not choice_matches_food(choice, food) or snapshot.record != food.record:
        raise ValueError("historical offer snapshot identity changed")
    return food


def offered_food(offer: HistoricalRecipeOffer, candidate: ReportFoodCandidate) -> tuple[HistoricalRecipeChoice, ResolvedFood]:
    matches = [(choice, food) for choice in offer.choices for food in candidate.foods
               if choice_matches_food(choice, food)]
    if len(matches) != 1:
        raise ValueError("candidate is not one exact frozen historical choice")
    return matches[0]


def select_offer(offer: HistoricalRecipeOffer, choice: HistoricalRecipeChoice, source_event_id: str) -> HistoricalRecipeOffer:
    return replace(offer, selected_occurrence_id=choice.occurrence_id,
                   selected_snapshot_id=choice.snapshot_id, selection_event_id=source_event_id)


def missing_catalog_prompt(plan,facts):
    lines=[]
    for fact in facts:
        if fact.historical_offer is None or fact.identity_status!='unresolved':continue
        prefix=f'I couldn\'t match “{fact.food_text}” to the saved {plan.meal_slot} menu. '
        if fact.identity_unresolved_reason=='unknown_preparation':
            lines.append(prefix+'Its preparation is unknown. I have kept the reported amount and have not logged it.')
        elif fact.historical_offer.choices:
            choices='; '.join(f'{c.name} ({c.serving_text or "historical nutrition record"}; {c.historical_date})' for c in fact.historical_offer.choices)
            lines.append(prefix+'Historical nutrition choices: '+choices+'. Which exact recipe matches what you ate? I have kept the reported amount and have not logged it.')
        else:
            lines.append(prefix+'No verified matching historical nutrition record was found. I have kept the reported amount and have not logged it. '
                         'Tell me the correct menu item, ask me to leave this item out, or say "cancel this report".')
    return '\n'.join(lines) or None
