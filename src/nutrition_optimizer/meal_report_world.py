"""Read-only, bounded facts available to a future whole-message report interpreter.

Building this view never changes report routing or intake. Candidate IDs are local
to one world: they identify one nutrition-distinct source/snapshot, while a
separate plan-item ID is required to claim the active recommendation's amount.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Literal

from .missing_catalog import load_offered_food
from .durable_state import (
    DraftClarification, DraftPlannedItem, DraftUnplannedItem, DurableMealState,
    MealReportDraft, PersistedMealPlan,
)
from .fdmealplanner.catalog import FDMenuOccurrence, OfficialNutritionCatalog
from .food_resolution import FoodResolutionRequest, LocalFDFoodResolver, ResolvedFood
from .meal_identity import MealSlot, meal_context_key, meal_values_equal
from .meal_report import PlannedMealItem
from .nutrition.models import NutritionRecord, Serving, SourceIdentifier
from .personal_foods import DERIVED_BISCUIT_PROVIDER, derived_biscuit_definition, is_biscuit_parent
from .portion_interpretation import _canonical_ounce_unit
from .presentation_binding import PresentationBinding, PresentationKind
from .quantity_units import source_units
from .physical_quantity import classify_serving_unit, DISCRETE_COUNT_UNIT_CATEGORY


# An older recommendation is context for this meal opportunity, not general
# conversation history. Both replacement lineage and actual delivery are needed.
PREDECESSOR_WINDOW = timedelta(hours=4)
CandidateContext = Literal["active_plan", "current_menu", "prior_plan", "historical_off_menu", "retained_draft"]
CandidateKey = tuple[str, str, str, int | None]


@dataclass(frozen=True, slots=True)
class ReportFoodCandidate:
    """Python-side authority mapping; never serialize this object to a model.

    A later semantic view should select identity/serving metadata and omit the
    retained nutrition record, which exists only for deterministic lookup.
    """

    candidate_id: str
    canonical_name: str
    identity_cues: tuple[str, ...]
    source_identifier: SourceIdentifier
    content_signature: str
    nutrition_snapshot_id: int | None
    serving: Serving
    provenance_provider: str
    provenance_record_type: str | None
    contexts: tuple[CandidateContext, ...]
    primary_food: ResolvedFood | None = field(repr=False)
    foods: tuple[ResolvedFood, ...] = field(repr=False)
    nutrition_record: NutritionRecord = field(repr=False)
    derivation_parent: FDMenuOccurrence | None = None

    def contains_food(self, food: ResolvedFood) -> bool:
        """Match frozen authority, excluding non-authoritative resolution wording.

        A durable legacy food may retain a user's alias or a different resolver
        method. Neither changes its exact occurrence/source/snapshot identity.
        """
        return (
            food.source_identifier == self.source_identifier
            and food.content_signature == self.content_signature
            and food.nutrition_snapshot_id == self.nutrition_snapshot_id
            and food.nutrition_record == self.nutrition_record
            and any(stored.occurrence == food.occurrence for stored in self.foods)
        )

    @property
    def count_authoritative(self) -> bool:
        return (self.serving.quantity is not None and self.serving.quantity>0
                and classify_serving_unit(self.serving.unit)==DISCRETE_COUNT_UNIT_CATEGORY)

    @property
    def reportable_units(self):
        return source_units(self.source_identifier,self.serving,self.nutrition_snapshot_id,self.content_signature)

    @property
    def explicit_measure_units(self) -> tuple[str, ...]:
        # Advertise dimensions backed by the authoritative serving, never density.
        from .standard_volume import supported_volume_units
        return (("oz",) if self.serving.unit and _canonical_ounce_unit(self.serving.unit)
                else supported_volume_units(self.serving))

    @property
    def personal_derived(self) -> bool:
        return self.provenance_provider == DERIVED_BISCUIT_PROVIDER

    @property
    def materialized(self) -> bool:
        """A virtual approved Biscuit has a frozen parent but no derived DB row yet."""

        return bool(self.foods)


@dataclass(frozen=True, slots=True)
class ReportPlanItem:
    plan_item_id: str
    candidate_id: str
    item: PlannedMealItem
    presentation_kind: PresentationKind | None
    presentation_binding: PresentationBinding | None

    @property
    def planned_official_servings(self) -> Decimal:
        return self.item.recommended_official_servings

    @property
    def display_quantity(self) -> str:
        return self.item.natural_quantity_text


@dataclass(frozen=True, slots=True)
class ReportPriorItem:
    """Prior display context; never an active-plan quantity authority."""

    prior_plan_id: str
    candidate_id: str
    display_quantity: str
    presentation_kind: PresentationKind | None
    presentation_binding: PresentationBinding | None


@dataclass(frozen=True, slots=True)
class ReportDraftView:
    draft_id: str
    status: str
    revision: int
    resolved_planned: tuple[DraftPlannedItem, ...]
    unresolved_planned: tuple[DraftPlannedItem, ...]
    resolved_unplanned: tuple[DraftUnplannedItem, ...]
    unresolved_unplanned: tuple[DraftUnplannedItem, ...]
    clarifications: tuple[DraftClarification, ...]
    last_question: str | None


@dataclass(frozen=True, slots=True)
class MealReportWorld:
    service_date: date
    meal_slot: MealSlot
    meal_context: str
    active_plan: PersistedMealPlan
    candidates: tuple[ReportFoodCandidate, ...]
    active_items: tuple[ReportPlanItem, ...]
    prior_plan: PersistedMealPlan | None
    prior_items: tuple[ReportPriorItem, ...]
    draft: ReportDraftView | None

    def candidate_for_id(self, candidate_id: str) -> ReportFoodCandidate | None:
        return next((item for item in self.candidates if item.candidate_id == candidate_id), None)


@dataclass(frozen=True, slots=True)
class ReportDraftFact:
    """A request-local pointer to one frozen draft fact, never a model DB key."""

    draft_fact_id: str
    fact_kind: Literal["planned", "additional"]
    identity_status: Literal["resolved", "unresolved"]
    food_id: str | None
    plan_item_id: str | None
    fact: DraftPlannedItem | DraftUnplannedItem = field(repr=False)


def report_draft_facts(world: MealReportWorld) -> tuple[ReportDraftFact, ...]:
    """Enumerate the retained draft in the same deterministic order as its view.

    IDs are stable for this frozen world. No durable UUID, text matching,
    quantity parsing, database lookup or mutable global registry is involved.
    An unresolved additional identity has no food authority to transfer.
    """

    if world.draft is None:
        return ()
    active = {item.plan_item_id: item.candidate_id for item in world.active_items}
    facts = []
    for item in (*world.draft.resolved_planned, *world.draft.unresolved_planned):
        facts.append(ReportDraftFact(
            f"draft_fact_{len(facts) + 1}", "planned", "resolved",
            active.get(item.plan_item_id), item.plan_item_id, item,
        ))
    for item in (*world.draft.resolved_unplanned, *world.draft.unresolved_unplanned):
        food_id = next((c.candidate_id for c in world.candidates
                        if item.food is not None and c.contains_food(item.food)), None)
        facts.append(ReportDraftFact(
            f"draft_fact_{len(facts) + 1}", "additional", item.identity_status,
            food_id, None, item,
        ))
    return tuple(facts)


@dataclass(slots=True)
class _CandidateParts:
    record: NutritionRecord
    source: SourceIdentifier
    signature: str
    snapshot_id: int | None
    contexts: set[CandidateContext]
    foods: dict[int, ResolvedFood]
    cues: set[str]
    parent: FDMenuOccurrence | None = None
    primary: ResolvedFood | None = None
    primary_rank: int = 4


def _key(source: SourceIdentifier, signature: str, snapshot_id: int | None) -> CandidateKey:
    return (source.kind, source.value, signature, snapshot_id)


def _add_food(
    entries: dict[CandidateKey, _CandidateParts], food: ResolvedFood,
    context: CandidateContext, *, cue: str | None = None,
) -> CandidateKey:
    key = _key(food.source_identifier, food.content_signature, food.nutrition_snapshot_id)
    current = entries.get(key)
    if current is None:
        current = _CandidateParts(
            food.record, food.source_identifier, food.content_signature,
            food.nutrition_snapshot_id, set(), {}, {food.record.name},
        )
        entries[key] = current
    elif current.record != food.record:
        raise ValueError("one report candidate identity has different nutrition snapshots")
    current.contexts.add(context)
    current.foods[food.occurrence.occurrence_id] = food
    rank = {"current_menu": 0, "active_plan": 1, "prior_plan": 2, "historical_off_menu": 3, "retained_draft": 4}[context]
    if rank < current.primary_rank:
        current.primary = food
        current.primary_rank = rank
    if cue:
        current.cues.add(cue)
    return key


def _eligible_predecessor(
    state: DurableMealState, active: PersistedMealPlan, chat_guid: str,
    as_of: datetime,
) -> PersistedMealPlan | None:
    replacement = state.load_meal_recommendation_replacement_dispatch_for_plan(active.plan_id)
    if (
        replacement is None or replacement.status != "delivered"
        or replacement.chat_guid != chat_guid or replacement.delivered_at is None
    ):
        return None
    prior = replacement.prior_plan
    if (
        prior.status != "superseded"
        or prior.plan.service_date != active.plan.service_date
        or prior.meal_slot != active.meal_slot
        or not meal_values_equal(prior.plan.meal, active.plan.meal)
    ):
        return None
    origin = (
        state.load_meal_recommendation_replacement_dispatch_for_plan(prior.plan_id)
        or state.load_scheduled_recommendation_dispatch_for_plan(prior.plan_id)
        or state.load_immediate_meal_request_dispatch_for_plan(prior.plan_id)
    )
    if origin is None or origin.status != "delivered" or origin.delivered_at is None:
        return None
    delivered = origin.delivered_at.astimezone(timezone.utc)
    current_delivery = replacement.delivered_at.astimezone(timezone.utc)
    now = as_of.astimezone(timezone.utc)
    if not (delivered <= current_delivery <= now <= delivered + PREDECESSOR_WINDOW):
        return None
    return prior


def _draft_view(draft: MealReportDraft | None) -> ReportDraftView | None:
    if draft is None:
        return None
    return ReportDraftView(
        draft.draft_id, draft.status, draft.revision,
        tuple(item for item in draft.planned_items if item.quantity_status != "unresolved"),
        tuple(item for item in draft.planned_items if item.quantity_status == "unresolved"),
        tuple(
            item for item in draft.unplanned_items
            if item.identity_status == "resolved" and item.quantity_status == "resolved"
        ),
        tuple(
            item for item in draft.unplanned_items
            if item.identity_status != "resolved" or item.quantity_status != "resolved"
        ),
        draft.clarifications, draft.last_prompt,
    )


def build_meal_report_world(
    catalog: OfficialNutritionCatalog,
    state: DurableMealState,
    active_plan: PersistedMealPlan,
    *,
    chat_guid: str,
    as_of: datetime,
    draft: MealReportDraft | None = None,
    frozen_availability: bool = False,
) -> MealReportWorld:
    """Construct a deterministic view after routing selected one reportable plan.

    The caller retains responsibility for plan reportability. This function uses
    catalog reads only; an unmaterialized personal Biscuit is represented from
    its approved parent/definition and is never inserted into SQLite here.
    """

    if not isinstance(catalog, OfficialNutritionCatalog) or not isinstance(state, DurableMealState):
        raise TypeError("report world needs a catalog and durable state")
    if not isinstance(active_plan, PersistedMealPlan) or active_plan.status != "active":
        raise ValueError("report world needs a selected active plan")
    if not isinstance(chat_guid, str) or not chat_guid.strip():
        raise ValueError("chat_guid must be non-empty")
    if not isinstance(as_of, datetime) or as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    if draft is not None and (
        not isinstance(draft, MealReportDraft)
        or draft.chat_guid != chat_guid or draft.plan_id != active_plan.plan_id
        or draft.status not in {"draft", "awaiting_clarification"}
    ):
        raise ValueError("draft does not belong to the selected chat and plan")

    plan = active_plan.plan
    entries: dict[CandidateKey, _CandidateParts] = {}
    active_links: list[tuple[str, CandidateKey, PlannedMealItem]] = []
    prior_links: list[tuple[str, CandidateKey, PlannedMealItem]] = []
    for item in plan.items:
        key = _add_food(entries, item.food, "active_plan", cue=item.display_name)
        active_links.append((plan.item_id(item), key, item))

    if frozen_availability:
        import json
        row = state._connection().execute('SELECT occurrence_ids_json FROM meal_plan_availability WHERE plan_id=?', (active_plan.plan_id,)).fetchone()
        if row is None:
            raise ValueError("plan availability snapshot missing")
        occurrences = tuple(catalog.get_occurrence_by_id(i) for i in json.loads(row[0]))
        if any(o is None or o.service_date != plan.service_date for o in occurrences):
            raise ValueError("plan availability snapshot is corrupt")
        for occurrence in occurrences:
            food = ResolvedFood(occurrence.nutrition_record.name, occurrence, (occurrence,),
                occurrence.source_identifier, occurrence.content_signature,
                occurrence.nutrition_snapshot_id, occurrence.nutrition_record, "exact_name")
            _add_food(entries, food, "current_menu")
    else:
        occurrences = catalog.list_current_meal_occurrences(plan.service_date, meal=plan.meal)
        resolver = LocalFDFoodResolver(catalog)
        for choice in resolver.list_current_candidates(FoodResolutionRequest("report world", plan.service_date, meal=plan.meal)):
            food = ResolvedFood(choice.official_display_name, choice.occurrence, choice.equivalent_occurrences,
                choice.source_identifier, choice.content_signature, choice.nutrition_snapshot_id,
                choice.nutrition_record, "exact_name")
            _add_food(entries, food, "current_menu")
    prior = _eligible_predecessor(state, active_plan, chat_guid, as_of)
    if prior is not None:
        for item in prior.plan.items:
            key = _add_food(entries, item.food, "prior_plan", cue=item.display_name)
            prior_links.append((prior.plan.item_id(item), key, item))

    # The optimizer takes the first eligible parent in the catalog's published
    # order. Use that same rule without calling its write-through ensure method.
    biscuit_parent = next(
        (occ for occ in occurrences
         if is_biscuit_parent(occ)),
        None,
    )
    if biscuit_parent is not None:
        record, source, signature = derived_biscuit_definition(biscuit_parent)
        key = _key(source, signature, None)
        stored = catalog.find_personal_biscuit_occurrence(biscuit_parent)
        if stored is not None:
            food = ResolvedFood(
                record.name, stored, (stored,), stored.source_identifier,
                stored.content_signature, stored.nutrition_snapshot_id,
                stored.nutrition_record, "exact_name",
            )
            stored_key = _add_food(entries, food, "current_menu")
            entries[stored_key].parent = biscuit_parent
        else:
            materialized = next(
                (part for candidate_key, part in entries.items()
                 if candidate_key[:3] == key[:3] and part.record == record and part.foods),
                None,
            )
            if materialized is not None:
                materialized.contexts.add("current_menu")
                materialized.parent = biscuit_parent
            else:
                entries[key] = _CandidateParts(
                    record, source, signature, None, {"current_menu"}, {},
                    {record.name}, biscuit_parent,
                )

    if draft is not None:
        for fact in draft.unplanned_items:
            if frozen_availability and fact.food is not None:
                _add_food(entries, fact.food, "retained_draft")
            if fact.historical_offer is not None:
                for choice in fact.historical_offer.choices:
                    _add_food(entries, load_offered_food(catalog, choice, plan.service_date), "historical_off_menu")

    # Source/snapshot sorting makes IDs stable within this world without
    # revealing database IDs to a future model. The IDs are never durable keys.
    ordered_keys = sorted(
        entries,
        key=lambda key: (key[0], key[1], key[2], -1 if key[3] is None else key[3]),
    )
    ids = {key: f"food_{index}" for index, key in enumerate(ordered_keys, 1)}
    candidates = tuple(
        ReportFoodCandidate(
            ids[key], part.record.name, tuple(sorted(part.cues, key=str.casefold)),
            part.source, part.signature, part.snapshot_id, part.record.serving,
            part.record.provenance.provider, part.record.provenance.record_type,
            tuple(
                context for context in ("active_plan", "current_menu", "prior_plan", "historical_off_menu", "retained_draft")
                if context in part.contexts
            ),
            part.primary,
            tuple(part.foods[index] for index in sorted(part.foods)),
            part.record, part.parent,
        )
        for key in ordered_keys for part in (entries[key],)
    )

    active_items = tuple(
            ReportPlanItem(
                item_id, ids[key], item,
                item.presentation_binding.kind if item.presentation_binding else None,
                item.presentation_binding,
            )
            for item_id, key, item in active_links
    )
    prior_items = tuple(
        ReportPriorItem(
            prior.plan_id, ids[key], item.natural_quantity_text,
            item.presentation_binding.kind if item.presentation_binding else None,
            item.presentation_binding,
        )
        for _, key, item in prior_links
    ) if prior is not None else ()

    return MealReportWorld(
        plan.service_date, active_plan.meal_slot, meal_context_key(plan.meal),
        active_plan, candidates, active_items, prior, prior_items,
        _draft_view(draft),
    )
