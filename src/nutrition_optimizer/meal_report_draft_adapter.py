"""Prepare existing durable draft fact types from validated semantic claims.

This adapter performs no writes, merge, application, or English reconciliation.
The operation stays next to each prepared fact for a later trusted merge step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .missing_catalog import select_offer, offered_food
from .durable_state import DraftClarification, DraftPlannedItem, DraftUnplannedItem
from .meal_report_world import ReportDraftFact, report_draft_facts
from .meal_report_validation import RejectedReportClaim, ValidatedMealReport, ValidatedReportFact


class DraftAdapterBlockedError(RuntimeError):
    """Unsafe proposal or incomplete materialization cannot enter draft facts."""


@dataclass(frozen=True, slots=True)
class PreparedPlannedFact:
    fact: DraftPlannedItem
    operation: Literal["state", "correction"]
    target_draft_fact_id: str | None = None
    target_draft_fact: ReportDraftFact | None = None


@dataclass(frozen=True, slots=True)
class PreparedUnplannedFact:
    fact: DraftUnplannedItem
    operation: Literal["state", "correction"]
    target_draft_fact_id: str | None = None
    target_draft_fact: ReportDraftFact | None = None
    candidate_keys: tuple[str, ...] = ()
    quantity: object | None = None


@dataclass(frozen=True, slots=True)
class PreparedDraftReport:
    report_scope: Literal["complete", "partial", "unknown"]
    planned: tuple[PreparedPlannedFact, ...]
    unplanned: tuple[PreparedUnplannedFact, ...]
    clarifications: tuple[DraftClarification, ...]
    non_intake_skips: tuple[ValidatedReportFact, ...]
    rejected: tuple[RejectedReportClaim, ...] = ()


def prepare_existing_draft_facts(
    report: ValidatedMealReport, *, source_event_id: str,
) -> PreparedDraftReport:
    """Marshal only safe typed facts into the existing draft data structures."""

    if not isinstance(report, ValidatedMealReport) or not isinstance(source_event_id, str) or not source_event_id.strip():
        raise TypeError("validated report and source event ID are required")
    if report.intent != "meal_report":
        raise DraftAdapterBlockedError("only a meal report can enter draft facts")
    if report.rejected:
        raise DraftAdapterBlockedError("model proposal contains rejected claims")
    if any(item.materialization_required for item in report.accepted):
        raise DraftAdapterBlockedError("personal Biscuit must be materialized first")
    planned: list[PreparedPlannedFact] = []
    unplanned: list[PreparedUnplannedFact] = []
    clarifications: list[DraftClarification] = []
    skips: list[ValidatedReportFact] = []
    targets = {target.draft_fact_id: target for target in report_draft_facts(report.world)}
    for item in report.accepted:
        if item.plan_item_id is not None:
            if item.action == "skipped":
                draft = DraftPlannedItem(
                    item.plan_item_id, "skipped", None, None, item.reference_text,
                    last_source_event_id=source_event_id,
                )
            else:
                draft = DraftPlannedItem(
                    item.plan_item_id, "eaten", item.official_servings,
                    "planned_quantity" if item.authority == "planned_quantity" else "explicit_deterministic",
                    item.reference_text, item.quantity_text, "resolved", None,
                    source_event_id,
                )
            from dataclasses import replace
            draft = replace(draft, quantity_evidence_json=item.quantity_evidence_json)
            planned.append(PreparedPlannedFact(draft, item.operation, item.target_draft_fact_id, item.target_draft_fact))
        elif item.action == "skipped":
            # Durable unplanned facts represent consumed foods only. Preserve
            # this explicit non-intake statement in the prepared result.
            skips.append(item)
        else:
            if item.resolved_food is None:
                raise DraftAdapterBlockedError("accepted additional food lacks a frozen snapshot")
            target_kwargs = ({"fact_id": item.target_draft_fact.fact.fact_id}
                             if item.target_draft_fact is not None else {})
            from .quantity_evidence import historical_offer_applies
            if historical_offer_applies(item.target_draft_fact, item.candidate, item.operation):
                offer = item.target_draft_fact.fact.historical_offer
                choice, _ = offered_food(offer, item.candidate)
                target_kwargs["historical_offer"] = (offer if offer.selection_event_id else select_offer(offer, choice, source_event_id))
            estimated = item.authority == "visual_serving_estimate"
            draft = DraftUnplannedItem(
                item.reference_text, item.quantity_text, item.resolved_food,
                item.official_servings, "explicit_semantic_estimate" if estimated else "explicit_deterministic",
                "low" if estimated else "high",
                identity_status="resolved", quantity_status="resolved",
                last_source_event_id=source_event_id, quantity_evidence_json=item.quantity_evidence_json, **target_kwargs,
            )
            unplanned.append(PreparedUnplannedFact(draft, item.operation, item.target_draft_fact_id, item.target_draft_fact))
    for item in report.unresolved:
        from .continuation_contract import candidate_key
        if item.plan_item_id is not None:
            clarifications.append(DraftClarification(
                item.reason, item.plan_item_id, quantity_text=item.quantity_text,
            ))
            if item.action == "eaten":
                planned.append(PreparedPlannedFact(DraftPlannedItem(
                    item.plan_item_id, "eaten", None, None, item.reference_text,
                    item.quantity_text, "unresolved", item.reason, source_event_id,
                ), item.operation, item.target_draft_fact_id, targets.get(item.target_draft_fact_id)))
        else:
            clarifications.append(DraftClarification(
                item.reason, food_text=item.reference_text, quantity_text=item.quantity_text,
            ))
            if item.action == "eaten":
                candidate = report.world.candidate_for_id(item.food_id) if item.food_id is not None else None
                food = candidate.primary_food if candidate is not None else None
                target = targets.get(item.target_draft_fact_id)
                target_kwargs = {"fact_id": target.fact.fact_id} if target is not None else {}
                from .quantity_evidence import historical_offer_applies
                if historical_offer_applies(target, candidate, item.operation, identity_preserved=item.identity_preserved):
                    offer = target.fact.historical_offer
                    if candidate is not None and "historical_off_menu" in candidate.contexts:
                        choice, food = offered_food(offer, candidate)
                        offer = offer if offer.selection_event_id else select_offer(offer, choice, source_event_id)
                    target_kwargs["historical_offer"] = offer
                unplanned.append(PreparedUnplannedFact(DraftUnplannedItem(
                    item.reference_text, item.quantity_text, food, None, None,
                    identity_status="resolved" if food is not None else "unresolved",
                    identity_unresolved_reason=None if food is not None else item.reason,
                    quantity_status="unresolved", quantity_unresolved_reason=item.reason,
                    last_source_event_id=source_event_id, quantity_evidence_json=item.quantity_evidence_json, **target_kwargs,
                ), item.operation, item.target_draft_fact_id, target,
                    tuple(candidate_key(report.world.candidate_for_id(i)) for i in item.candidate_ids),item.quantity))
    return PreparedDraftReport(
        report.report_scope, tuple(planned), tuple(unplanned),
        tuple(clarifications), tuple(skips), report.rejected,
    )
