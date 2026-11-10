"""Explicit deterministic materialization after pure report validation."""

from __future__ import annotations

from dataclasses import replace

from .fdmealplanner.catalog import OfficialNutritionCatalog
from .food_resolution import ResolvedFood
from .meal_report_validation import (
    ReportWorldInvariantError, ValidatedMealReport, ValidatedReportFact,
)
from .personal_foods import DERIVED_BISCUIT_PROVIDER, derived_biscuit_definition, is_biscuit_parent


def materialize_validated_biscuits(
    catalog: OfficialNutritionCatalog, report: ValidatedMealReport,
) -> ValidatedMealReport:
    """Materialize only accepted virtual Biscuits, then verify exact identity.

    ``ensure_personal_biscuit_occurrence`` owns the catalog transaction. This
    helper never persists intake or a draft and returns a new validated result.
    """

    if not isinstance(catalog, OfficialNutritionCatalog) or not isinstance(report, ValidatedMealReport):
        raise TypeError("catalog and validated report are required")
    world = report.world
    accepted: list[ValidatedReportFact] = []
    for fact in report.accepted:
        if not fact.materialization_required:
            accepted.append(fact)
            continue
        candidate = fact.candidate
        parent = candidate.derivation_parent
        if (not candidate.personal_derived or parent is None or not is_biscuit_parent(parent)
            or fact.action != "eaten" or fact.official_servings is None):
            raise ReportWorldInvariantError("materialization request is not an accepted personal Biscuit")
        current = catalog.list_current_meal_occurrences(world.service_date, meal=world.active_plan.plan.meal)
        if parent not in current:
            raise ReportWorldInvariantError("Biscuit parent is no longer in the current meal menu")
        record, source, signature = derived_biscuit_definition(parent)
        if (record != candidate.nutrition_record or source != candidate.source_identifier
            or signature != candidate.content_signature or not candidate.count_authoritative):
            raise ReportWorldInvariantError("Biscuit definition changed before materialization")
        try:
            occurrence = catalog.find_personal_biscuit_occurrence(parent)
            if occurrence is None:
                occurrence = catalog.ensure_personal_biscuit_occurrence(parent)
        except (ValueError, RuntimeError) as error:
            raise ReportWorldInvariantError("personal Biscuit catalog materialization failed") from error
        snapshot = catalog.get_snapshot_by_id(occurrence.nutrition_snapshot_id)
        if (occurrence.source_identifier != source or occurrence.content_signature != signature
            or occurrence.nutrition_record != record or occurrence.service_date != world.service_date
            or snapshot is None or snapshot.provider != DERIVED_BISCUIT_PROVIDER
            or snapshot.record != record
            or snapshot.source_identifier != source or snapshot.content_signature != signature):
            raise ReportWorldInvariantError("materialized Biscuit does not match approved definition")
        food = ResolvedFood(
            record.name, occurrence, (occurrence,), source, signature,
            occurrence.nutrition_snapshot_id, record, "exact_name",
        )
        accepted.append(replace(fact, resolved_food=food, materialization_required=False))
    return replace(report, accepted=tuple(accepted))
