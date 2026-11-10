"""Authority tests for the isolated typed whole-message path."""

from __future__ import annotations

from tests.catalog_plan_fixture import pin_fixture_plan
from tests.calibration_fixtures import calibration_for

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
import unittest
from pydantic import ValidationError
from unittest.mock import patch

from nutrition_optimizer.durable_state import DraftClarification, DraftPlannedItem, DraftUnplannedItem
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_report_draft_adapter import (
    DraftAdapterBlockedError, prepare_existing_draft_facts,
)
from nutrition_optimizer.meal_report_materialization import materialize_validated_biscuits
from nutrition_optimizer.meal_report_validation import (
    BoundSemanticReport, ReportProposalBindingError, ReportWorldInvariantError,
    validate_report_claims,
)
from nutrition_optimizer.meal_report_whole_message import WholeMessageReportResult
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter
from nutrition_optimizer.nutrition.arithmetic import scale_nutrients
from nutrition_optimizer.presentation_binding import PresentationKind, freeze_presentation
from nutrition_optimizer.serving_presentation import DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS
from tests import test_meal_report_world as world_fixture
from tests import test_whole_message_report as semantic_fixture


class MealReportValidationTests(unittest.TestCase):
    def setUp(self):
        fixture = semantic_fixture.WholeMessageReportTests("test_breakfast_regression_quantity_ownership_and_bounded_view")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.world = fixture.world
        self.ids = fixture.ids
        self.items = fixture.items

    def resolve(self, payload, world=None):
        retained = world or self.world
        result = WholeMessageReportResult.model_validate(payload)
        return validate_report_claims(retained, BoundSemanticReport(retained, result))

    def breakfast(self):
        f = self.fixture
        return semantic_fixture.report(
            semantic_fixture.claim(f.ids["Scrambled Eggs"], "eggs", "as_recommended",
                                   plan_item_id=f.items["Scrambled Eggs"], text="recommended amount"),
            semantic_fixture.claim(f.ids["Biscuit"], "biscuit", "count",
                                   plan_item_id=f.items["Biscuit"], value="1", text="1 biscuit"),
            semantic_fixture.claim(f.ids["Chicken Breakfast Sausage"], "sausages", "count",
                                   value="2", text="2 sausages"),
        )

    def test_breakfast_resolves_from_frozen_world_and_prepares_existing_facts(self):
        changes = self.fixture.fixture.catalog._connection.total_changes
        result = self.resolve(self.breakfast())
        self.assertEqual(self.fixture.fixture.catalog._connection.total_changes, changes)
        self.assertFalse(result.unresolved or result.rejected)
        eggs, biscuit, sausage = result.accepted
        self.assertEqual((eggs.food_id, eggs.plan_item_id, eggs.official_servings, eggs.authority),
                         (self.ids["Scrambled Eggs"], self.items["Scrambled Eggs"], Decimal("2"), "planned_quantity"))
        self.assertEqual(eggs.candidate.serving.quantity * eggs.official_servings, Decimal("8"))
        self.assertEqual((biscuit.food_id, biscuit.official_servings, biscuit.authority),
                         (self.ids["Biscuit"], Decimal("1"), "count_each"))
        self.assertEqual((sausage.food_id, sausage.plan_item_id, sausage.official_servings),
                         (self.ids["Chicken Breakfast Sausage"], None, Decimal("2")))
        self.assertFalse(any(item.materialization_required for item in result.accepted))
        prepared = prepare_existing_draft_facts(result, source_event_id="validated-breakfast")
        self.assertEqual(len(prepared.planned), 2)
        self.assertEqual(len(prepared.unplanned), 1)
        self.assertEqual(prepared.planned[0].fact.official_servings, Decimal("2"))
        self.assertEqual(prepared.planned[1].fact.official_servings, Decimal("1"))
        self.assertEqual(prepared.unplanned[0].fact.food.nutrition_snapshot_id, sausage.resolved_food.nutrition_snapshot_id)
        self.assertEqual(scale_nutrients(prepared.unplanned[0].fact.food.nutrition_record.nutrients,
                                         prepared.unplanned[0].fact.official_servings),
                         scale_nutrients(sausage.candidate.nutrition_record.nutrients, Decimal("2")))

    def test_unknown_id_and_cross_world_binding_are_rejected(self):
        bad = semantic_fixture.report(semantic_fixture.claim("food_999", "eggs", "count", value="1"))
        result = self.resolve(bad)
        self.assertEqual(result.rejected[0].reason, "unknown_food_id")
        self.assertFalse(result.accepted)
        with self.assertRaises(DraftAdapterBlockedError):
            prepare_existing_draft_facts(result, source_event_id="bad-model")
        another = replace(self.world, candidates=tuple(reversed(self.world.candidates)))
        with self.assertRaises(ReportProposalBindingError):
            validate_report_claims(another, BoundSemanticReport(self.world, WholeMessageReportResult.model_validate(self.breakfast())))
        runner = semantic_fixture.RecordedRunner(self.breakfast())
        bound = OpenClawWholeMessageReportInterpreter("/test/openclaw", runner=runner).interpret_bound(
            self.world, "breakfast report")
        self.assertIs(bound.world, self.world)
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(len(validate_report_claims(self.world, bound).accepted), 3)

    def test_wrong_plan_item_and_prior_plan_attestation_are_rejected(self):
        wrong = semantic_fixture.report(semantic_fixture.claim(
            self.ids["Scrambled Eggs"], "eggs", "count", plan_item_id=self.items["Biscuit"], value="1"))
        self.assertEqual(self.resolve(wrong).rejected[0].reason, "plan_item_mismatch")
        prior = semantic_fixture.report(semantic_fixture.claim(
            self.ids["Chicken Breakfast Sausage"], "sausages", "as_recommended"))
        with self.assertRaises(ValidationError):
            self.resolve(prior)
        prior["claims"][0]["plan_item_id"] = self.items["Cinnamon Rolls"]
        result = self.resolve(prior)
        self.assertEqual(result.rejected[0].reason, "plan_item_mismatch")
        self.assertFalse(result.accepted)

    def test_visual_authority_is_frozen_and_food_specific(self):
        eggs = semantic_fixture.report(semantic_fixture.claim(
            self.ids["Scrambled Eggs"], "eggs", "visual",
            plan_item_id=self.items["Scrambled Eggs"], value="1",
            unit="baseball-sized portion", text="1 baseball-sized portion"))
        result = self.resolve(eggs)
        self.assertEqual(result.unresolved[0].reason, "descriptive_visual_not_reversible")
        self.assertEqual(result.unresolved[0].failure_class, "authority_limit")
        self.assertFalse(result.accepted)
        prepared = prepare_existing_draft_facts(result, source_event_id="visual-eggs")
        self.assertEqual(prepared.planned[0].fact.quantity_status, "unresolved")

        f = self.fixture.fixture
        potato = f.resolved("Baked Sweet Potatoes-Master")
        calibration = calibration_for(potato)
        self.assertIsNotNone(calibration)
        display = calibration.render(Decimal("2")).natural_quantity_text
        sweet = PlannedMealItem(potato, Decimal("2"), display,
                                presentation_binding=freeze_presentation(
                                    potato, Decimal("2"), display, PresentationKind.REVERSIBLE_CALIBRATED, calibration))
        pasta = f.resolved("Corn Spaghetti")
        noodles = PlannedMealItem(pasta, Decimal("2"), "about 2 scoop-sized portions",
                                  presentation_binding=freeze_presentation(
                                      pasta, Decimal("2"), "about 2 scoop-sized portions", PresentationKind.DESCRIPTIVE_ONLY))
        active = f.state.save_meal_plan(pin_fixture_plan(f.state, MealPlan(world_fixture.DAY, 1, (sweet, noodles))), created_at=world_fixture.T0 + timedelta(hours=2))
        world = f.build(active, at=world_fixture.T0 + timedelta(hours=3))
        by_name = {c.canonical_name: c.candidate_id for c in world.candidates}
        calibrated = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            by_name["Baked Sweet Potatoes-Master"], "sweet potato", "visual",
            plan_item_id="item_1", value="2", unit="sweet potato quarter pieces",
            text="2 sweet potato quarter pieces")), world)
        self.assertEqual(calibrated.accepted[0].official_servings, Decimal("0.5"))
        self.assertEqual(calibrated.accepted[0].authority, "frozen_calibration")
        scoop = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            by_name["Corn Spaghetti"], "spaghetti", "visual", plan_item_id="item_2",
            value="1", unit="scoop-sized portion", text="1 scoop-sized portion")), world)
        self.assertEqual(scoop.unresolved[0].reason, "descriptive_visual_not_reversible")

    def test_compiler_soup_claims_use_plan_authority_but_never_visual_ratio(self):
        f = self.fixture.fixture
        name, source_oz, multiplier, visual = "Black Bean Soup", "6", "2", "cup"
        plan = f.soup_plan(name, source_oz, multiplier)
        active = f.state.save_meal_plan(pin_fixture_plan(f.state, plan), created_at=world_fixture.T0)
        world = f.build(active)
        candidate = next(c for c in world.candidates if c.canonical_name == name)
        exact = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            candidate.candidate_id, name, "as_recommended", plan_item_id="item_1",
            text="I ate the recommended amount")), world)
        self.assertEqual(exact.accepted[0].official_servings, Decimal(multiplier))
        self.assertEqual(exact.accepted[0].candidate.serving.quantity * exact.accepted[0].official_servings, Decimal("12"))
        self.assertEqual(exact.accepted[0].authority, "planned_quantity")
        independent = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            candidate.candidate_id, name, "visual", plan_item_id="item_1",
            value="1", unit=visual, text="I ate one " + visual)), world)
        self.assertFalse(independent.accepted)
        self.assertEqual(independent.unresolved[0].reason, "descriptive_visual_not_reversible")
        prepared = prepare_existing_draft_facts(independent, source_event_id="soup-visual")
        self.assertEqual(prepared.planned[0].fact.quantity_status, "unresolved")
        self.assertEqual(f.state.get_daily_intake(world_fixture.DAY), ())
        cup = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            candidate.candidate_id, name, "measure", plan_item_id="item_1",
            value="1", unit="cup", text="one cup")), world)
        self.assertFalse(cup.accepted)
        self.assertEqual(cup.rejected[0].reason, "measure_authority_unsupported")

    def test_direct_measure_count_fraction_and_unsupported_measure(self):
        egg = self.ids["Scrambled Eggs"]
        measured = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            egg, "eggs", "measure", plan_item_id=self.items["Scrambled Eggs"],
            value="4", unit="oz", text="4 oz")))
        self.assertEqual((measured.accepted[0].official_servings, measured.accepted[0].authority),
                         (Decimal("1"), "direct_ounce"))
        half = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            egg, "eggs", "fraction_of_recommended", plan_item_id=self.items["Scrambled Eggs"],
            value="0.5", text="half the eggs")))
        self.assertEqual(half.accepted[0].official_servings, Decimal("1"))
        self.assertEqual(half.accepted[0].candidate.serving.quantity * half.accepted[0].official_servings, Decimal("4"))
        bad = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Biscuit"], "biscuit", "measure", value="1", unit="cup")))
        self.assertEqual(bad.rejected[0].reason, "measure_authority_unsupported")

    def test_materialized_and_virtual_personal_biscuit(self):
        materialized = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Biscuit"], "biscuit", "count", value="1")))
        self.assertEqual(materialized.accepted[0].official_servings, Decimal("1"))
        self.assertFalse(materialized.accepted[0].materialization_required)
        self.assertNotEqual(self.ids["Biscuit"], self.ids["Biscuits and Gravy"])

        fresh = world_fixture.MealReportWorldTests("test_unmaterialized_personal_biscuit_is_read_only_and_parent_linked")
        fresh.setUp()
        self.addCleanup(fresh.doCleanups)
        rolls = fresh.resolved("Cinnamon Rolls")
        active = fresh.state.save_meal_plan(pin_fixture_plan(fresh.state, MealPlan(world_fixture.DAY, 1, (
            PlannedMealItem(rolls, Decimal("1"), "1 cinnamon roll"),
        ))), created_at=world_fixture.T0)
        world = fresh.build(active)
        biscuit = next(c for c in world.candidates if c.canonical_name == "Biscuit")
        changes = fresh.catalog._connection.total_changes
        result = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            biscuit.candidate_id, "biscuit", "count", value="1")), world)
        self.assertEqual(fresh.catalog._connection.total_changes, changes)
        self.assertTrue(result.accepted[0].materialization_required)
        with self.assertRaises(DraftAdapterBlockedError):
            prepare_existing_draft_facts(result, source_event_id="virtual-biscuit")
        with patch.object(fresh.catalog, "ensure_personal_biscuit_occurrence", return_value=biscuit.derivation_parent):
            with self.assertRaises(ReportWorldInvariantError):
                materialize_validated_biscuits(fresh.catalog, result)
        self.assertEqual(fresh.catalog._connection.total_changes, changes)
        materialized = materialize_validated_biscuits(fresh.catalog, result)
        self.assertFalse(materialized.accepted[0].materialization_required)
        self.assertIsNotNone(materialized.accepted[0].resolved_food.nutrition_snapshot_id)
        self.assertEqual(materialized.accepted[0].resolved_food.nutrition_record,
                         biscuit.nutrition_record)
        self.assertEqual(prepare_existing_draft_facts(materialized, source_event_id="materialized-biscuit")
                         .unplanned[0].fact.official_servings, Decimal("1"))
        changes_after = fresh.catalog._connection.total_changes
        materialize_validated_biscuits(fresh.catalog, result)
        self.assertEqual(fresh.catalog._connection.total_changes, changes_after)

    def test_draft_correction_same_as_draft_and_unrelated_target(self):
        f = self.fixture.fixture
        active = self.world.active_plan
        planned = (DraftPlannedItem(self.items["Biscuit"], "eaten", Decimal("2"),
                                    "planned_quantity", "2 biscuits"),)
        draft, _ = f.state.save_meal_report_draft(
            chat_guid=world_fixture.CHAT, persisted_plan=active, current_draft=None,
            planned_items=planned, unplanned_items=(), clarifications=(DraftClarification("completion_required"),),
            last_prompt="Anything else?",
            source_event_id="draft-validator", intent="meal_report", processed_at=world_fixture.T0,
        )
        world = f.build(active, draft=draft)
        corrected = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Biscuit"], "biscuit", "count", plan_item_id=self.items["Biscuit"],
            value="1", operation="correction", text="1 biscuit", target_draft_fact_id="draft_fact_1"), scope="partial"), world)
        self.assertEqual(corrected.accepted[0].operation, "correction")
        prepared = prepare_existing_draft_facts(corrected, source_event_id="correction")
        self.assertEqual(prepared.report_scope, "partial")
        self.assertEqual(prepared.planned[0].operation, "correction")
        self.assertEqual(prepared.planned[0].fact.official_servings, Decimal("1"))
        copied = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Biscuit"], "biscuit", "same_as_draft",
            plan_item_id=self.items["Biscuit"], target_draft_fact_id="draft_fact_1")), world)
        self.assertEqual(copied.accepted[0].official_servings, Decimal("2"))
        unrelated = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Scrambled Eggs"], "eggs", "same_as_draft",
            plan_item_id=self.items["Scrambled Eggs"])), world)
        self.assertEqual(unrelated.unresolved[0].reason, "draft_quantity_unavailable")
        bad_correction = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Scrambled Eggs"], "eggs", "count", value="1",
            plan_item_id=self.items["Scrambled Eggs"], operation="correction")), world)
        self.assertEqual(bad_correction.rejected[0].reason, "correction_target_missing")

    def test_unplanned_same_as_draft_requires_same_frozen_food(self):
        f = self.fixture.fixture
        sausage = f.resolved("Chicken Breakfast Sausage")
        existing = DraftUnplannedItem("sausages", "2 sausages", sausage, Decimal("2"),
                                      "explicit_deterministic", "high")
        draft, _ = f.state.save_meal_report_draft(
            chat_guid=world_fixture.CHAT, persisted_plan=self.world.active_plan,
            current_draft=None, planned_items=(), unplanned_items=(existing,),
            clarifications=(DraftClarification("completion_required"),),
            last_prompt="Anything else?", source_event_id="draft-sausage",
            intent="meal_report", processed_at=world_fixture.T0,
        )
        world = f.build(self.world.active_plan, draft=draft)
        copied = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Chicken Breakfast Sausage"], "sausages", "same_as_draft", target_draft_fact_id="draft_fact_1")), world)
        self.assertEqual(copied.accepted[0].official_servings, Decimal("2"))
        self.assertEqual(copied.accepted[0].authority, "resolved_draft")
        unrelated = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Vegan Sausage Patties"], "vegan sausage", "same_as_draft")), world)
        self.assertEqual(unrelated.unresolved[0].reason, "draft_quantity_unavailable")

    def test_skipped_duplicates_contradictions_and_missing_quantity(self):
        biscuit = self.ids["Biscuit"]
        item = self.items["Biscuit"]
        one = semantic_fixture.claim(biscuit, "biscuit", "count", value="1", plan_item_id=item)
        duplicated = self.resolve(semantic_fixture.report(one, one))
        self.assertEqual(len(duplicated.accepted), 1)
        conflict = self.resolve(semantic_fixture.report(one, semantic_fixture.claim(
            biscuit, "biscuit", "count", value="2", plan_item_id=item)))
        self.assertFalse(conflict.accepted)
        self.assertEqual(conflict.unresolved[0].reason, "contradictory_claims")
        corrected = self.resolve(semantic_fixture.report(one, semantic_fixture.claim(
            biscuit, "biscuit", "count", value="2", plan_item_id=item,
            operation="correction")))
        self.assertEqual(len(corrected.accepted), 1)
        self.assertEqual(corrected.accepted[0].official_servings, Decimal("2"))
        skipped = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Cinnamon Rolls"], "cinnamon rolls", plan_item_id=self.items["Cinnamon Rolls"],
            action="skipped")))
        self.assertIsNone(skipped.accepted[0].official_servings)
        self.assertEqual(prepare_existing_draft_facts(skipped, source_event_id="skip").planned[0].fact.action,
                         "skipped")
        missing = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            biscuit, "biscuit", "unspecified", plan_item_id=item)))
        self.assertEqual(missing.unresolved[0].reason, "missing_quantity")
        self.assertEqual(prepare_existing_draft_facts(missing, source_event_id="missing")
                         .planned[0].fact.quantity_status, "unresolved")

    def test_unresolved_identity_and_additional_quantity_translate_without_intake(self):
        ambiguous = self.resolve(semantic_fixture.report(unresolved=({
            "reference_text": "sausage", "reason": "ambiguous_food",
            "candidate_ids": [self.ids["Chicken Breakfast Sausage"], self.ids["Vegan Sausage Patties"]],
        },), scope="partial"))
        prepared = prepare_existing_draft_facts(ambiguous, source_event_id="ambiguous")
        self.assertEqual(prepared.report_scope, "partial")
        self.assertEqual(prepared.unplanned[0].fact.identity_status, "unresolved")
        self.assertIsNone(prepared.unplanned[0].fact.food)
        self.assertEqual(prepared.clarifications[0].reason, "ambiguous_food")
        missing = self.resolve(semantic_fixture.report(semantic_fixture.claim(
            self.ids["Chicken Breakfast Sausage"], "sausages", "unspecified")))
        prepared = prepare_existing_draft_facts(missing, source_event_id="missing-sausage")
        self.assertEqual(prepared.unplanned[0].fact.identity_status, "resolved")
        self.assertEqual(prepared.unplanned[0].fact.quantity_status, "unresolved")
        self.assertIsNone(prepared.unplanned[0].fact.official_servings)

    def test_unsupported_intent_never_prepares_draft(self):
        result = self.resolve({"intent": "unsupported", "report_scope": "unknown", "claims": [], "unresolved": []})
        self.assertEqual(result.intent, "unsupported")
        with self.assertRaises(DraftAdapterBlockedError):
            prepare_existing_draft_facts(result, source_event_id="unsupported")

    def test_operational_invariant_failure_is_not_a_user_clarification(self):
        eggs = next(c for c in self.world.candidates if c.canonical_name == "Scrambled Eggs")
        broken = replace(eggs, nutrition_snapshot_id=None)
        world = replace(self.world, candidates=tuple(broken if c is eggs else c for c in self.world.candidates))
        with self.assertRaises(ReportWorldInvariantError):
            self.resolve(self.breakfast(), world)
        biscuit = next(c for c in self.world.candidates if c.canonical_name == "Biscuit")
        altered = replace(biscuit, content_signature="unapproved-definition")
        world = replace(self.world, candidates=tuple(altered if c is biscuit else c for c in self.world.candidates))
        with self.assertRaises(ReportWorldInvariantError):
            self.resolve(self.breakfast(), world)


if __name__ == "__main__":
    unittest.main()
