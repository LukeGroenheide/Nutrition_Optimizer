"""Construction-only coverage for the bounded meal-report world."""

from __future__ import annotations

from tests.catalog_plan_fixture import pin_fixture_plan, visual_renderer
from tests.calibration_fixtures import calibration_for

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nutrition_optimizer.durable_state import (
    DraftClarification, DraftPlannedItem, DraftUnplannedItem, DurableMealState,
)
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.food_resolution import FoodResolutionRequest, LocalFDFoodResolver, ResolvedFood
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_report_world import build_meal_report_world
from nutrition_optimizer.personal_foods import is_biscuit_parent
from nutrition_optimizer.presentation_binding import PresentationKind, freeze_presentation
from nutrition_optimizer.serving_presentation import DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS
from tests.test_food_resolution import component, mapped, menu_day


DAY = date(2026, 9, 29)
CHAT = "report-world-chat"
T0 = datetime(2026, 9, 29, 11, tzinfo=timezone.utc)


def menu_food(identifier: int, name: str, *, quantity: str = "1", unit: str = "Each"):
    result = component(identifier, name)
    result.update(recipePortionSize=quantity, recipePortionSizeUnit=unit)
    return result


class MealReportWorldTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.catalog = OfficialNutritionCatalog(Path(directory.name) / "world.sqlite3")
        self.addCleanup(self.catalog.close)
        self.catalog.synchronize_fd_refresh(
            mapped(
                menu_day(DAY, 1, "Breakfast", (
                    (menu_food(101, "Cinnamon Rolls"), "Bakery"),
                    (menu_food(102, "Scrambled Eggs", quantity="4", unit="Ounce"), "Grill"),
                    (menu_food(103, "Biscuits and Gravy", quantity="10", unit="Ounce"), "Grill"),
                    (menu_food(104, "Chicken Breakfast Sausage"), "Grill"),
                    (menu_food(105, "Breakfast Potatoes", quantity="4", unit="Ounce"), "Grill"),
                    (menu_food(106, "Vegan Sausage Patties"), "Plant Based"),
                    (menu_food(107, "Corn Spaghetti", quantity="4", unit="Ounce"), "Grill"),
                    (menu_food(62889, "Baked Sweet Potatoes-Master"), "Grill"),
                )),
                menu_day(DAY, 2, "Lunch", ((menu_food(201, "Lunch Rice"), "Lunch"),)),
            ),
            requested_start=DAY, requested_end=DAY, observed_at=T0,
        )
        self.state = DurableMealState(self.catalog)
        self.resolver = LocalFDFoodResolver(self.catalog)

    def soup_plan(self, name="Black Bean Soup", source_oz="6", multiplier="2"):
        from nutrition_optimizer.meal_optimizer import RecommendedMealItem
        from nutrition_optimizer.recommendation_rendering import RecommendedPortionRenderer, render_meal_recommendation
        from tests.test_recommendation_rendering import recommendation
        food_data = menu_food(303, name, quantity=source_oz, unit="Ounce")
        self.catalog.synchronize_fd_refresh(
            mapped(menu_day(DAY, 1, "Breakfast", ((food_data, "Grill"),))),
            requested_start=DAY, requested_end=DAY, observed_at=T0)
        food = self.resolved(name)
        item = RecommendedMealItem(food.occurrence, food.record, Decimal(multiplier))
        return render_meal_recommendation(
            replace(recommendation(item), meal=1,
                catalog_generation=self.catalog.select_current_meal(DAY, 1).generation), visual_renderer("about 1½ cups")).meal_plan

    def test_soup_presentation_world_carries_exact_plan_and_no_calibration(self):
        plan = self.soup_plan()
        active = self.state.save_meal_plan(pin_fixture_plan(self.state, plan), created_at=T0)
        world = self.build(active)
        self.assertEqual(len(world.active_items), 1)
        item = world.active_items[0]
        self.assertEqual(item.planned_official_servings, Decimal("2"))
        self.assertEqual(item.presentation_binding.kind, PresentationKind.DESCRIPTIVE_ONLY)
        self.assertEqual(item.presentation_binding.display_text, "about 1½ cups")
        self.assertIsNone(item.presentation_binding.calibration)

    def resolved(self, name: str, *, meal: int = 1) -> ResolvedFood:
        result = self.resolver.resolve(FoodResolutionRequest(name, DAY, meal=meal))
        self.assertIsInstance(result, ResolvedFood)
        return result

    def personal_biscuit(self) -> ResolvedFood:
        parent = next(
            occurrence for occurrence in self.catalog.list_current_meal_occurrences(DAY, meal=1)
            if is_biscuit_parent(occurrence)
        )
        occurrence = self.catalog.ensure_personal_biscuit_occurrence(parent)
        return ResolvedFood(
            "Biscuit", occurrence, (occurrence,), occurrence.source_identifier,
            occurrence.content_signature, occurrence.nutrition_snapshot_id,
            occurrence.nutrition_record, "exact_name",
        )

    def active_plan(self) -> MealPlan:
        rolls = self.resolved("Cinnamon Rolls")
        eggs = self.resolved("Scrambled Eggs")
        biscuit = self.personal_biscuit()
        return MealPlan(DAY, 1, (
            PlannedMealItem(rolls, Decimal("2"), "2 cinnamon rolls",
                            presentation_binding=freeze_presentation(rolls, Decimal("2"), "2 cinnamon rolls", PresentationKind.EXACT_AUTHORITATIVE)),
            PlannedMealItem(eggs, Decimal("2"), "about 2 baseball-sized portions",
                            presentation_binding=freeze_presentation(eggs, Decimal("2"), "about 2 baseball-sized portions", PresentationKind.DESCRIPTIVE_ONLY)),
            PlannedMealItem(biscuit, Decimal("2"), "2 biscuits",
                            presentation_binding=freeze_presentation(biscuit, Decimal("2"), "2 biscuits", PresentationKind.EXACT_AUTHORITATIVE)),
        ))

    def by_name(self, world, name: str):
        return next(candidate for candidate in world.candidates if candidate.canonical_name == name)

    def build(self, active, *, at=T0 + timedelta(hours=1), draft=None):
        return build_meal_report_world(
            self.catalog, self.state, active, chat_guid=CHAT, as_of=at, draft=draft,
        )

    def test_active_plan_current_menu_and_personal_authority_are_distinct(self) -> None:
        active = self.state.save_meal_plan(pin_fixture_plan(self.state, self.active_plan()), created_at=T0)
        changes = self.catalog._connection.total_changes
        world = self.build(active)
        self.assertEqual(self.catalog._connection.total_changes, changes)
        self.assertEqual((world.service_date, world.meal_slot, world.active_plan.plan_id),
                         (DAY, "breakfast", active.plan_id))
        self.assertEqual(len(world.active_items), 3)
        self.assertEqual(len({candidate.candidate_id for candidate in world.candidates}), len(world.candidates))
        self.assertEqual(
            [(c.candidate_id, c.source_identifier, c.content_signature) for c in world.candidates],
            [(c.candidate_id, c.source_identifier, c.content_signature) for c in self.build(active).candidates],
        )
        self.assertEqual([world.candidate_for_id(link.candidate_id).canonical_name for link in world.active_items],
                         ["Cinnamon Rolls", "Scrambled Eggs", "Biscuit"])
        eggs = world.active_items[1]
        self.assertEqual(eggs.plan_item_id, "item_2")
        self.assertEqual(eggs.planned_official_servings, Decimal("2"))
        self.assertEqual(eggs.item.record.serving.quantity * eggs.planned_official_servings, Decimal("8"))
        self.assertEqual(eggs.display_quantity, "about 2 baseball-sized portions")
        self.assertEqual(eggs.presentation_kind, PresentationKind.DESCRIPTIVE_ONLY)
        self.assertIsNone(eggs.presentation_binding.calibration)
        biscuit = self.by_name(world, "Biscuit")
        composite = self.by_name(world, "Biscuits and Gravy")
        self.assertNotEqual(biscuit.candidate_id, composite.candidate_id)
        self.assertTrue(biscuit.personal_derived)
        self.assertTrue(biscuit.count_authoritative)
        self.assertEqual(biscuit.serving.unit, "Each")
        self.assertEqual(biscuit.provenance_record_type, "approximate_personal_estimate")
        self.assertEqual(biscuit.foods[0].nutrition_snapshot_id, active.plan.items[2].food.nutrition_snapshot_id)
        self.assertEqual(biscuit.primary_food.occurrence.occurrence_id,
                         active.plan.items[2].food.occurrence.occurrence_id)
        self.assertEqual(biscuit.contexts, ("active_plan", "current_menu"))
        self.assertFalse(composite.personal_derived)
        self.assertIn("Vegan Sausage Patties", {candidate.canonical_name for candidate in world.candidates})
        self.assertNotIn("Lunch Rice", {candidate.canonical_name for candidate in world.candidates})
        with self.assertRaises(FrozenInstanceError):
            eggs.plan_item_id = "item_99"

    def test_unmaterialized_personal_biscuit_is_read_only_and_parent_linked(self) -> None:
        rolls = self.resolved("Cinnamon Rolls")
        active = self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY, 1, (
            PlannedMealItem(rolls, Decimal("1"), "1 cinnamon roll"),
        ))), created_at=T0)
        changes = self.catalog._connection.total_changes
        world = self.build(active)
        biscuit = self.by_name(world, "Biscuit")
        self.assertFalse(biscuit.materialized)
        self.assertIsNone(biscuit.primary_food)
        self.assertIsNone(biscuit.nutrition_snapshot_id)
        self.assertIsNotNone(biscuit.derivation_parent)
        self.assertTrue(is_biscuit_parent(biscuit.derivation_parent))
        self.assertEqual(biscuit.nutrition_record.nutrients.calories_kcal, Decimal("200"))
        self.assertEqual(self.catalog._connection.total_changes, changes)

    def test_existing_personal_biscuit_is_reused_when_not_in_active_plan(self) -> None:
        stored = self.personal_biscuit()
        rolls = self.resolved("Cinnamon Rolls")
        active = self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY, 1, (
            PlannedMealItem(rolls, Decimal("1"), "1 cinnamon roll"),
        ))), created_at=T0)
        changes = self.catalog._connection.total_changes
        biscuit = self.by_name(self.build(active), "Biscuit")
        self.assertTrue(biscuit.materialized)
        self.assertEqual(biscuit.nutrition_snapshot_id, stored.nutrition_snapshot_id)
        self.assertEqual(biscuit.foods[0].occurrence.occurrence_id, stored.occurrence.occurrence_id)
        self.assertEqual(self.catalog._connection.total_changes, changes)

    def test_one_delivered_predecessor_merges_shared_food_without_plan_authority(self) -> None:
        sausage = self.resolved("Chicken Breakfast Sausage")
        eggs = self.resolved("Scrambled Eggs")
        potatoes = self.resolved("Breakfast Potatoes")
        original = MealPlan(DAY, 1, (
            PlannedMealItem(sausage, Decimal("2"), "2 sausages"),
            PlannedMealItem(eggs, Decimal("2"), "about 2 baseball-sized portions"),
            PlannedMealItem(potatoes, Decimal("1"), "about 1 fist-sized portion"),
        ))
        saved = self.state.save_scheduled_meal_plan(pin_fixture_plan(self.state, original), created_at=T0)
        scheduled = self.state.load_scheduled_recommendation_dispatch_for_plan(saved.plan_id)
        self.assertTrue(self.state.claim_scheduled_recommendation_delivery(scheduled, started_at=T0))
        self.state.mark_scheduled_recommendation_delivered(scheduled, delivered_at=T0 + timedelta(minutes=5))
        replacement = self.state.save_replacement_meal_plan(
            saved, pin_fixture_plan(self.state, self.active_plan()), source_event_id="replace-world", chat_guid=CHAT,
            rejected_plan_item_ids=("item_1",), whole_meal=False,
            reply_text="Updated breakfast recommendation", created_at=T0 + timedelta(minutes=20),
        )
        self.assertTrue(self.state.claim_replacement_recommendation_delivery(
            replacement, started_at=T0 + timedelta(minutes=25)
        ))
        self.state.mark_replacement_recommendation_delivered(
            replacement, delivered_at=T0 + timedelta(minutes=30)
        )
        active = self.state.load_meal_plan(replacement.plan_id)
        world = self.build(active, at=T0 + timedelta(minutes=45))
        self.assertEqual(world.prior_plan.plan_id, saved.plan_id)
        sausage_candidate = self.by_name(world, "Chicken Breakfast Sausage")
        self.assertEqual(sausage_candidate.contexts, ("current_menu", "prior_plan"))
        self.assertNotIn(sausage_candidate.candidate_id, {item.candidate_id for item in world.active_items})
        self.assertIn(sausage_candidate.candidate_id, {item.candidate_id for item in world.prior_items})
        self.assertEqual(world.prior_items[0].prior_plan_id, saved.plan_id)
        self.assertFalse(hasattr(world.prior_items[0], "planned_official_servings"))
        active_egg = world.active_items[1]
        prior_egg = world.prior_items[1]
        self.assertEqual(active_egg.candidate_id, prior_egg.candidate_id)
        self.assertEqual(len([candidate for candidate in world.candidates if candidate.canonical_name == "Scrambled Eggs"]), 1)
        self.assertNotEqual(active_egg.plan_item_id, sausage_candidate.candidate_id)
        self.assertIsNone(self.build(active, at=T0 + timedelta(hours=5)).prior_plan)
        with patch.object(self.state, "load_meal_recommendation_replacement_dispatch_for_plan",
                          return_value=replace(replacement, status="sending", delivered_at=None)):
            self.assertIsNone(self.build(active).prior_plan)
        delivered_origin = self.state.load_scheduled_recommendation_dispatch_for_plan(saved.plan_id)
        with patch.object(self.state, "load_scheduled_recommendation_dispatch_for_plan",
                          return_value=replace(delivered_origin, status="sending", delivered_at=None)):
            self.assertIsNone(self.build(active).prior_plan)
        wrong_slot = replace(saved, meal_slot="lunch")
        with patch.object(self.state, "load_meal_recommendation_replacement_dispatch_for_plan",
                          return_value=SimpleNamespace(status="delivered", chat_guid=CHAT,
                                                       delivered_at=T0 + timedelta(minutes=30), prior_plan=wrong_slot)):
            self.assertIsNone(self.build(active).prior_plan)

        spaghetti = self.resolved("Corn Spaghetti")
        next_plan = MealPlan(DAY, 1, (
            active.plan.items[0], active.plan.items[1],
            PlannedMealItem(spaghetti, Decimal("1"), "about 1 scoop-sized portion"),
        ))
        second = self.state.save_replacement_meal_plan(
            active, pin_fixture_plan(self.state, next_plan), source_event_id="replace-world-again", chat_guid=CHAT,
            rejected_plan_item_ids=("item_3",), whole_meal=False,
            reply_text="Another updated recommendation", created_at=T0 + timedelta(minutes=35),
        )
        self.assertTrue(self.state.claim_replacement_recommendation_delivery(
            second, started_at=T0 + timedelta(minutes=40)
        ))
        self.state.mark_replacement_recommendation_delivered(
            second, delivered_at=T0 + timedelta(minutes=45)
        )
        latest = self.state.load_meal_plan(second.plan_id)
        latest_world = self.build(latest, at=T0 + timedelta(minutes=50))
        self.assertEqual(latest_world.prior_plan.plan_id, active.plan_id)
        self.assertNotIn("Chicken Breakfast Sausage", {
            latest_world.candidate_for_id(item.candidate_id).canonical_name
            for item in latest_world.prior_items
        })

    def test_draft_and_presentation_bindings_are_views(self) -> None:
        active = self.state.save_meal_plan(pin_fixture_plan(self.state, self.active_plan()), created_at=T0)
        planned = (
            DraftPlannedItem("item_1", "eaten", Decimal("2"), "planned_quantity", "all the rolls"),
            DraftPlannedItem("item_2", "eaten", None, None, "1 baseball-sized portion",
                             "1 baseball-sized portion", "unresolved", "semantic_quantity_not_authoritative"),
        )
        sausage = self.resolved("Chicken Breakfast Sausage")
        unplanned = (
            DraftUnplannedItem("Chicken Breakfast Sausage", "2 sausages", sausage,
                               Decimal("2"), "explicit_deterministic", "high"),
            DraftUnplannedItem("mystery food", "1", None, None, None, None,
                               identity_status="unresolved", identity_unresolved_reason="unplanned_food_unresolved",
                               quantity_status="unresolved", quantity_unresolved_reason="unplanned_quantity_required"),
        )
        question = DraftClarification("semantic_quantity_not_authoritative", "item_2")
        draft, _ = self.state.save_meal_report_draft(
            chat_guid=CHAT, persisted_plan=active, current_draft=None,
            planned_items=planned, unplanned_items=unplanned, clarifications=(question,),
            last_prompt="How much eggs?", source_event_id="draft-world", intent="meal_report",
            processed_at=T0,
        )
        changes = self.catalog._connection.total_changes
        world = self.build(active, draft=draft)
        self.assertEqual(self.catalog._connection.total_changes, changes)
        self.assertEqual(world.draft.draft_id, draft.draft_id)
        self.assertEqual(world.draft.resolved_planned, planned[:1])
        self.assertEqual(world.draft.unresolved_planned, planned[1:])
        self.assertEqual(world.draft.resolved_unplanned, unplanned[:1])
        self.assertEqual(world.draft.unresolved_unplanned, unplanned[1:])
        self.assertEqual(world.draft.clarifications, (question,))
        self.assertEqual(world.draft.last_question, "How much eggs?")

        potato = self.resolved("Baked Sweet Potatoes-Master")
        calibration = calibration_for(potato)
        self.assertIsNotNone(calibration)
        calibrated = calibration.render(Decimal("2"))
        sweet = PlannedMealItem(
            potato, Decimal("2"), calibrated.natural_quantity_text,
            presentation_binding=freeze_presentation(
                potato, Decimal("2"), calibrated.natural_quantity_text,
                PresentationKind.REVERSIBLE_CALIBRATED, calibration,
            ),
        )
        pasta = self.resolved("Corn Spaghetti")
        noodles = PlannedMealItem(
            pasta, Decimal("2"), "about 2 scoop-sized portions",
            presentation_binding=freeze_presentation(
                pasta, Decimal("2"), "about 2 scoop-sized portions", PresentationKind.DESCRIPTIVE_ONLY,
            ),
        )
        second = self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY, 1, (sweet, noodles))), created_at=T0 + timedelta(hours=1))
        bindings = self.build(second, at=T0 + timedelta(hours=2)).active_items
        self.assertEqual(bindings[0].presentation_kind, PresentationKind.CALIBRATED_VISUAL)
        self.assertEqual(bindings[0].presentation_binding.calibration, calibration)
        self.assertEqual(bindings[1].presentation_kind, PresentationKind.DESCRIPTIVE_ONLY)
        self.assertIsNone(bindings[1].presentation_binding.calibration)


if __name__ == "__main__":
    unittest.main()
