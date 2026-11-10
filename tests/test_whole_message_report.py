"""Offline semantic-contract fixtures for the isolated whole-message path."""

from __future__ import annotations

from tests.catalog_plan_fixture import pin_fixture_plan

from datetime import timedelta
from dataclasses import replace
from decimal import Decimal
import json
import subprocess
import unittest

from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_whole_message import (
    WholeMessageReportValidationError, validate_whole_message_report,
)
from nutrition_optimizer.openclaw_whole_message_report import (
    OpenClawWholeMessageReportError, OpenClawWholeMessageReportInterpreter,
)
from tests import test_meal_report_world as world_fixture


CHAT = world_fixture.CHAT
T0 = world_fixture.T0


def quantity(kind, value=None, unit=None, text=None):
    return {"kind": kind, "value": value, "unit": unit, "text": text}


def claim(food_id, reference, kind=None, *, plan_item_id=None, value=None, unit=None,
          text=None, action="eaten", operation="state", target_draft_fact_id=None):
    return {
        "action": action, "food_id": food_id, "plan_item_id": plan_item_id,
        "reference_text": reference, "operation": operation, "target_draft_fact_id": target_draft_fact_id,
        "historical_recipe_selected": False,
        "quantity": quantity(kind, value, unit, text) if kind is not None else None,
    }


def report(*claims, unresolved=(), scope="complete"):
    return {"intent": "meal_report", "report_scope": scope,
            "claims": list(claims), "unresolved": list(unresolved)}


class RecordedRunner:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        envelope = {"ok": True, "toolName": "llm-task", "source": "plugin",
                    "output": {"details": {"json": self.payload, "provider": "openai", "model": "gpt-6-luna"}}}
        return subprocess.CompletedProcess(args, 0, json.dumps(envelope), "")


class WholeMessageReportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = world_fixture.MealReportWorldTests("test_active_plan_current_menu_and_personal_authority_are_distinct")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.world = self._breakfast_world()
        self.view = build_semantic_report_world(self.world)
        self.ids = {item["name"]: item["food_id"] for item in self.view["candidates"]}
        self.items = {item["name"]: item["plan_item_id"] for item in self.view["active_recommendation"]}

    def _breakfast_world(self):
        f = self.fixture
        sausage = f.resolved("Chicken Breakfast Sausage")
        eggs = f.resolved("Scrambled Eggs")
        potatoes = f.resolved("Breakfast Potatoes")
        old = f.state.save_scheduled_meal_plan(pin_fixture_plan(f.state, MealPlan(f.active_plan().service_date, 1, (
            PlannedMealItem(sausage, Decimal("2"), "2 sausages"),
            PlannedMealItem(eggs, Decimal("2"), "about 2 baseball-sized portions"),
            PlannedMealItem(potatoes, Decimal("1"), "1 portion"),
        ))), created_at=T0)
        dispatch = f.state.load_scheduled_recommendation_dispatch_for_plan(old.plan_id)
        f.state.claim_scheduled_recommendation_delivery(dispatch, started_at=T0)
        f.state.mark_scheduled_recommendation_delivered(dispatch, delivered_at=T0 + timedelta(minutes=5))
        replacement = f.state.save_replacement_meal_plan(
            old, pin_fixture_plan(f.state, f.active_plan()), source_event_id="semantic-breakfast", chat_guid=CHAT,
            rejected_plan_item_ids=("item_1",), whole_meal=False,
            reply_text="Updated breakfast", created_at=T0 + timedelta(minutes=20),
        )
        f.state.claim_replacement_recommendation_delivery(replacement, started_at=T0 + timedelta(minutes=25))
        f.state.mark_replacement_recommendation_delivered(replacement, delivered_at=T0 + timedelta(minutes=30))
        return f.build(f.state.load_meal_plan(replacement.plan_id), at=T0 + timedelta(minutes=45))

    def invoke(self, message, payload, world=None):
        runner = RecordedRunner(payload)
        result = OpenClawWholeMessageReportInterpreter("/test/openclaw", runner=runner).interpret(world or self.world, message)
        self.assertEqual(len(runner.calls), 1)
        params = json.loads(runner.calls[0][0][-1])["args"]
        self.assertEqual(params["model"], "openai/gpt-6-luna")
        self.assertEqual(params["thinking"], "high")
        self.assertEqual(json.loads(params["input"])["user_message"], message)
        self.assertEqual(json.loads(params["input"])["report_world"], build_semantic_report_world(world or self.world))
        self.assertIn("OUTPUT CONTRACT", params["prompt"])
        return result, params

    def test_breakfast_regression_quantity_ownership_and_bounded_view(self):
        eggs, biscuit, sausage = (self.ids[name] for name in
                                   ("Scrambled Eggs", "Biscuit", "Chicken Breakfast Sausage"))
        payload = report(
            claim(eggs, "eggs", "as_recommended", plan_item_id=self.items["Scrambled Eggs"], text="recommended amount"),
            claim(biscuit, "biscuit", "count", plan_item_id=self.items["Biscuit"], value="1", text="1 biscuit"),
            claim(sausage, "sausages", "count", value="2", text="2 sausages"),
        )
        result, params = self.invoke(
            "I ended up have the recommended amount of eggs, 1 biscuit, and 2 sausages", payload,
        )
        self.assertEqual([(c.food_id, c.plan_item_id, c.quantity.kind, c.quantity.value) for c in result.claims], [
            (eggs, self.items["Scrambled Eggs"], "as_recommended", None),
            (biscuit, self.items["Biscuit"], "count", "1"),
            (sausage, None, "count", "2"),
        ])
        self.assertFalse(result.unresolved)
        visible = json.loads(params["input"])["report_world"]
        self.assertEqual(visible["active_recommendation"][1]["displayed_amount"], "about 2 baseball-sized portions")
        self.assertEqual(visible["active_recommendation"][1]["presentation_authority"], "descriptive_only")
        self.assertTrue(visible["active_recommendation"][1]["has_exact_stored_amount"])
        self.assertEqual({item["name"] for item in visible["superseded_prior_recommendation"]},
                         {"Chicken Breakfast Sausage", "Scrambled Eggs", "Breakfast Potatoes"})
        self.assertEqual(next(c for c in visible["candidates"] if c["food_id"] == sausage)["active_plan_item_ids"], [])
        self.assertEqual(next(c for c in visible["candidates"] if c["food_id"] == biscuit)["source_class"], "personal_derived")
        rendered = params["input"]
        for forbidden in ("calories", "protein_g", "carbohydrates_g", "fat_g", "nutrition_snapshot_id", "source_identifier", "official_servings", "prior_plan_id", "draft_id"):
            self.assertNotIn(forbidden, rendered)

    def test_order_punctuation_and_plan_relative_phrases(self):
        egg = self.ids["Scrambled Eggs"]
        biscuit = self.ids["Biscuit"]
        sausage = self.ids["Chicken Breakfast Sausage"]
        cases = (
            ("2 sausages, one biscuit, and the recommended eggs", report(
                claim(sausage, "sausages", "count", value="2", text="2 sausages"),
                claim(biscuit, "biscuit", "count", plan_item_id=self.items["Biscuit"], value="1", text="one biscuit"),
                claim(egg, "eggs", "as_recommended", plan_item_id=self.items["Scrambled Eggs"], text="recommended eggs"))),
            ("had eggs recommended amount 1 biscuit 2 sausages", report(
                claim(egg, "eggs", "as_recommended", plan_item_id=self.items["Scrambled Eggs"], text="recommended amount"),
                claim(biscuit, "biscuit", "count", plan_item_id=self.items["Biscuit"], value="1", text="1 biscuit"),
                claim(sausage, "sausages", "count", value="2", text="2 sausages"))),
            ("I ate all the eggs", report(claim(egg, "eggs", "as_recommended", plan_item_id=self.items["Scrambled Eggs"], text="all the eggs"))),
            ("I ate half the eggs", report(claim(egg, "eggs", "fraction_of_recommended", plan_item_id=self.items["Scrambled Eggs"], value="0.5", text="half the eggs"))),
            ("I ate 1 baseball-sized portion of eggs", report(claim(egg, "eggs", "visual", plan_item_id=self.items["Scrambled Eggs"], value="1", unit="baseball-sized portion", text="1 baseball-sized portion"))),
            ("I had 1 biscuit", report(claim(biscuit, "biscuit", "count", plan_item_id=self.items["Biscuit"], value="1", text="1 biscuit"))),
            ("I had 2 sausages", report(claim(sausage, "sausages", "count", value="2", text="2 sausages"))),
            ("I didn't eat the cinnamon rolls", report(claim(self.ids["Cinnamon Rolls"], "cinnamon rolls", plan_item_id=self.items["Cinnamon Rolls"], action="skipped"))),
        )
        for message, payload in cases:
            with self.subTest(message=message):
                actual, _ = self.invoke(message, payload)
                self.assertEqual(actual.model_dump(mode="json"), payload)

    def test_absent_prior_and_ambiguity_use_unresolved(self):
        stale = self.fixture.build(self.world.active_plan, at=T0 + timedelta(hours=5))
        view = build_semantic_report_world(stale)
        self.assertFalse(view["superseded_prior_recommendation"])
        self.assertNotIn("Chicken Breakfast Sausage", [x["name"] for x in view["superseded_prior_recommendation"]])
        absent = replace(stale, candidates=tuple(
            item for item in stale.candidates if item.canonical_name != "Chicken Breakfast Sausage"
        ))
        self.invoke("I had the old sausage", report(unresolved=({
            "reference_text": "old sausage", "reason": "unrecognized_reference", "candidate_ids": [],
        },)), world=absent)
        with self.assertRaises(WholeMessageReportValidationError):
            validate_whole_message_report(report(claim(self.ids["Chicken Breakfast Sausage"], "old sausage", "count", value="2")), build_semantic_report_world(absent))
        sausage_ids = [self.ids["Chicken Breakfast Sausage"], self.ids["Vegan Sausage Patties"]]
        result, _ = self.invoke("I ate 2 sausages", report(unresolved=({
            "reference_text": "sausages", "reason": "ambiguous_food", "candidate_ids": sausage_ids,
        },)))
        self.assertFalse(result.claims)
        self.assertEqual(result.unresolved[0].candidate_ids, tuple(sausage_ids))

    def test_draft_correction_and_short_answer_context(self):
        from nutrition_optimizer.durable_state import DraftClarification, DraftPlannedItem
        biscuit_id = self.items["Biscuit"]
        planned = (
            DraftPlannedItem(self.items["Cinnamon Rolls"], "skipped", None, None, "no cinnamon rolls"),
            DraftPlannedItem(biscuit_id, "eaten", None, None, "2 biscuits", "2 biscuits", "unresolved", "quantity_unclear"),
        )
        draft, _ = self.fixture.state.save_meal_report_draft(
            chat_guid=CHAT, persisted_plan=self.world.active_plan, current_draft=None,
            planned_items=planned, unplanned_items=(),
            clarifications=(DraftClarification("quantity_unclear", biscuit_id),),
            last_prompt="How many biscuits did you eat?", source_event_id="semantic-draft",
            intent="meal_report", processed_at=T0,
        )
        world = self.fixture.build(self.world.active_plan, at=T0 + timedelta(minutes=45), draft=draft)
        payload = report(claim(self.ids["Biscuit"], "biscuit", "count",
                               plan_item_id=biscuit_id, value="1", text="1 biscuit", operation="correction"), scope="partial")
        result, params = self.invoke("Actually make that 1 biscuit", payload, world=world)
        self.assertEqual(result.claims[0].operation, "correction")
        pending = json.loads(params["input"])["report_world"]["pending_draft"]
        self.assertEqual(pending["facts"][0]["action"], "skipped")
        self.assertEqual(pending["facts"][1]["food_id"], self.ids["Biscuit"])
        self.assertEqual(pending["unresolved"][0]["plan_item_id"], biscuit_id)
        self.assertEqual(pending["last_question"], "How many biscuits did you eat?")

    def test_unmaterialized_biscuit_still_has_semantic_identity_and_count(self):
        fresh = world_fixture.MealReportWorldTests("test_unmaterialized_personal_biscuit_is_read_only_and_parent_linked")
        fresh.setUp()
        self.addCleanup(fresh.doCleanups)
        rolls = fresh.resolved("Cinnamon Rolls")
        active = fresh.state.save_meal_plan(
            pin_fixture_plan(fresh.state, MealPlan(world_fixture.DAY, 1, (PlannedMealItem(rolls, Decimal("1"), "1 cinnamon roll"),))),
            created_at=T0 + timedelta(hours=2),
        )
        world = fresh.build(active, at=T0 + timedelta(hours=3))
        personal = next(candidate for candidate in world.candidates if candidate.canonical_name == "Biscuit")
        self.assertFalse(personal.materialized)
        visible = next(candidate for candidate in build_semantic_report_world(world)["candidates"]
                       if candidate["name"] == "Biscuit")
        self.assertEqual(visible["source_class"], "personal_derived")
        self.assertTrue(visible["quantity_capabilities"]["count"])
        self.assertEqual(visible["active_plan_item_ids"], [])
        self.assertNotIn("nutrition_snapshot_id", visible)

    def test_remaining_quantity_kinds_are_semantic_only(self):
        egg = self.ids["Scrambled Eggs"]
        plan_item = self.items["Scrambled Eggs"]
        for payload, expected in (
            (claim(egg, "eggs", "measure", plan_item_id=plan_item, value="4", unit="oz", text="4 oz"), "measure"),
            (claim(egg, "eggs", "same_as_draft", plan_item_id=plan_item, text="same amount as before"), "same_as_draft"),
            (claim(egg, "eggs", "unspecified", plan_item_id=plan_item), "unspecified"),
        ):
            with self.subTest(kind=expected):
                result = validate_whole_message_report(report(payload), self.view)
                self.assertEqual(result.claims[0].quantity.kind, expected)
                self.assertNotIn("official_servings", result.model_dump())

    def test_schema_and_world_reference_rejection(self):
        biscuit = self.ids["Biscuit"]
        good = claim(biscuit, "biscuit", "count", plan_item_id=self.items["Biscuit"], value="1")
        bad = (
            {**report(good), "extra": 1},
            report({**good, "food_id": "food_999"}),
            report({**good, "plan_item_id": self.items["Scrambled Eggs"]}),
            report({**good, "quantity": quantity("count", "NaN")}),
            report({**good, "quantity": quantity("count", "0")}),
            report({**good, "quantity": quantity("count", "Infinity")}),
            report({**good, "quantity": quantity("unsupported", "1")}),
            report({**good, "quantity": None}),
            report({**good, "action": "skipped"}),
            report(claim(biscuit, "biscuit", "as_recommended")),
            report(unresolved=({"reference_text": "unknown", "reason": "ambiguous_food", "candidate_ids": ["food_999"]},)),
            report({**good, "nutrition_totals": {"calories": 100}}),
        )
        for payload in bad:
            with self.subTest(payload=payload):
                with self.assertRaises(WholeMessageReportValidationError):
                    validate_whole_message_report(payload, self.view)
                with self.assertRaisesRegex(OpenClawWholeMessageReportError, "interpretation failed"):
                    OpenClawWholeMessageReportInterpreter("/test/openclaw", runner=RecordedRunner(payload)).interpret(self.world, "I had a biscuit")


if __name__ == "__main__":
    unittest.main()
