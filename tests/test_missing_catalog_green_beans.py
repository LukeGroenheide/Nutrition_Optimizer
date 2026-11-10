"""Public FD fixture reproducing the Oct 12 10 oz brisket + 8 oz beans report."""

from tests.catalog_plan_fixture import pin_fixture_plan
from datetime import date, datetime, timezone, timedelta
from decimal import Decimal, localcontext
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.food_resolution import FoodResolutionRequest, LocalFDFoodResolver
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_report_pilot import SemanticReportPilotConfig
from nutrition_optimizer.meal_report_routing import MealReportRoutingSemanticResult
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, PILOT_MODEL_REF
from tests.test_meal_report_conversation import RecordingSender
from tests.test_semantic_report_pilot import PilotRunner, named_claim
from tests.test_whole_message_report import report, quantity, claim

DAY = date(2026, 10, 12)
AT = datetime(2026, 10, 12, 18, 57, tzinfo=timezone.utc)
CHAT = "fixture-chat"


class ContextRouter:
    def __init__(self):
        self.contexts = []
    def interpret(self, *args):
        raise AssertionError("legacy food interpretation must not run")
    def interpret_report_routing(self, text):
        return MealReportRoutingSemanticResult(intent="report_or_clarification", explicit_meal_slot="lunch")
    def interpret_report_routing_with_context(self, text, context):
        self.contexts.append(context)
        return MealReportRoutingSemanticResult(intent="report_or_clarification", explicit_meal_slot=context["meal_slot"])


class MissingCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "fixture.sqlite3"
        self.cat = OfficialNutritionCatalog(self.path)
        self.addCleanup(self.cat.close)
        self.state = DurableMealState(self.cat)
        data = json.loads((Path(__file__).parent / "fixtures/green_beans_historical.json").read_text())
        self.fixture = data
        conn = self.cat._connection
        with conn:
            for table, rows in [("nutrition_snapshots", data["snapshots"]), ("fd_menu_occurrences", data["occurrences"])]:
                for row in rows:
                    keys = list(row)
                    conn.execute("INSERT INTO " + table + " (" + ",".join(keys) + ") VALUES (" + ",".join("?" for _ in keys) + ")", tuple(row[k] for k in keys))
            conn.execute("INSERT INTO fd_refresh_runs VALUES (1,'FDMealPlanner','2026-10-12','2026-10-12',?,?, 'complete')", (AT.isoformat(), AT.isoformat()))
            for row in data["occurrences"]:
                if row["service_date"] == DAY.isoformat():
                    conn.execute("INSERT INTO fd_refresh_occurrences VALUES (1,?)", (row["occurrence_id"],))
        from nutrition_optimizer.fdmealplanner.meal_coverage import backfill_legacy_coverage
        with conn:backfill_legacy_coverage(conn)
        food = LocalFDFoodResolver(self.cat).resolve(FoodResolutionRequest("Refried Beans", DAY, meal=2))
        self.plan = self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY, 2, (PlannedMealItem(food, Decimal("2"), "8 oz refried beans"),))), created_at=AT)
        self.sender = RecordingSender()
        self.router = ContextRouter()
        self.runner = PilotRunner(self.initial)
        # Test oracle identifies the six fixture recipes, not the production
        # retrieval algorithm. Combinations are supplied but semantically excluded.
        def historical(world):
            return dict(retrieval_fingerprint=world['retrieval_fingerprint'],matches=[dict(fact_id=f['fact_id'],
                matching_candidate_ids=[c['candidate_id'] for c in f['candidates'] if c['snapshot_id'] in {8,11,44,190,191,221}],
                selected_candidate_id=None,explicit_identity=False) for f in world['retrievals']])
        self.runner.historical_payload=historical
        self.clock = NutritionApplicationClock(lambda: AT)

    def initial(self, view):
        return report(named_claim(view, "Smoked Barbecue Beef Brisket", "measure", additional=True,
                                  value="10", unit="oz", text="about 10 oz"), unresolved=[{
            "reference_text": "green beans", "reason": "unrecognized_reference", "candidate_ids": [],
            "quantity": quantity("measure", "8", "oz", "8 oz"), "target_draft_fact_id": None,
        }])

    def send(self, text="Lunch I had about 10 oz of brisket and 8 oz of green beans", guid="initial"):
        handler = MessageScopedMealReportMessageHandler(
            self.sender, ApplicationMessagingConfig(expected_chat_guid=CHAT), self.router,
            catalog_path=self.path, clock=self.clock,
            pilot_config=SemanticReportPilotConfig(True, CHAT),
            pilot_interpreter=OpenClawWholeMessageReportInterpreter("/fixture/openclaw", runner=self.runner, model_ref=PILOT_MODEL_REF))
        handler.handle(IncomingMessage(guid, text, None, CHAT, False))

    def draft(self):
        return self.state.load_active_meal_report_draft(CHAT)

    def test_oct12_preserves_brisket_and_eight_ounces_without_partial_intake(self):
        self.send()
        facts = self.draft().unplanned_items
        self.assertEqual(facts[0].official_servings, Decimal("2.5"))
        self.assertEqual(facts[1].quantity_text, "8 oz")
        self.assertEqual(facts[1].identity_unresolved_reason, "missing_catalog")
        self.assertIn("Historical nutrition choices", self.sender.calls[-1][1])
        self.assertNotIn("What current menu item", self.sender.calls[-1][1])
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_short_preparation_and_uncertainty_replies_receive_pilot_context(self):
        self.send()
        original = self.draft().unplanned_items[0]
        def unresolved(view):
            target = next(f for f in view["pending_draft"]["facts"] if f["identity_status"] == "unresolved")
            return report(unresolved=[{"reference_text": "green beans", "reason": "unrecognized_reference", "candidate_ids": [],
                "quantity": None, "target_draft_fact_id": target["draft_fact_id"]}])
        self.runner.payload = unresolved
        for index, text in enumerate(["steamed", "garlic", "the lemon one", "I don't know"]):
            self.send(text, "reply-" + str(index))
            self.assertEqual(self.draft().unplanned_items[0], original)
            self.assertEqual(self.draft().unplanned_items[1].quantity_text, "8 oz")
        self.assertEqual(len(self.router.contexts), 4)
        self.assertFalse(self.state.get_daily_intake(DAY))

    def selection(self, view, preparation="plain/steamed", *, selected=True, scope="complete", kind="measure", value="8", unit="oz"):
        target = next(f for f in view["pending_draft"]["facts"] if f.get("historical_recipe_offer"))
        choice = next(c for c in target["historical_recipe_offer"]["choices"] if c['name']=={'plain/steamed':'Steamed Green Beans','garlic':'Garlic Green Beans',
            'roasted garlic and onion':'Roasted Garlic and Onion Green Beans','country style':'Country Style Green Beans',
            'lemon':'Lemon Green Beans','spicy':'Spicey Green Beans'}.get(preparation,preparation))
        c = claim(choice["food_id"], choice["name"], kind, value=value, unit=unit, text=f"{value} {unit}",
                  target_draft_fact_id=target["draft_fact_id"])
        c["historical_recipe_selected"] = selected
        return report(c, scope=scope)

    def test_explicit_steamed_selection_atomically_applies_oct12_with_real_historical_provenance(self):
        self.send()
        before = self.draft()
        original_brisket, beans = before.unplanned_items
        original_id = beans.fact_id
        self.runner.payload = self.selection
        self.send("Steamed", "steamed")
        saved = self.state.load_meal_report_draft(before.draft_id)
        self.assertEqual(saved.status, "completed")
        self.assertEqual(saved.unplanned_items[0], original_brisket)
        resolved = saved.unplanned_items[1]
        self.assertEqual(resolved.fact_id, original_id)
        self.assertEqual(resolved.quantity_text, "8 oz")
        self.assertEqual(resolved.food.nutrition_snapshot_id, 11)
        self.assertLess(resolved.food.occurrence.service_date, DAY)
        self.assertEqual(resolved.historical_offer.selection_event_id, "steamed")
        intake = self.state.get_daily_intake(DAY)
        self.assertEqual(len(intake), 2)
        self.assertEqual({i.service_date for i in intake}, {DAY})
        self.assertEqual({i.meal for i in intake}, {"lunch"})
        self.assertEqual(next(i.official_servings for i in intake if i.record.name.endswith("Brisket")), Decimal("2.5"))
        with localcontext() as ctx:
            ctx.prec = 36
            self.assertEqual(next(i.official_servings for i in intake if i.record.name == "Steamed Green Beans"), Decimal("8") / Decimal("3"))
        self.assertEqual(self.state.load_meal_plan(self.plan.plan_id).status, "applied")
        self.assertIn("historical nutrition recipe", self.sender.calls[-1][1])
        calls = len(self.runner.calls)
        self.send("Steamed", "steamed")
        self.assertEqual(len(self.runner.calls), calls)
        self.assertEqual(len(self.state.get_daily_intake(DAY)), 2)
        self.assertFalse(self.cat._connection.execute("pragma foreign_key_check").fetchall())

    def test_offer_contains_six_exact_standalone_recipes_and_no_normal_world_history(self):
        self.send()
        self.assertFalse(any(c.get("historical_nutrition_reference", False) for c in json.loads(self.runner.calls[0]["input"])["report_world"]["candidates"]))
        offer = self.draft().unplanned_items[1].historical_offer
        self.assertEqual(len(offer.choices), 6)
        self.assertEqual({c.snapshot_id for c in offer.choices}, {8, 11, 44, 190, 191, 221})
        self.assertNotIn(234, {c.snapshot_id for c in offer.choices})
        self.assertEqual(len({c.source_value for c in offer.choices}), 6)
        self.assertTrue(all(c.historical_date < DAY.isoformat() for c in offer.choices))

    def test_future_only_occurrence_does_not_establish_eligibility(self):
        with self.cat._connection:
            self.cat._connection.execute("UPDATE fd_menu_occurrences SET service_date='2026-10-13' WHERE nutrition_snapshot_id=11")
        self.send()
        self.assertNotIn(11, {c.snapshot_id for c in self.draft().unplanned_items[1].historical_offer.choices})

    def test_two_garlic_preparations_stay_distinct(self):
        self.send()
        def ambiguous(view):
            target = view["pending_draft"]["facts"][1]
            ids = [c["food_id"] for c in target["historical_recipe_offer"]["choices"] if "garlic" in c["preparation"].lower()]
            return report(unresolved=[{"reference_text": "green beans", "reason": "ambiguous_food", "candidate_ids": ids,
                                      "quantity": None, "target_draft_fact_id": target["draft_fact_id"]}])
        self.runner.payload = ambiguous
        self.send("Garlic", "garlic-ambiguous")
        self.assertFalse(self.state.get_daily_intake(DAY))
        self.runner.payload = lambda v: self.selection(v, "garlic")
        self.send("Use Garlic Green Beans, without onions", "garlic")
        self.assertEqual(self.state.get_daily_intake(DAY)[1].record.name, "Garlic Green Beans")

    def test_similarity_without_explicit_selection_is_rejected(self):
        self.send()
        before = self.draft()
        self.runner.payload = lambda v: self.selection(v, selected=False)
        for i, text in enumerate(["yes", "green beans", "something similar"]):
            self.send(text, "not-selected-" + str(i))
            self.assertEqual(self.draft(), before)
            self.assertFalse(self.state.get_daily_intake(DAY))

    def test_unknown_preparation_retains_amount_and_brisket(self):
        self.send()
        original = self.draft().unplanned_items[0]
        def unknown(view):
            target = view["pending_draft"]["facts"][1]
            return report(unresolved=[{"reference_text": "green beans", "reason": "unknown_preparation", "candidate_ids": [],
                                      "quantity": None, "target_draft_fact_id": target["draft_fact_id"]}])
        self.runner.payload = unknown
        self.send("I don't know", "unknown")
        self.assertEqual(self.draft().unplanned_items[0], original)
        self.assertEqual(self.draft().unplanned_items[1].quantity_text, "8 oz")
        self.assertIn("preparation is unknown", self.sender.calls[-1][1])
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_unsupported_visual_keeps_identity_selected_but_no_intake(self):
        self.send()
        self.runner.payload = lambda v: self.selection(v, kind="visual", value="2", unit="scoops")
        self.send("Steamed, two scoops", "visual")
        beans = self.draft().unplanned_items[1]
        self.assertEqual(beans.identity_status, "resolved")
        self.assertEqual(beans.quantity_status, "unresolved")
        self.assertEqual(beans.historical_offer.selected_snapshot_id, 11)
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_recommendation_relative_authority_and_wrong_target_are_rejected(self):
        self.send()
        before = self.draft()
        def bad(view):
            result = self.selection(view)
            result["claims"][0]["plan_item_id"] = "item_1"
            result["claims"][0]["quantity"] = quantity("as_recommended")
            return result
        self.runner.payload = bad
        self.send("Steamed at recommended amount", "bad-plan")
        self.assertEqual(self.draft(), before)
        def wrong(view):
            result = self.selection(view)
            result["claims"][0]["target_draft_fact_id"] = view["pending_draft"]["facts"][0]["draft_fact_id"]
            return result
        self.runner.payload = wrong
        self.send("Steamed", "bad-target")
        self.assertEqual(self.draft(), before)
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_reload_and_new_historical_occurrence_do_not_rebase_frozen_offer(self):
        self.send()
        offer = self.draft().unplanned_items[1].historical_offer
        row = next(r for r in self.fixture["occurrences"] if r["nutrition_snapshot_id"] == 11).copy()
        row.update(occurrence_id=99999, occurrence_key="newer-history", service_date="2026-10-11")
        with self.cat._connection:
            self.cat._connection.execute("INSERT INTO fd_menu_occurrences (" + ",".join(row) + ") VALUES (" + ",".join("?" for _ in row) + ")", tuple(row.values()))
        self.cat.close()
        self.cat = OfficialNutritionCatalog(self.path)
        self.addCleanup(self.cat.close)
        self.state = DurableMealState(self.cat)
        self.assertEqual(self.draft().unplanned_items[1].historical_offer, offer)
        self.runner.payload = self.selection
        self.send("Steamed", "after-reload")
        beans = next(i for i in self.state.get_daily_intake(DAY) if i.record.name == "Steamed Green Beans")
        self.assertEqual(beans.occurrence.occurrence_id, next(c.occurrence_id for c in offer.choices if c.snapshot_id == 11))

    def test_concurrent_draft_edit_and_stale_plan_fail_closed(self):
        self.send()
        self.runner.payload = self.selection
        def edit():
            with self.cat._connection:
                self.cat._connection.execute("UPDATE meal_report_drafts SET revision=revision+1 WHERE draft_id=?", (self.draft().draft_id,))
        self.runner.after = edit
        self.send("Steamed", "concurrent-edit")
        self.assertFalse(self.state.get_daily_intake(DAY))
        def stale():
            with self.cat._connection:
                self.cat._connection.execute("UPDATE meal_plans SET status='superseded' WHERE plan_id=?", (self.plan.plan_id,))
        self.runner.after = stale
        self.send("Steamed", "stale-plan")
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_changed_offer_without_draft_revision_fails_closed(self):
        self.send()
        self.runner.payload = self.selection
        def change():
            draft = self.draft()
            beans = draft.unplanned_items[1]
            changed = replace(beans.historical_offer, choices=beans.historical_offer.choices[1:])
            with self.cat._connection:
                self.cat._connection.execute("UPDATE meal_report_historical_offers SET offer_json=? WHERE draft_id=? AND fact_id=?", (changed.to_json(), draft.draft_id, beans.fact_id))
        self.runner.after = change
        self.send("Steamed", "changed-offer")
        self.assertFalse(self.state.get_daily_intake(DAY))

    def add_current(self, snapshot_id, occurrence_id):
        row = next(r for r in self.fixture["occurrences"] if r["nutrition_snapshot_id"] == snapshot_id).copy()
        row.update(occurrence_id=occurrence_id, occurrence_key="current-" + str(occurrence_id), service_date=DAY.isoformat(), meal_period_id="2", meal_period_name="lunch")
        with self.cat._connection:
            self.cat._connection.execute("INSERT INTO fd_menu_occurrences (" + ",".join(row) + ") VALUES (" + ",".join("?" for _ in row) + ")", tuple(row.values()))
            self.cat._connection.execute("INSERT INTO fd_refresh_occurrences VALUES (1,?)", (occurrence_id,))

    def test_ambiguous_current_candidates_keep_existing_disambiguation(self):
        self.add_current(11, 99991)
        self.add_current(190, 99992)
        def current(view):
            result = self.initial(view)
            result["unresolved"][0]["reason"] = "ambiguous_food"
            result["unresolved"][0]["candidate_ids"] = [c["food_id"] for c in view["candidates"] if c["name"] in {"Steamed Green Beans", "Garlic Green Beans"}]
            return result
        self.runner.payload = current
        self.send()
        self.assertIsNone(self.draft().unplanned_items[1].historical_offer)
        self.assertIn("Which current menu item", self.sender.calls[-1][1])
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_current_menu_consumption_needs_no_historical_offer(self):
        self.add_current(11, 99991)
        self.runner.payload = lambda v: report(named_claim(v, "Smoked Barbecue Beef Brisket", "measure", additional=True, value="10", unit="oz", text="10 oz"),
                                                named_claim(v, "Steamed Green Beans", "measure", additional=True, value="8", unit="oz", text="8 oz"))
        self.send()
        self.assertEqual(len(self.state.get_daily_intake(DAY)), 2)
        self.assertEqual(self.cat._connection.execute("select count(*) from meal_report_historical_offers").fetchone()[0], 0)
        self.assertEqual(next(i.occurrence.occurrence_id for i in self.state.get_daily_intake(DAY) if i.record.name == "Steamed Green Beans"), 99991)

    def test_recipe_version_drift_is_not_approved_by_same_name(self):
        with self.cat._connection:
            row = self.cat._connection.execute("SELECT * FROM nutrition_snapshots WHERE snapshot_id=11").fetchone()
            changed = dict(row)
            changed.update(snapshot_id=99911, content_signature="different-version")
            self.cat._connection.execute("INSERT INTO nutrition_snapshots (" + ",".join(changed) + ") VALUES (" + ",".join("?" for _ in changed) + ")", tuple(changed.values()))
            self.cat._connection.execute("UPDATE fd_menu_occurrences SET content_signature='different-version', nutrition_snapshot_id=99911 WHERE nutrition_snapshot_id=11")
        self.send()
        self.assertNotIn(11, {c.snapshot_id for c in self.draft().unplanned_items[1].historical_offer.choices})

    def test_outside_offer_id_and_non_targeted_selection_fail_closed(self):
        self.send()
        before = self.draft()
        def no_target(view):
            result = self.selection(view)
            result["claims"][0]["target_draft_fact_id"] = None
            return result
        self.runner.payload = no_target
        self.send("Steamed", "no-target")
        self.assertEqual(self.draft(), before)
        def wrong_id(view):
            result = self.selection(view)
            result["claims"][0]["food_id"] = next(c["food_id"] for c in view["candidates"] if c["name"] == "Refried Beans")
            return result
        self.runner.payload = wrong_id
        self.send("Steamed", "outside-offer")
        self.assertEqual(self.draft(), before)
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_migration_is_additive_and_read_only_v14_rejected(self):
        from nutrition_optimizer.fdmealplanner.catalog import NutritionCatalogError
        before = self.cat._connection.execute("select count(*) from nutrition_snapshots").fetchone()[0]
        with self.cat._connection:
            self.cat._connection.execute("DROP TABLE meal_report_historical_offers")
            self.cat._connection.execute("PRAGMA user_version=14")
        with self.assertRaises(NutritionCatalogError):
            OfficialNutritionCatalog(self.path, read_only=True)
        self.assertEqual(self.cat._connection.execute("pragma user_version").fetchone()[0], 14)
        with OfficialNutritionCatalog(self.path) as migrated:
            self.assertEqual(migrated._connection.execute("pragma user_version").fetchone()[0], 24)
            self.assertEqual(migrated._connection.execute("select count(*) from nutrition_snapshots").fetchone()[0], before)
            self.assertFalse(migrated._connection.execute("pragma foreign_key_check").fetchall())

    def test_partial_report_and_later_completion_keep_selected_authority(self):
        def partial(view):
            result = self.initial(view)
            result["report_scope"] = "partial"
            return result
        self.runner.payload = partial
        self.send()
        self.runner.payload = lambda v: self.selection(v, scope="partial")
        self.send("Steamed", "selected-partial")
        self.assertFalse(self.state.get_daily_intake(DAY))
        self.assertEqual(self.draft().unplanned_items[1].historical_offer.selection_event_id, "selected-partial")
        self.runner.payload = lambda v: report(scope="complete")
        self.send("That's all", "complete")
        self.assertEqual(len(self.state.get_daily_intake(DAY)), 2)
        self.assertFalse(self.cat._connection.execute("pragma foreign_key_check").fetchall())

    def test_selected_identity_visual_amount_can_be_resolved_by_later_ounces(self):
        self.send()
        self.runner.payload = lambda v: self.selection(v, kind="visual", value="2", unit="scoops")
        self.send("Steamed, two scoops", "visual")
        self.assertEqual(self.draft().unplanned_items[1].quantity_text, "2 scoops")
        self.runner.payload = lambda v: self.selection(v, selected=False)
        self.send("8 oz", "exact-amount")
        self.assertEqual(len(self.state.get_daily_intake(DAY)), 2)
        saved = self.state.load_meal_report_draft(self.state.load_meal_report_message_event("visual").draft_id)
        self.assertEqual(saved.unplanned_items[1].historical_offer.selection_event_id, "visual")

    def test_structured_amount_survives_even_when_literal_quantity_text_is_null(self):
        def no_text(view):
            result = self.initial(view)
            result["unresolved"][0]["quantity"]["text"] = None
            return result
        self.runner.payload = no_text
        self.send()
        self.assertEqual(self.draft().unplanned_items[1].quantity_text, "8 oz")

    def test_real_routing_adapter_carries_pending_question_without_food_authority(self):
        from nutrition_optimizer.openclaw_meal_report import OpenClawMealReportInterpreter
        from tests.test_openclaw_meal_report import Runner
        runner = Runner({"intent": "report_or_clarification", "explicit_meal_slot": "lunch"})
        interpreter = OpenClawMealReportInterpreter("/fixture/openclaw", runner=runner)
        context = {"meal_slot": "lunch", "question_type": "missing_catalog_food_preparation", "foods": ["green beans"]}
        result = interpreter.interpret_report_routing_with_context("steamed", context)
        self.assertEqual(result.intent, "report_or_clarification")
        args = json.loads(runner.calls[0][0][-1])["args"]
        self.assertEqual(json.loads(args["input"])["pending_clarification"], context)
        self.assertIn("Short preparation answers", args["prompt"])
        self.assertNotIn("nutrition_snapshot_id", args["input"])
        self.assertNotIn("official_servings", args["input"])

    def test_named_preparation_and_typo_only_offer_without_selecting(self):
        def named(view):
            result = self.initial(view)
            result["unresolved"][0]["reference_text"] = "Spicy Green Beans"
            return result
        self.runner.payload = named
        self.send("Lunch I had 10 oz brisket and 8 oz spicy green beans")
        beans = self.draft().unplanned_items[1]
        self.assertEqual(beans.identity_status, "unresolved")
        self.assertIsNone(beans.historical_offer.selection_event_id)
        self.assertEqual(len(beans.historical_offer.choices), 6)
        self.assertFalse(self.state.get_daily_intake(DAY))

    def test_current_refresh_does_not_switch_selected_reference_to_current_occurrence(self):
        self.send()
        original = next(c for c in self.draft().unplanned_items[1].historical_offer.choices if c.snapshot_id == 11)
        self.add_current(11, 99991)
        self.runner.payload = self.selection
        self.send("Steamed", "after-current-refresh")
        beans = next(i for i in self.state.get_daily_intake(DAY) if i.record.name == "Steamed Green Beans")
        self.assertEqual(beans.occurrence.occurrence_id, original.occurrence_id)
        self.assertLess(beans.occurrence.service_date, DAY)

    def test_current_reappearance_cannot_bypass_frozen_offer_selection(self):
        self.send()
        original = self.draft()
        self.add_current(11, 99991)
        self.runner.payload = lambda v: self.selection(v, selected=False)
        self.send("yes", "current-reappearance-no-selection")
        self.assertEqual(self.draft(), original)
        self.assertFalse(self.state.get_daily_intake(DAY))
