
from tests.catalog_plan_fixture import pin_fixture_plan
from tests.calibration_fixtures import calibration_for
"""Offline production pilot routing, transactions, replay and authority regressions."""
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
import json
import subprocess
import unittest
from unittest.mock import patch

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DraftClarification, DurableMealState
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_report_conversation import PILOT_RETRY_REPLY_TEXT
from nutrition_optimizer.meal_report_pilot import SemanticReportPilotConfig, PILOT_ENABLED_ENV_VAR, PILOT_CHAT_ENV_VAR
from nutrition_optimizer.meal_report_routing import MealReportRoutingSemanticResult
from nutrition_optimizer.meal_report_validation import BoundSemanticReport, ReportWorldInvariantError
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler, MealWorkflowMessageError, open_production_meal_report_runtime
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.nutrition.arithmetic import add_nutrients, scale_nutrients
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, PILOT_MODEL_REF
from nutrition_optimizer.presentation_binding import PresentationKind, freeze_presentation
from nutrition_optimizer.serving_presentation import DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS
from tests import test_meal_report_world as world_fixture
from tests.test_meal_report_world import DAY, CHAT, T0
from tests import test_whole_message_report as semantic_fixture
from tests.test_whole_message_report import claim, report
from tests.test_meal_report_conversation import RecordingSender, semantic, eaten


class LegacyInterpreter:
    def __init__(self):
        self.calls = []
        self.routing = MealReportRoutingSemanticResult(intent="report_or_clarification", explicit_meal_slot=None)

    def interpret_report_routing(self, text):
        return self.routing

    def interpret(self, plan, text):
        self.calls.append(text)
        return semantic(planned=[eaten(plan.item_id(plan.items[0]), plan.items[0].display_name)])


class PilotRunner:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []
        self.after = None
        self.model = "gpt-6-luna"
        self.returncode = 0

    def __call__(self, command, **kwargs):
        params = json.loads(command[-1])["args"]
        self.calls.append(params)
        inputs=json.loads(params['input'])
        if 'historical_world' in inputs:
            payload=self.historical_payload(inputs['historical_world'])
        else:
            world=inputs['report_world']
            payload=self.payload(world) if callable(self.payload) else self.payload
        if self.after:
            self.after()
        return subprocess.CompletedProcess(command, self.returncode, json.dumps({
            "ok": True, "toolName": "llm-task", "source": "plugin",
            "output": {"details": {"json": payload, "provider": "openai", "model": self.model}},
        }), "private transport details")


def named_claim(view, name, kind, *, additional=False, **kwargs):
    food_id = next(c["food_id"] for c in view["candidates"] if c["name"] == name)
    item_id = None if additional else next((i["plan_item_id"] for i in view["active_recommendation"] if i["food_id"] == food_id), None)
    return claim(food_id, name, kind, plan_item_id=item_id, **kwargs)


class PilotConfigTests(unittest.TestCase):
    def test_explicit_single_chat_opt_in_only(self):
        for env in ({}, {PILOT_CHAT_ENV_VAR: CHAT}, {PILOT_ENABLED_ENV_VAR: "false", PILOT_CHAT_ENV_VAR: CHAT},
                    {PILOT_ENABLED_ENV_VAR: "true"}, {PILOT_ENABLED_ENV_VAR: "true", PILOT_CHAT_ENV_VAR: "*"},
                    {PILOT_ENABLED_ENV_VAR: "yes", PILOT_CHAT_ENV_VAR: CHAT},
                    {PILOT_ENABLED_ENV_VAR: "true", PILOT_CHAT_ENV_VAR: "one,two"},
                    {PILOT_ENABLED_ENV_VAR: "true", PILOT_CHAT_ENV_VAR: " "}):
            with self.subTest(env=env):
                self.assertFalse(SemanticReportPilotConfig.from_env(env).accepts(CHAT))
        enabled = SemanticReportPilotConfig.from_env({PILOT_ENABLED_ENV_VAR: "true", PILOT_CHAT_ENV_VAR: CHAT})
        self.assertTrue(enabled.accepts(CHAT))
        self.assertFalse(enabled.accepts(CHAT.upper()))
        self.assertFalse(enabled.accepts("other"))
        with self.assertRaises(ValueError):
            SemanticReportPilotConfig(True)
        with self.assertRaises(ValueError):
            SemanticReportPilotConfig("true", CHAT)


class SemanticReportPilotTests(unittest.TestCase):
    def setUp(self):
        self.fixture = world_fixture.MealReportWorldTests("test_active_plan_current_menu_and_personal_authority_are_distinct")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.catalog = self.fixture.catalog
        self.state = self.fixture.state
        self.clock = NutritionApplicationClock(lambda: T0 + timedelta(hours=1))
        self.sender = RecordingSender()
        self.legacy = LegacyInterpreter()
        self.runner = PilotRunner(lambda v: report(named_claim(v, "Scrambled Eggs", "as_recommended")))
        self.interpreter = OpenClawWholeMessageReportInterpreter("/test/openclaw", runner=self.runner, model_ref=PILOT_MODEL_REF)
        self.config = SemanticReportPilotConfig(True, CHAT)
        self.active = None

    def save(self, *items):
        self.active = self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY, 1, tuple(items))), created_at=T0)
        return self.active

    def eggs(self):
        f = self.fixture.resolved("Scrambled Eggs")
        return PlannedMealItem(f, Decimal("2"), "about 2 baseball-sized portions", presentation_binding=freeze_presentation(
            f, Decimal("2"), "about 2 baseball-sized portions", PresentationKind.DESCRIPTIVE_ONLY))

    def handler(self):
        return MessageScopedMealReportMessageHandler(
            self.sender, ApplicationMessagingConfig(expected_chat_guid=CHAT), self.legacy,
            catalog_path=self.catalog.path,
            clock=self.clock, pilot_config=self.config, pilot_interpreter=self.interpreter,
        )

    def send(self, text, guid="pilot-message"):
        now=self.clock.now()+timedelta(seconds=1)
        self.clock=NutritionApplicationClock(lambda:now)
        return self.handler().handle(IncomingMessage(text=text, chat_guid=CHAT, message_guid=guid, sender_address=None, is_from_me=False,sent_at=now))

    def approve_shake(self,guid):
        from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
        proposal=next(p for p in MealReportProposalStore(self.state).pending(CHAT) if p.payload.get('consumption_kind')=='shake')
        self.assertEqual(self.state.load_shake(DAY,proposal.payload['shake_slot'])['status'],'pending')
        self.send('yes',guid=guid)

    def intake(self):
        return self.state.get_daily_intake(DAY)

    def test_recommended_eggs_use_exact_frozen_amount_without_ounces(self):
        self.save(self.eggs())
        self.send("I had the recommended amount of eggs")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("2")])
        self.assertNotIn("clarification", self.sender.calls[0][1])
        self.assertNotIn("ounce", self.sender.calls[0][1].lower())
        self.assertEqual(self.runner.calls[0]["model"], PILOT_MODEL_REF)
        self.assertEqual(self.runner.calls[0]["thinking"], "high")
        self.assertFalse(self.legacy.calls)

    def test_compiler_soup_recommended_amount_commits_exactly_once(self):
        plan = self.fixture.soup_plan()
        self.active = self.state.save_meal_plan(pin_fixture_plan(self.state, plan), created_at=T0)
        self.runner.payload = lambda v: report(named_claim(v, "Black Bean Soup", "as_recommended"))
        self.send("I ate the recommended amount of black bean soup")
        self.send("I ate the recommended amount of black bean soup")
        intake = self.intake()
        self.assertEqual(len(intake), 1)
        self.assertEqual(intake[0].official_servings, Decimal("2"))
        self.assertEqual(intake[0].record.serving.quantity * intake[0].official_servings, Decimal("12"))
        self.assertEqual(scale_nutrients(intake[0].record.nutrients, intake[0].official_servings),
                         scale_nutrients(plan.items[0].food.record.nutrients, Decimal("2")))
        self.assertEqual(len(self.runner.calls), 1)
        self.assertFalse(self.legacy.calls)
        self.assertEqual(self.sender.calls.count((CHAT, "Drink a shake")), 1)

    def test_compiler_soup_visual_creates_unresolved_draft_without_intake(self):
        plan = self.fixture.soup_plan()
        self.active = self.state.save_meal_plan(pin_fixture_plan(self.state, plan), created_at=T0)
        self.runner.payload = lambda v: report(named_claim(
            v, "Black Bean Soup", "visual", value="1", unit="cup",
            text="one cup"))
        self.send("I ate one cup of black bean soup")
        self.send("I ate one cup of black bean soup")
        draft = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.assertEqual(draft.planned_items[0].quantity_status, "unresolved")
        self.assertEqual(draft.planned_items[0].unresolved_reason, "descriptive_visual_not_reversible")
        self.assertFalse(self.intake())
        self.assertEqual(len(self.runner.calls), 1)
        self.assertFalse(self.legacy.calls)
        self.assertNotIn((CHAT, "Drink a shake"), self.sender.calls)

    def test_virtual_biscuit_materializes_revalidates_and_replays_once(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Biscuit", "count", value="1", text="1 biscuit"))
        original = OfficialNutritionCatalog.ensure_personal_biscuit_occurrence
        with patch.object(OfficialNutritionCatalog, "ensure_personal_biscuit_occurrence", autospec=True, side_effect=original) as ensure:
            self.send("I had 1 biscuit")
            self.send("I had 1 biscuit")
            self.assertEqual(ensure.call_count, 1)
        intake = self.intake()
        self.assertEqual([(i.record.name, i.official_servings) for i in intake], [("Biscuit", Decimal("1"))])
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(self.sender.calls.count((CHAT, "Drink a shake")), 1)
        self.assertNotIn("ounce", self.sender.calls[0][1].lower())

    def test_sausage_count_uses_count_authority_without_ounces(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Chicken Breakfast Sausage", "count", value="2", text="2 sausages"))
        self.send("I had 2 sausages")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("2")])
        self.assertNotIn("ounce", self.sender.calls[0][1].lower())
        self.assertFalse(self.legacy.calls)

    def test_descriptive_visual_preserves_unresolved_draft_and_replay(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "visual", value="1", unit="baseball-sized portion", text="1 baseball-sized portion"))
        self.send("I had 1 baseball-sized portion of eggs")
        draft = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.assertEqual(draft.planned_items[0].quantity_status, "unresolved")
        self.assertEqual(draft.planned_items[0].unresolved_reason, "descriptive_visual_not_reversible")
        self.assertFalse(self.intake())
        self.assertEqual(len(self.sender.calls), 1)
        self.send("I had 1 baseball-sized portion of eggs")
        self.assertEqual(self.state.load_meal_report_draft(draft.draft_id), draft)
        self.assertEqual(len(self.runner.calls), 1)

    def test_breakfast_full_production_path_correct_totals_completion_and_shake_replay(self):
        other = semantic_fixture.WholeMessageReportTests("test_breakfast_regression_quantity_ownership_and_bounded_view")
        other.setUp()
        self.addCleanup(other.doCleanups)
        self.fixture = other.fixture
        self.catalog, self.state = self.fixture.catalog, self.fixture.state
        self.active = other.world.active_plan
        self.runner.payload = lambda v: report(
            named_claim(v, "Scrambled Eggs", "as_recommended", text="recommended amount"),
            named_claim(v, "Biscuit", "count", value="1", text="1 biscuit"),
            named_claim(v, "Chicken Breakfast Sausage", "count", additional=True, value="2", text="2 sausages"),
        )
        text = "I ended up have the recommended amount of eggs, 1 biscuit, and 2 sausages"
        self.send(text)
        self.send(text)
        intake = self.intake()
        self.assertEqual({i.record.name: i.official_servings for i in intake}, {
            "Scrambled Eggs": Decimal("2"), "Biscuit": Decimal("1"), "Chicken Breakfast Sausage": Decimal("2")})
        expected = add_nutrients(*(scale_nutrients(i.record.nutrients, i.official_servings) for i in intake))
        self.assertEqual(self.state.load_actual_daily_nutrients(DAY), expected)
        self.assertEqual((expected.calories_kcal, expected.protein_g, expected.carbohydrates_g, expected.fat_g),
                         (Decimal("600"), Decimal("45"), Decimal("24"), Decimal("18")))
        self.assertEqual(self.state.load_meal_plan(self.active.plan_id).status, "applied")
        self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.assertEqual(len(self.runner.calls), 1)
        self.assertFalse(self.legacy.calls)
        self.assertEqual(self.sender.calls.count((CHAT, "Drink a shake")), 1)
        self.assertNotIn("ounce", self.sender.calls[0][1].lower())
        self.assertNotIn("clarification", self.sender.calls[0][1].lower())
        before_target = self.state.load_recommendation_ledger(DAY)
        self.send("I had the shake", guid="shake-confirmation")
        self.send("I had the shake", guid="shake-confirmation")
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(self.state.load_recommendation_ledger(DAY), before_target)
        self.assertEqual(self.state.load_actual_daily_nutrients(DAY), expected)
        self.approve_shake("shake-yes")
        self.assertNotEqual(self.state.load_actual_daily_nutrients(DAY), expected)

    def test_legacy_disabled_and_other_chat_and_missing_allowlist(self):
        for index, config in enumerate((SemanticReportPilotConfig(), SemanticReportPilotConfig(True, "different-chat"),
                       SemanticReportPilotConfig.from_env({PILOT_ENABLED_ENV_VAR: "true"}))):
            with self.subTest(config=config):
                self.save(self.eggs())
                self.config = config
                # Avoid legacy deterministic whole-plan shortcuts; exercise its interpreter.
                self.send("I had the recommended amount of eggs", guid=f"legacy-{index}")
                self.assertEqual(self.state.load_meal_plan(self.active.plan_id).status, "applied")
        self.assertEqual(len(self.legacy.calls), 3)
        self.assertFalse(self.runner.calls)

    def test_nonreport_routing_retains_legacy(self):
        self.save(self.eggs())
        self.legacy.routing = MealReportRoutingSemanticResult(intent="other_or_unclear", explicit_meal_slot=None)
        self.send("Where are the eggs?")
        self.assertEqual(len(self.legacy.calls), 1)
        self.assertFalse(self.runner.calls)

    def test_invalid_proposals_and_model_failures_preserve_state_and_record_replay(self):
        cases = [
            ("unknown food", report(claim("food_999", "eggs", "count", value="1"))),
            ("bad draft", lambda v: report(named_claim(v, "Scrambled Eggs", "as_recommended", target_draft_fact_id="draft_fact_999"))),
            ("wrong plan", lambda v: report(claim(next(c["food_id"] for c in v["candidates"] if c["name"] == "Chicken Breakfast Sausage"), "sausages", "count", value="1", plan_item_id="item_1"))),
            ("unsupported count", lambda v: report(named_claim(v, "Scrambled Eggs", "count", value="1"))),
            ("malformed", {"intent": "meal_report"}),
        ]
        self.save(self.eggs())
        for index, (name, payload) in enumerate(cases):
            with self.subTest(name=name):
                self.runner.payload = payload
                self.send("I had something", guid=f"bad-{index}")
                self.send("I had something", guid=f"bad-{index}")
                self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)
                self.assertFalse(self.intake())
                self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.runner.returncode = 1
        self.send("I had eggs", guid="execution-fail")
        self.send("I had eggs", guid="execution-fail")
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)
        self.assertEqual(len(self.runner.calls), len(cases) + 1)
        self.assertFalse(self.legacy.calls)

    def test_wrong_returned_model_is_fail_closed(self):
        self.save(self.eggs())
        self.runner.model = "gpt-5.6-luna"
        self.send("I had recommended eggs")
        self.assertFalse(self.intake())
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_invariant_failure_remains_operational(self):
        self.save(self.eggs())
        with patch("nutrition_optimizer.meal_report_conversation.validate_report_claims", side_effect=ReportWorldInvariantError("secret details")):
            with self.assertRaises(MealWorkflowMessageError):
                self.send("I had eggs")
        self.assertFalse(self.intake())
        self.assertFalse(self.sender.calls)
        self.assertFalse(self.legacy.calls)
    def test_partial_draft_target_correction_completion_and_replay(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Chicken Breakfast Sausage", "count", value="1"), scope="partial")
        self.send("I had 1 sausage so far", guid="partial")
        first = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.assertEqual(first.unplanned_items[0].official_servings, Decimal("1"))
        self.assertFalse(self.intake())
        self.runner.payload = lambda v: report(named_claim(v, "Chicken Breakfast Sausage", "count", value="2",
            operation="correction", target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"]), scope="partial")
        self.send("Actually 2 sausages", guid="correction")
        revised = self.state.load_meal_report_draft(first.draft_id)
        self.assertEqual(revised.unplanned_items[0].fact_id, first.unplanned_items[0].fact_id)
        self.assertEqual(revised.unplanned_items[0].official_servings, Decimal("2"))
        self.assertEqual(revised.unplanned_items[0].fact_revision, 1)
        self.send("Actually 2 sausages", guid="correction")
        self.assertEqual(self.state.load_meal_report_draft(first.draft_id), revised)
        self.runner.payload = lambda v: report()
        self.send("that's all", guid="complete")
        self.send("that's all", guid="complete")
        self.assertEqual(self.state.load_meal_report_draft(first.draft_id).status, "completed")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("2")])
        self.assertEqual(len(self.runner.calls), 3)
        self.assertFalse(self.legacy.calls)
        self.assertEqual(self.sender.calls.count((CHAT, "Drink a shake")), 1)

    def test_same_as_draft_preserves_authoritative_amount(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "as_recommended"), scope="partial")
        self.send("I had recommended eggs so far", guid="partial")
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "same_as_draft",
            target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"], text="same amount"))
        self.send("Same amount of eggs, that's all", guid="complete")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("2")])
        self.assertNotIn("clarification", self.sender.calls[-2][1])

    def test_quantity_answer_targets_unresolved_fact_and_completes(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "unspecified"))
        self.send("I had eggs", guid="partial")
        first = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "measure", value="4", unit="oz",
            target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"], text="4 oz"))
        self.send("4 oz", guid="quantity-answer")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("1")])
        self.assertEqual(self.state.load_meal_report_draft(first.draft_id).status, "completed")

    def test_reversible_visual_and_fraction_use_frozen_authority(self):
        food = self.fixture.resolved("Baked Sweet Potatoes-Master")
        calibration = calibration_for(food)
        display = calibration.render(Decimal("2")).natural_quantity_text
        item = PlannedMealItem(food, Decimal("2"), display, presentation_binding=freeze_presentation(
            food, Decimal("2"), display, PresentationKind.REVERSIBLE_CALIBRATED, calibration))
        self.save(item)
        self.runner.payload = lambda v: report(named_claim(v, food.record.name, "visual", value="2", unit="sweet potato quarter pieces"))
        self.send("I had 2 sweet potato quarter pieces")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("0.5")])
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "fraction_of_recommended", value="0.5"))
        self.send("I had half the recommended eggs", guid="fraction")
        self.assertEqual(self.intake()[-1].official_servings, Decimal("1"))

    def test_skipped_claim_has_no_quantity_or_intake(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", None, action="skipped"))
        self.send("I skipped eggs")
        self.assertFalse(self.intake())
        self.assertEqual(self.state.load_meal_plan(self.active.plan_id).status, "applied")
        self.assertFalse(self.legacy.calls)

    def test_user_identity_ambiguity_generates_focused_clarification(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(unresolved=[dict(reference_text="sausage", reason="ambiguous_food",
            candidate_ids=[c["food_id"] for c in v["candidates"] if "Sausage" in c["name"]])])
        self.send("I had sausage")
        self.assertIn("Which current menu item", self.sender.calls[-1][1])
        self.assertFalse(self.intake())
        self.assertFalse(self.legacy.calls)

    def test_pending_shake_never_enters_semantic_interpreter_and_draft_has_priority(self):
        self.save(self.eggs())
        self.send("I had recommended eggs", guid="breakfast")
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "unspecified"))
        self.send("I had eggs", guid="draft")
        self.send("I had the shake", guid="shake-with-draft")
        self.assertEqual(len(self.runner.calls), 2)
        self.assertEqual(self.state.load_shake(DAY, "breakfast_shake")["status"], "pending")
        self.assertEqual(self.sender.calls[-1][1], self.state.list_active_meal_report_drafts(CHAT)[0].last_prompt)

    def test_model_failure_preserves_existing_draft(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "unspecified"))
        self.send("I had eggs", guid="draft")
        first = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.runner.returncode = 1
        self.send("I had recommended eggs", guid="fail")
        self.send("I had recommended eggs", guid="fail")
        self.assertEqual(self.state.load_meal_report_draft(first.draft_id), first)
        self.assertFalse(self.intake())
        self.assertEqual(len(self.runner.calls), 2)

    def test_plan_replaced_during_call_rejects_before_biscuit_materialization(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Biscuit", "count", value="1"))
        self.runner.after = lambda: self.save(PlannedMealItem(self.fixture.resolved("Cinnamon Rolls"), Decimal("1"), "1 roll"))
        with patch.object(OfficialNutritionCatalog, "ensure_personal_biscuit_occurrence", side_effect=AssertionError("must not materialize")):
            self.send("I had a biscuit")
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)
        self.assertFalse(self.intake())
        self.assertFalse(self.legacy.calls)

    def competing_draft(self):
        prior = self.state.load_active_meal_report_draft(CHAT, plan_id=self.active.plan_id)
        return self.state.save_meal_report_draft(
            chat_guid=CHAT, persisted_plan=self.active, current_draft=prior,
            planned_items=() if prior is None else prior.planned_items,
            unplanned_items=() if prior is None else prior.unplanned_items,
            clarifications=(DraftClarification("completion_required"),), last_prompt="Finish report?",
            source_event_id="competitor-" + str(0 if prior is None else prior.revision + 1), intent="meal_report",
        )[0]

    def test_new_draft_during_call_cannot_be_bypassed_by_direct_application(self):
        self.save(self.eggs())
        self.runner.after = self.competing_draft
        self.send("I had recommended eggs")
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)
        self.assertFalse(self.intake())
        self.assertEqual(len(self.state.list_active_meal_report_drafts(CHAT)), 1)

    def test_draft_revision_change_during_call_rejects_targeted_result(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "unspecified"))
        self.send("I had eggs", guid="draft")
        first = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "as_recommended",
            target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"]))
        self.runner.after = self.competing_draft
        self.send("Recommended amount", guid="stale-target")
        self.assertEqual(self.state.load_meal_report_draft(first.draft_id).revision, first.revision + 1)
        self.assertFalse(self.intake())
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_write_transaction_rechecks_draft_absence(self):
        self.save(self.eggs())
        original = DurableMealState.apply_reconciled_meal_report
        def race(state, *args, **kwargs):
            self.competing_draft()
            return original(state, *args, **kwargs)
        with patch.object(DurableMealState, "apply_reconciled_meal_report", autospec=True, side_effect=race):
            self.send("I had recommended eggs")
        self.assertFalse(self.intake())
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_write_transaction_rechecks_plan_before_draft_save(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "unspecified"))
        original = DurableMealState.save_meal_report_draft
        def race(state, **kwargs):
            self.save(PlannedMealItem(self.fixture.resolved("Cinnamon Rolls"), Decimal("1"), "1 roll"))
            return original(state, **kwargs)
        with patch.object(DurableMealState, "save_meal_report_draft", autospec=True, side_effect=race):
            self.send("I had eggs")
        self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_write_transaction_rechecks_draft_revision_before_application(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "unspecified"))
        self.send("I had eggs", guid="draft")
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "as_recommended",
            target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"]))
        original = DurableMealState.apply_draft_reconciled_meal_report
        def race(state, *args, **kwargs):
            self.competing_draft()
            return original(state, *args, **kwargs)
        with patch.object(DurableMealState, "apply_draft_reconciled_meal_report", autospec=True, side_effect=race):
            self.send("Recommended amount", guid="race")
        self.assertFalse(self.intake())
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_cross_world_binding_is_fail_closed(self):
        self.save(self.eggs())
        original = self.interpreter.interpret_bound
        def wrong_binding(world, text):
            bound = original(world, text)
            return BoundSemanticReport(replace(world), bound.result)
        with patch.object(self.interpreter, "interpret_bound", side_effect=wrong_binding):
            self.send("I had recommended eggs")
        self.assertFalse(self.intake())
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_failed_confirmation_transport_replay_does_not_reapply(self):
        self.save(self.eggs())
        self.sender.failure = RuntimeError("test send failure")
        with self.assertRaises(MealWorkflowMessageError):
            self.send("I had recommended eggs")
        self.sender.failure = None
        self.send("I had recommended eggs")
        self.assertEqual(len(self.intake()), 1)
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(self.sender.calls.count((CHAT, "Drink a shake")), 1)

    def test_operator_runtime_constructs_pilot_only_with_explicit_valid_configuration(self):
        for enabled in (False, True):
            env = {"NUTRITION_OPTIMIZER_BLUEBUBBLES_CHAT_GUID": CHAT}
            if enabled:
                env.update({PILOT_ENABLED_ENV_VAR: "true", PILOT_CHAT_ENV_VAR: CHAT})
            with patch("nutrition_optimizer.messaging.meal_workflow.OpenClawMealReportInterpreter.ensure_executable_available"), patch("nutrition_optimizer.messaging.meal_workflow.OpenClawFoodSemanticMatcher.ensure_executable_available"):
                runtime = open_production_meal_report_runtime(self.sender, environ=env, catalog_path=self.catalog.path)
            self.assertEqual(runtime.handler._pilot_config.enabled, enabled)
            self.assertEqual(runtime.handler.semantic_interpreter.model, "openai/gpt-6-luna")
            if enabled:
                self.assertEqual(runtime.handler._pilot_interpreter._task.model, PILOT_MODEL_REF)
            else:
                self.assertIsNone(runtime.handler._pilot_interpreter)

    def test_simultaneous_guid_replay_has_one_application_and_materialized_biscuit(self):
        from threading import Barrier, Thread
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Biscuit", "count", value="1"))
        barrier = Barrier(2)
        self.runner.after = lambda: barrier.wait(timeout=10)
        handler = self.handler()
        results = []
        def invoke():
            try:
                results.append(handler.handle(IncomingMessage(
                    message_guid="simultaneous", text="I had 1 biscuit", chat_guid=CHAT,
                    sender_address=None, is_from_me=False,
                )))
            except Exception as exc:
                results.append(exc)
        threads = [Thread(target=invoke), Thread(target=invoke)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(results, [True, True])
        self.assertEqual(len(self.intake()), 1)
        parent = next(o for o in self.catalog.list_current_meal_occurrences(DAY, meal=1)
                      if o.nutrition_record.name == "Biscuits and Gravy")
        derived = self.catalog.find_personal_biscuit_occurrence(parent)
        self.assertIsNotNone(derived)
        self.assertEqual(self.intake()[0].occurrence, derived)
        for table in ("fd_menu_occurrences", "nutrition_snapshots"):
            count = self.catalog._connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE provider = ?", ("personal_derived_estimate",),
            ).fetchone()[0]
            self.assertEqual(count, 1)
        self.assertEqual(self.sender.calls.count((CHAT, "Drink a shake")), 1)
        self.assertFalse(self.legacy.calls)

    def test_unavailable_explicit_slot_does_not_enter_pilot(self):
        self.save(self.eggs())
        self.legacy.routing = MealReportRoutingSemanticResult(intent="report_or_clarification", explicit_meal_slot="lunch")
        self.send("For lunch I had eggs")
        self.assertFalse(self.runner.calls)
        self.assertFalse(self.legacy.calls)
        self.assertFalse(self.intake())
        self.assertIn("lunch", self.sender.calls[-1][1])

    def test_no_active_plan_does_not_enter_pilot(self):
        self.send("I had eggs")
        self.assertFalse(self.runner.calls)
        self.assertFalse(self.legacy.calls)
        self.assertFalse(self.intake())

    def test_invalid_draft_target_relationship_preserves_existing_draft(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Chicken Breakfast Sausage", "count", value="1"), scope="partial")
        self.send("I had 1 sausage so far", guid="draft")
        first = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.runner.payload = lambda v: report(named_claim(v, "Biscuit", "count", value="1",
            operation="correction", target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"]))
        self.send("Actually 1 biscuit", guid="invalid-target")
        self.assertEqual(self.state.load_meal_report_draft(first.draft_id), first)
        self.assertFalse(self.intake())
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_biscuit_materialization_failure_is_operational_and_blocks_persistence(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Biscuit", "count", value="1"))
        with patch.object(OfficialNutritionCatalog, "ensure_personal_biscuit_occurrence", side_effect=RuntimeError("bad derivation")):
            with self.assertRaises(MealWorkflowMessageError):
                self.send("I had 1 biscuit")
        self.assertFalse(self.intake())
        self.assertFalse(self.sender.calls)
        self.assertFalse(self.legacy.calls)

    def test_midnight_expiry_during_call_is_not_a_quantity_question(self):
        self.save(self.eggs())
        self.runner.after = lambda: setattr(self.clock, "_now_provider", lambda: T0 + timedelta(days=1))
        self.send("I had recommended eggs")
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)
        self.assertFalse(self.intake())

    def test_diagnostics_omit_private_content_and_show_stages_and_model(self):
        self.save(self.eggs())
        text = "private meal message"
        with self.assertLogs("nutrition_optimizer.messaging.meal_workflow", level="INFO") as logs:
            self.send(text)
        output = "\n".join(logs.output)
        self.assertIn("selected report=", output)
        self.assertIn("elapsed_ms=", output)
        self.assertIn("accepted=1 unresolved=0 rejected=0", output)
        self.assertIn("outcome=applied", output)
        self.assertIn(PILOT_MODEL_REF, output)
        self.assertNotIn(CHAT, output)
        self.assertNotIn(text, output)
        self.assertNotIn("report_world", output)

    def test_historical_semantic_estimate_cannot_become_same_as_draft_authority(self):
        from nutrition_optimizer.durable_state import DraftPlannedItem
        self.save(self.eggs())
        draft, _ = self.state.save_meal_report_draft(
            chat_guid=CHAT, persisted_plan=self.active, current_draft=None,
            planned_items=(DraftPlannedItem("item_1", "eaten", Decimal("2"), "explicit_semantic_estimate", "eggs"),),
            unplanned_items=(), clarifications=(DraftClarification("completion_required"),),
            last_prompt="Anything else?", source_event_id="historical-estimate", intent="meal_report",
        )
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "same_as_draft",
            target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"]))
        self.send("Same as before, that's all")
        self.assertEqual(self.state.load_meal_report_draft(draft.draft_id), draft)
        self.assertFalse(self.intake())
        self.assertEqual(self.sender.calls[-1][1], PILOT_RETRY_REPLY_TEXT)

    def test_materialized_biscuit_identity_mismatch_never_enters_adapter_or_persistence(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Biscuit", "count", value="1"))
        parent = next(o for o in self.catalog.list_current_meal_occurrences(DAY, meal=1)
                      if o.nutrition_record.name == "Biscuits and Gravy")
        with patch.object(OfficialNutritionCatalog, "ensure_personal_biscuit_occurrence", return_value=parent):
            with self.assertRaises(MealWorkflowMessageError):
                self.send("I had 1 biscuit")
        self.assertFalse(self.intake())
        self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.assertFalse(self.sender.calls)

    def test_skipped_correction_removes_additional_intake_and_preserves_history(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "as_recommended"),
            named_claim(v, "Chicken Breakfast Sausage", "count", value="2"), scope="partial")
        self.send("Recommended eggs and 2 sausages so far", guid="partial")
        draft = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.runner.payload = lambda v: report(named_claim(v, "Chicken Breakfast Sausage", None, action="skipped",
            operation="correction", target_draft_fact_id=next(f["draft_fact_id"] for f in v["pending_draft"]["facts"] if f["fact_kind"] == "additional")))
        self.send("Actually I skipped the sausage. That's all", guid="skip-correction")
        self.assertEqual([(i.record.name, i.official_servings) for i in self.intake()], [("Scrambled Eggs", Decimal("2"))])
        old = self.catalog._connection.execute(
            "SELECT official_servings, superseded_by_source_event_id FROM meal_report_draft_unplanned_item_history WHERE draft_id = ?",
            (draft.draft_id,),
        ).fetchall()
        self.assertEqual([(r[0], r[1]) for r in old], [("2", "skip-correction")])
        self.send("Actually I skipped the sausage. That's all", guid="skip-correction")
        self.assertEqual(len(self.runner.calls), 2)

    def test_dinner_pilot_report_triggers_deterministic_shake(self):
        from tests.test_food_resolution import mapped, menu_day
        self.catalog.synchronize_fd_refresh(mapped(menu_day(DAY, 3, "Dinner", (
            (world_fixture.menu_food(301, "Dinner Chicken"), "Grill"),
        ))), requested_start=DAY, requested_end=DAY, observed_at=T0)
        food = self.fixture.resolved("Dinner Chicken", meal=3)
        self.active = self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY, 3, (
            PlannedMealItem(food, Decimal("2"), "2 chicken portions"),
        ))), created_at=T0)
        self.runner.payload = lambda v: report(named_claim(v, "Dinner Chicken", "as_recommended"))
        self.send("I had recommended chicken")
        self.send("I had recommended chicken")
        self.assertEqual(self.sender.calls.count((CHAT, "Drink a shake")), 1)
        self.assertEqual(self.state.pending_shakes(DAY, CHAT), ("dinner_shake",))
        self.send("Dinner shake done", guid="dinner-shake")
        self.approve_shake("dinner-shake-yes")
        self.assertEqual(self.state.load_shake(DAY, "dinner_shake")["status"], "confirmed")
        self.assertEqual(len(self.runner.calls), 1)

    def test_rollback_legacy_can_complete_existing_pilot_draft(self):
        self.save(self.eggs())
        self.runner.payload = lambda v: report(named_claim(v, "Scrambled Eggs", "as_recommended"), scope="partial")
        self.send("Recommended eggs so far", guid="pilot-draft")
        draft = self.state.list_active_meal_report_drafts(CHAT)[0]
        self.config = SemanticReportPilotConfig()
        with patch.object(self.legacy, "interpret", return_value=semantic(intent="unsupported_or_ambiguous")):
            self.send("that's all", guid="legacy-complete")
        self.assertEqual(len(self.intake()), 1)
        self.assertEqual(self.state.load_meal_report_draft(draft.draft_id).status, "completed")
        self.assertEqual(len(self.runner.calls), 1)

    def test_legacy_resolution_wording_does_not_change_active_food_authority(self):
        eggs = self.eggs()
        alias = replace(eggs.food, original_food_text="my eggs", resolution_method="semantic")
        self.save(replace(eggs, food=alias))
        self.send("I had the recommended amount of eggs")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("2")])
        self.assertFalse(self.legacy.calls)

    def test_same_as_additional_draft_preserves_snapshot_despite_legacy_alias(self):
        from nutrition_optimizer.durable_state import DraftUnplannedItem
        self.save(self.eggs())
        sausage = replace(self.fixture.resolved("Chicken Breakfast Sausage"), original_food_text="sausages", resolution_method="semantic")
        draft, _ = self.state.save_meal_report_draft(
            chat_guid=CHAT, persisted_plan=self.active, current_draft=None,
            planned_items=(), unplanned_items=(DraftUnplannedItem("sausages", "2 sausages", sausage, Decimal("2"), "explicit_deterministic", "high"),),
            clarifications=(DraftClarification("completion_required"),), last_prompt="Anything else?",
            source_event_id="legacy-alias-draft", intent="meal_report",
        )
        self.runner.payload = lambda v: report(named_claim(v, "Chicken Breakfast Sausage", "same_as_draft",
            target_draft_fact_id=v["pending_draft"]["facts"][0]["draft_fact_id"]))
        self.send("Same amount of sausage, that's all")
        self.assertEqual([i.official_servings for i in self.intake()], [Decimal("2")])
        self.assertEqual(self.intake()[0].occurrence, sausage.occurrence)
        self.assertEqual(self.state.load_meal_report_draft(draft.draft_id).status, "completed")
