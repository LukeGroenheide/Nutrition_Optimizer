"""Phase 1 approval boundary, real SQLite and existing semantic/authority fixtures."""

from tests.catalog_plan_fixture import pin_fixture_plan
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
import json
import sqlite3
from threading import Barrier
import unittest
from unittest.mock import patch

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState, DraftPlannedItem, MealReportApplicationError
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report import MealPlan
from nutrition_optimizer.meal_report_proposal import (
    ReportConfirmationConfig, MealReportProposalStore, CONFIRMATION_ENABLED_ENV_VAR, CONFIRMATION_CHAT_ENV_VAR,
)
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler, MealWorkflowMessageError
from nutrition_optimizer.messaging.webhook import IncomingMessage
from tests import test_semantic_report_pilot as pilot
from tests import test_missing_catalog_green_beans as history
from tests.test_meal_report_world import CHAT, DAY, T0
from tests.test_whole_message_report import report


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.f = pilot.SemanticReportPilotTests('test_recommended_eggs_use_exact_frozen_amount_without_ounces')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.save(self.f.eggs())
        self.state = self.f.state
        self.store = MealReportProposalStore(self.state)
        self.config = ReportConfirmationConfig(True, CHAT)

    def send(self, text, guid, *, config=None, reply_to_guid=None):
        now=self.f.clock.now()+timedelta(seconds=1)
        self.f.clock=NutritionApplicationClock(lambda:now)
        handler = MessageScopedMealReportMessageHandler(
            self.f.sender, ApplicationMessagingConfig(expected_chat_guid=CHAT), self.f.legacy,
            catalog_path=self.f.catalog.path, clock=self.f.clock,
            pilot_config=self.f.config, pilot_interpreter=self.f.interpreter,
            confirmation_config=config if config is not None else self.config)
        return handler.handle(IncomingMessage(guid, text, None, CHAT, False, sent_at=self.f.clock.now(), reply_to_guid=reply_to_guid))

    def proposal(self):
        return self.store.pending(CHAT)[0]

    def assert_unapplied(self):
        self.assertFalse(self.f.intake())
        self.assertEqual(self.state.load_meal_plan(self.f.active.plan_id).status, 'active')
        self.assertEqual(self.f.catalog._connection.execute('select count(*) from meal_report_applications WHERE application_kind=\'meal\'').fetchone()[0], 0)

    def test_complete_freezes_exact_report_and_yes_has_no_model_call(self):
        self.send('I had the recommended breakfast', 'report')
        proposal = self.proposal()
        self.assert_unapplied()
        self.assertEqual(proposal.delivery_state, 'sent')
        self.assertIn('the recommended portion of Scrambled Eggs', proposal.confirmation_text)
        self.assertEqual(self.f.sender.calls, [(CHAT, proposal.confirmation_text)])
        before = len(self.f.runner.calls)
        with patch.object(self.f.legacy, 'interpret_report_routing', side_effect=AssertionError('no model')):
            self.send('yes', 'yes')
        self.assertEqual(len(self.f.runner.calls), before)
        committed = self.store.load(proposal.proposal_revision_id)
        self.assertEqual(committed.status, 'committed')
        self.assertEqual(committed.payload_json, proposal.payload_json)
        self.assertEqual(committed.confirmation_source_event_id, 'yes')
        self.assertEqual([i.official_servings for i in self.f.intake()], [Decimal('2')])
        self.assertEqual(self.f.sender.calls[-1], (CHAT, 'Drink a shake'))
        self.assertFalse(self.f.catalog._connection.execute('pragma foreign_key_check').fetchall())

    def test_plain_no_cancels_without_intake_or_plan_application(self):
        self.send('report', 'report')
        proposal = self.proposal()
        self.send('no', 'no')
        self.assert_unapplied()
        self.assertEqual(self.store.load(proposal.proposal_revision_id).status, 'cancelled')

    def test_duplicate_and_new_confirmation_guids_never_reapply_or_repeat_shake(self):
        self.send('report', 'report')
        self.send('yes', 'yes')
        for guid in ('yes', 'another-yes'):
            self.send('yes', guid)
        self.assertEqual(len(self.f.intake()), 1)
        self.assertEqual(self.f.catalog._connection.execute('select count(*) from meal_report_applications').fetchone()[0], 1)
        self.assertEqual(sum(message == 'Drink a shake' for _, message in self.f.sender.calls), 1)

    def test_restart_and_gate_disabled_still_confirm_exact_payload(self):
        self.send('report', 'report')
        frozen = self.proposal()
        # Every production handler opens a fresh connection; explicitly reopen the inspector too.
        self.f.catalog.close()
        self.f.catalog = OfficialNutritionCatalog(self.f.fixture.catalog.path)
        self.addCleanup(self.f.catalog.close)
        self.f.state = self.state = DurableMealState(self.f.catalog)
        self.store = MealReportProposalStore(self.state)
        self.send('yes', 'yes', config=ReportConfirmationConfig())
        self.assertEqual(self.store.load(frozen.proposal_revision_id).payload_json, frozen.payload_json)
        self.assertEqual(self.store.load(frozen.proposal_revision_id).status, 'committed')

    def test_gate_disabled_pending_context_blocks_compound_and_direct_legacy_apply(self):
        self.send('report', 'report')
        before = len(self.f.runner.calls)
        self.send('no, brisket was 12 oz', 'compound', config=ReportConfirmationConfig())
        self.assertEqual(len(self.f.runner.calls), before)
        self.assert_unapplied()
        from nutrition_optimizer.meal_report_conversation import _report_from_draft_facts
        fact = DraftPlannedItem('item_1', 'eaten', Decimal('2'), 'planned_quantity', 'fixture')
        complete = _report_from_draft_facts(self.f.active.plan, (fact,), ())
        with self.assertRaises(MealReportApplicationError):
            self.state.apply_reconciled_meal_report(self.f.active, complete, source_event_id='bypass')
        self.assert_unapplied()

    def test_compound_reply_invalidates_old_approval_and_late_delivery_cannot_restore_it(self):
        self.send('report', 'report')
        proposal = self.proposal()
        generation = self.store.mark_delivery(proposal, 'uncertain', self.f.clock.now())
        self.send('no, eggs were half', 'correction')
        self.store.mark_delivery(proposal, 'sent', self.f.clock.now(), generation=generation)
        self.assertFalse(self.proposal().binding_valid)
        self.send('yes', 'after-correction')
        self.assert_unapplied()
        self.send('show report', 'show')
        self.send('yes', 'confirmed-original')
        self.assertEqual(self.f.intake()[0].official_servings, Decimal('2'))

    def test_intake_failure_rolls_back_confirmation_and_all_state(self):
        self.send('report', 'report')
        proposal = self.proposal()
        original = DurableMealState._insert_intake
        def fail(state, *args):
            original(state, *args)
            raise MealReportApplicationError('injected after insert')
        with patch.object(DurableMealState, '_insert_intake', fail):
            with self.assertRaises(MealWorkflowMessageError):
                self.send('yes', 'retryable')
        self.assert_unapplied()
        self.assertEqual(self.store.load(proposal.proposal_revision_id).status, 'awaiting_confirmation')
        self.assertIsNone(self.state.load_meal_report_message_event('retryable'))
        self.send('yes', 'retryable')
        self.assertEqual(len(self.f.intake()), 1)

    def test_same_context_replacement_stales_but_other_meal_does_not(self):
        self.send('report', 'report')
        first = self.proposal()
        self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY, 2, (pilot.PlannedMealItem(self.f.fixture.resolved('Lunch Rice', meal=2), Decimal('1'), '1 rice'),))), created_at=T0)
        self.send('yes', 'yes')
        self.assertEqual(self.store.load(first.proposal_revision_id).status, 'committed')

    def test_delivered_lunch_preserves_late_and_already_frozen_breakfast_confirmation(self):
        from nutrition_optimizer.phelps_service_calendar import DEFAULT_PHELPS_SERVICE_CALENDAR
        from nutrition_optimizer.semantic_continuation import SemanticContinuationConfig
        from tests.test_semantic_continuation import Runner, context, food, turn
        from tests.test_whole_message_report import claim
        for frozen_first in (False, True):
            with self.subTest(frozen_first=frozen_first):
                self.setUp()
                self.f.clock = NutritionApplicationClock(lambda: T0+timedelta(hours=4,minutes=29))
                def breakfast_report(world):
                    selected = context(world, 'breakfast')
                    eggs = food(selected, 'Scrambled Eggs')
                    return turn('new_report', selected, report(claim(eggs['food_id'], 'eggs',
                        'as_recommended', plan_item_id=eggs['active_plan_item_ids'][0])), scope='complete')
                runner = Runner(breakfast_report)
                interpreter = pilot.OpenClawWholeMessageReportInterpreter('/test/openclaw',
                    runner=runner, model_ref=pilot.PILOT_MODEL_REF)
                def send(text, guid):
                    now = self.f.clock.now()+timedelta(seconds=1)
                    self.f.clock = NutritionApplicationClock(lambda: now)
                    handler = MessageScopedMealReportMessageHandler(self.f.sender,
                        ApplicationMessagingConfig(expected_chat_guid=CHAT), self.f.legacy,
                        catalog_path=self.f.catalog.path, clock=self.f.clock,
                        pilot_config=self.f.config, pilot_interpreter=interpreter,
                        confirmation_config=self.config,
                        continuation_config=SemanticContinuationConfig(True, CHAT),
                        service_calendar=DEFAULT_PHELPS_SERVICE_CALENDAR)
                    handler.handle(IncomingMessage(guid,text,None,CHAT,False,sent_at=now))
                raw = self.f.active
                with self.f.catalog._connection as con:
                    con.execute("UPDATE meal_plans SET status='superseded' WHERE plan_id=?", (raw.plan_id,))
                breakfast = self.state.save_scheduled_meal_plan(pin_fixture_plan(self.state, raw.plan), created_at=T0)
                dispatch = self.state.load_scheduled_recommendation_dispatch(DAY, 1)
                self.assertTrue(self.state.claim_scheduled_recommendation_delivery(dispatch))
                self.state.mark_scheduled_recommendation_delivered(dispatch)
                self.f.active = breakfast
                if frozen_first:
                    send('report breakfast', 'breakfast-report')
                    frozen = self.proposal()
                rice = self.f.fixture.resolved('Lunch Rice', meal=2)
                lunch = self.state.save_scheduled_meal_plan(pin_fixture_plan(self.state,
                    MealPlan(DAY, 2, (pilot.PlannedMealItem(rice, Decimal('1'), '1 rice'),))),
                    created_at=T0+timedelta(hours=4,minutes=30))
                lunch_dispatch = self.state.load_scheduled_recommendation_dispatch(DAY, 2)
                self.assertTrue(self.state.claim_scheduled_recommendation_delivery(lunch_dispatch))
                self.state.mark_scheduled_recommendation_delivered(lunch_dispatch)
                self.f.clock = NutritionApplicationClock(lambda: T0+timedelta(hours=4,minutes=31))
                if not frozen_first:
                    send('report breakfast after lunch', 'breakfast-report')
                    frozen = self.proposal()
                self.assertFalse(self.f.intake())
                calls = len(runner.calls)
                send('yes', 'breakfast-confirmation')
                self.assertEqual(len(runner.calls), calls)
                committed = self.store.load(frozen.proposal_revision_id)
                self.assertEqual(committed.status, 'committed')
                self.assertEqual(committed.payload_json, frozen.payload_json)
                self.assertEqual(len(self.f.intake()), 1)
                self.assertEqual(self.f.intake()[0].official_servings, Decimal('2'))
                self.assertEqual(self.state.load_meal_plan(breakfast.plan_id).status, 'applied')
                self.assertEqual(self.state.load_meal_plan(lunch.plan_id).status, 'active')
                self.assertTrue(self.state.is_active_meal_plan_reportable(self.state.load_meal_plan(lunch.plan_id),
                    DEFAULT_PHELPS_SERVICE_CALENDAR, evaluated_at=self.f.clock.now()))

    def test_catalog_observation_refresh_keeps_pinned_authority(self):
        self.send('report', 'report')
        proposal = self.proposal()
        snapshot = self.f.active.plan.items[0].food.nutrition_snapshot_id
        with self.f.catalog._connection:
            self.f.catalog._connection.execute('update fd_menu_occurrences set last_observed_at=?',
                ((T0+timedelta(hours=2)).isoformat(),))
        self.send('yes', 'yes')
        self.assertEqual(self.store.load(proposal.proposal_revision_id).status,'committed')
        self.assertEqual(self.f.intake()[0].occurrence.nutrition_snapshot_id,snapshot)

    def test_multiple_proposals_use_exact_presentation_not_unpresented_other(self):
        self.send('report', 'report')
        rice = self.f.fixture.resolved('Lunch Rice', meal=2)
        plan = self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(pilot.PlannedMealItem(rice,Decimal('1'),'1 rice'),))),created_at=T0)
        fact = DraftPlannedItem('item_1','eaten',Decimal('1'),'planned_quantity','rice')
        self.store.freeze(plan=plan,draft=None,planned=(fact,),additional=(),chat_guid=CHAT,
            source_event_id='lunch',clock=self.f.clock,calendar=None)
        self.send('yes','ambiguous')
        self.assertEqual(len(self.f.intake()),1)
        with self.assertRaises(MealReportApplicationError):
            self.store.respond(chat_guid='wrong-chat',user_text='yes',source_event_id='report',clock=self.f.clock,calendar=None)
        self.assertEqual(len(self.store.pending(CHAT)),1)

    def test_same_context_replacement_rejects_yes(self):
        self.send('report', 'report')
        proposal = self.proposal()
        self.state.save_meal_plan(pin_fixture_plan(self.state, self.f.active.plan), created_at=T0 + timedelta(hours=2))
        self.send('yes', 'stale')
        self.assertFalse(self.f.intake())
        self.assertEqual(self.store.load(proposal.proposal_revision_id).status, 'stale')

    def test_midnight_expires_and_preserves_unapplied_report(self):
        self.send('report', 'report')
        proposal = self.proposal()
        self.f.clock = NutritionApplicationClock(lambda: T0 + timedelta(days=1))
        self.send('yes', 'expired')
        self.assertFalse(self.f.intake())
        self.assertEqual(self.store.load(proposal.proposal_revision_id).status, 'stale')

    def test_fraction_freezes_resolved_quantity_and_renderer_does_not_hide_it(self):
        self.f.runner.payload = lambda v: report(pilot.named_claim(v, 'Scrambled Eggs', 'fraction_of_recommended', value='0.5', text='half'))
        self.send('half the eggs', 'half')
        proposal = self.proposal()
        self.assertEqual(Decimal(proposal.payload['planned'][0]['official_servings']), Decimal('1'))
        self.assertIn('1/2 × the recommended portion of Scrambled Eggs', proposal.confirmation_text)
        self.send('yes', 'yes')
        self.assertEqual(self.f.intake()[0].official_servings, Decimal('1'))

    def test_all_skipped_requires_confirmation_and_then_completes(self):
        self.f.runner.payload = lambda v: report(pilot.named_claim(v, 'Scrambled Eggs', None, action='skipped'))
        self.send('I skipped breakfast', 'skip')
        self.assert_unapplied()
        self.assertIn('Skipped: Scrambled Eggs', self.proposal().confirmation_text)
        self.send('yes', 'yes')
        self.assertFalse(self.f.intake())
        self.assertEqual(self.state.load_meal_plan(self.f.active.plan_id).status, 'applied')
        self.assertIsNotNone(self.state.load_applied_meal_report('yes'))

    def test_payload_is_immutable_and_checksum_corruption_blocks_commit(self):
        self.send('report', 'report')
        proposal = self.proposal()
        con = self.f.catalog._connection
        with self.assertRaises(sqlite3.IntegrityError):
            con.execute("update meal_report_proposals set payload_json='{}'")
        con.rollback()
        con.execute('drop trigger meal_report_proposals_immutable')
        con.execute("update meal_report_proposals set confirmation_text='wrong'")
        con.commit()
        with self.assertRaises(MealWorkflowMessageError):
            self.send('yes', 'corrupt')
        reason=con.execute("select reason_code from meal_report_confirmation_decisions where source_event_id='corrupt'").fetchone()[0]
        self.assertEqual(reason,'proposal_integrity_rejection')
        self.assert_unapplied()

    def test_delivery_failure_is_uncertain_and_requires_representing(self):
        with patch.object(self.f.sender, 'send_text', side_effect=RuntimeError('transport')):
            with self.assertRaises(MealWorkflowMessageError):
                self.send('report', 'report')
        self.assertEqual(self.proposal().delivery_state, 'uncertain')
        self.send('yes', 'early-yes')
        self.assert_unapplied()
        self.send('show report', 'represent')
        self.assertEqual(self.proposal().delivery_state, 'sent')
        self.send('yes', 'yes')
        self.assertEqual(len(self.f.intake()), 1)

    def test_competing_shake_or_clarification_blocks_plain_binding(self):
        self.send('report', 'report')
        with self.f.catalog._connection:
            self.f.catalog._connection.execute('''insert into shake_intake
                (local_date,shake_slot,chat_guid,reminder_claimed_at,status) values(?,?,?,?, 'pending')''',
                (DAY.isoformat(), 'dinner_shake', CHAT, (self.f.clock.now()+timedelta(seconds=1)).isoformat()))
        self.send('yes', 'ambiguous')
        self.assert_unapplied()

    def test_explicit_cancel_recovers_competing_shake_without_weakening_plain_no(self):
        self.send('report','report')
        proposal = self.proposal()
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("""insert into shake_intake
                (local_date,shake_slot,chat_guid,reminder_claimed_at,status) values(?,?,?,?, 'pending')""",
                (DAY.isoformat(),'dinner_shake',CHAT,(self.f.clock.now()+timedelta(seconds=1)).isoformat()))
        self.send('no','ambiguous-no')
        self.assertEqual(self.proposal().status,'awaiting_confirmation')
        self.send('cancel report','cancel')
        self.assertEqual(self.store.load(proposal.proposal_revision_id).status,'cancelled')
        self.assert_unapplied()
        from tests.test_food_resolution import mapped, menu_day
        from tests.test_meal_report_world import menu_food
        from nutrition_optimizer.meal_report import PlannedMealItem
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,3,'Dinner',((menu_food(38000,'Dinner Roll'),'Dinner'),))),requested_start=DAY,requested_end=DAY,observed_at=T0)
        food=self.f.fixture.resolved('Dinner Roll',meal=3)
        origin=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,3,(PlannedMealItem(food,Decimal(1),'1 roll'),))),created_at=T0)
        with self.f.catalog._connection:self.f.catalog._connection.execute("UPDATE meal_plans SET status='applied' WHERE plan_id=?",(origin.plan_id,))
        self.send('dinner shake done','shake')
        self.assertTrue(self.state.pending_shakes(DAY,CHAT))
        self.send('show report','review-shake');self.send('yes','approve-shake')
        self.assertFalse(self.state.pending_shakes(DAY,CHAT))
        self.assert_unapplied()

    def test_concurrent_existing_event_replay_records_successful_presentation(self):
        with patch.object(self.f.sender,'send_text',side_effect=RuntimeError('fixture')):
            with self.assertRaises(MealWorkflowMessageError):
                self.send('report','report')
        with patch.object(MealReportProposalStore,'respond',return_value=None):
            self.send('report','report')
        self.assertEqual(self.proposal().delivery_state,'sent')
        self.send('yes','yes')
        self.assertEqual(len(self.f.intake()),1)

    def test_pilot_concurrent_winner_replay_keeps_proposal_delivery_reference(self):
        fact = DraftPlannedItem('item_1','eaten',Decimal('2'),'planned_quantity','fixture')
        self.f.runner.after = lambda: self.store.freeze(plan=self.f.active,draft=None,planned=(fact,),
            additional=(),chat_guid=CHAT,source_event_id='report',clock=self.f.clock,calendar=None)
        self.send('report','report')
        self.assertEqual(self.proposal().delivery_state,'sent')
        self.send('yes','yes')
        self.assertEqual(len(self.f.intake()),1)

    def test_legacy_chat_without_proposals_does_not_acquire_write_lock(self):
        statements=[]
        self.f.catalog._connection.set_trace_callback(statements.append)
        try:
            self.assertIsNone(self.store.respond(chat_guid=CHAT,user_text='ordinary legacy turn',
                source_event_id='ordinary',clock=self.f.clock,calendar=None))
        finally:
            self.f.catalog._connection.set_trace_callback(None)
        self.assertFalse(any(s.startswith('BEGIN') for s in statements))

    def test_revision_supersedes_without_mutating_prior_payload(self):
        self.send('report', 'report')
        old = self.proposal()
        with self.store.connection:
            self.store.connection.execute('UPDATE meal_report_presentations SET transport_guid=? WHERE proposal_revision_id=?',('old-receipt',old.proposal_revision_id))
        new_fact = DraftPlannedItem('item_1', 'eaten', Decimal('3'), 'explicit_deterministic', 'revision')
        turn = self.store.freeze(plan=self.f.active, draft=None, planned=(new_fact,), additional=(),
            chat_guid=CHAT, source_event_id='revision', clock=self.f.clock, calendar=None, previous=old)
        self.assertEqual(turn.proposal.revision, 1)
        self.assertEqual(turn.proposal.previous_revision_id, old.proposal_revision_id)
        self.assertEqual(self.store.load(old.proposal_revision_id).status, 'superseded')
        self.assertEqual(self.store.load(old.proposal_revision_id).payload_json, old.payload_json)
        self.send('yes', 'not-presented')
        self.assert_unapplied()
        self.send('revision', 'revision')
        self.send('yes', 'old-quoted-revision',reply_to_guid='old-receipt')
        self.assert_unapplied()
        self.send('yes', 'yes')
        self.assertEqual(self.f.intake()[0].official_servings, Decimal('3'))

    def race(self, tokens, guids):
        barrier = Barrier(len(tokens))
        def worker(pair):
            with OfficialNutritionCatalog(self.f.catalog.path) as cat:
                store = MealReportProposalStore(DurableMealState(cat))
                barrier.wait()
                return store.respond(chat_guid=CHAT,user_text=pair[0],source_event_id=pair[1],clock=self.f.clock,calendar=None)
        with ThreadPoolExecutor(max_workers=len(tokens)) as pool:
            return list(pool.map(worker, zip(tokens, guids)))

    def test_simultaneous_different_guids_apply_once(self):
        self.send('report', 'report')
        self.race(['yes','yes'], ['yes-1','yes-2'])
        self.assertEqual(len(self.f.intake()), 1)
        self.assertEqual(self.f.catalog._connection.execute('select count(*) from meal_report_applications').fetchone()[0],1)

    def test_simultaneous_same_guid_replays_once(self):
        self.send('report', 'report')
        turns = self.race(['yes','yes'], ['same','same'])
        self.assertEqual(turns[0].event, turns[1].event)
        self.assertEqual(len(self.f.intake()), 1)

    def test_cancel_confirm_race_has_one_terminal_outcome(self):
        self.send('report', 'report')
        proposal = self.proposal()
        self.race(['yes','no'], ['yes','no'])
        status = self.store.load(proposal.proposal_revision_id).status
        self.assertIn(status, {'committed','cancelled'})
        self.assertEqual(len(self.f.intake()), 1 if status == 'committed' else 0)

    def test_creation_race_owns_context_once(self):
        barrier = Barrier(2)
        fact = DraftPlannedItem('item_1','eaten',Decimal('2'),'planned_quantity','fixture')
        def worker(guid):
            with OfficialNutritionCatalog(self.f.catalog.path) as cat:
                store = MealReportProposalStore(DurableMealState(cat))
                barrier.wait()
                return store.freeze(plan=self.f.active,draft=None,planned=(fact,),additional=(),chat_guid=CHAT,
                    source_event_id=guid,clock=self.f.clock,calendar=None)
        with ThreadPoolExecutor(max_workers=2) as pool:
            turns = list(pool.map(worker, ['one','two']))
        self.assertEqual(turns[0].proposal.proposal_revision_id, turns[1].proposal.proposal_revision_id)
        self.assertEqual(len(self.store.pending(CHAT)), 1)
        self.assert_unapplied()


class HistoricalProposalTests(unittest.TestCase):
    def test_selected_history_preserves_provenance_through_confirmation(self):
        f = history.MissingCatalogTests('test_oct12_preserves_brisket_and_eight_ounces_without_partial_intake')
        f.setUp()
        self.addCleanup(f.doCleanups)
        config = ReportConfirmationConfig(True, history.CHAT)
        def send(text, guid):
            handler = MessageScopedMealReportMessageHandler(
                f.sender,ApplicationMessagingConfig(expected_chat_guid=history.CHAT),f.router,
                catalog_path=f.path,clock=f.clock,pilot_config=pilot.SemanticReportPilotConfig(True,history.CHAT),
                pilot_interpreter=pilot.OpenClawWholeMessageReportInterpreter('/fixture/openclaw',runner=f.runner,model_ref=pilot.PILOT_MODEL_REF),
                confirmation_config=config)
            handler.handle(IncomingMessage(guid,text,None,history.CHAT,False))
        send('Lunch I had 10 oz brisket and 8 oz green beans','initial')
        f.runner.payload = f.selection
        send('Steamed','steamed')
        store = MealReportProposalStore(f.state)
        proposal = store.pending(history.CHAT)[0]
        self.assertFalse(f.state.get_daily_intake(history.DAY))
        self.assertIn('10 oz Smoked Barbecue Beef Brisket',proposal.confirmation_text)
        self.assertIn('Historical nutrition reference: Steamed Green Beans',proposal.confirmation_text)
        self.assertIn('8 oz Steamed Green Beans',proposal.confirmation_text)
        before = len(f.runner.calls)
        send('yes','yes')
        self.assertEqual(len(f.runner.calls),before)
        intake = f.state.get_daily_intake(history.DAY)
        beans = next(i for i in intake if i.record.name=='Steamed Green Beans')
        self.assertEqual(beans.occurrence.nutrition_snapshot_id,11)
        self.assertEqual(beans.service_date,history.DAY)
        self.assertEqual(store.load(proposal.proposal_revision_id).status,'committed')
        self.assertEqual(f.state.load_meal_report_draft(proposal.draft_id).status,'completed')
        self.assertFalse(f.cat._connection.execute('pragma foreign_key_check').fetchall())


class ConfirmationConfigTests(unittest.TestCase):
    def test_exact_chat_gate_and_invalid_configuration(self):
        for env in ({},{CONFIRMATION_ENABLED_ENV_VAR:'true'},
                    {CONFIRMATION_ENABLED_ENV_VAR:'yes',CONFIRMATION_CHAT_ENV_VAR:CHAT},
                    {CONFIRMATION_ENABLED_ENV_VAR:'true',CONFIRMATION_CHAT_ENV_VAR:'*'},
                    {CONFIRMATION_CHAT_ENV_VAR:CHAT}):
            self.assertFalse(ReportConfirmationConfig.from_env(env).enabled)
        cfg=ReportConfirmationConfig.from_env({CONFIRMATION_ENABLED_ENV_VAR:'true',CONFIRMATION_CHAT_ENV_VAR:CHAT})
        self.assertTrue(cfg.accepts(CHAT))
        self.assertFalse(cfg.accepts('other'))


def as_v15(connection):
    """Remove only additive v16 objects from an offline fixture, preserving v15 data."""
    for row in connection.execute("select name from sqlite_master where type='trigger' and name like 'meal_report_proposals_%'").fetchall():
        connection.execute('drop trigger ' + row[0])
    connection.execute('alter table meal_report_message_events drop column proposal_revision_id')
    connection.execute('alter table meal_report_message_events drop column proposal_outcome')
    connection.execute('drop table meal_report_proposals')
    for name in ('meal_report_continuation_events','meal_report_continuation_admissions','meal_plan_availability'):
        connection.execute('DROP TABLE '+name)
    connection.execute('ALTER TABLE meal_report_drafts DROP COLUMN report_scope')
    connection.execute('pragma user_version=15')
    connection.commit()


class ProposalMigrationTests(unittest.TestCase):
    def setUp(self):
        self.f = pilot.SemanticReportPilotTests('test_recommended_eggs_use_exact_frozen_amount_without_ounces')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.save(self.f.eggs())
        self.f.send('recommended eggs','old-application')
        as_v15(self.f.catalog._connection)
        self.path=self.f.catalog.path
        self.rows={table: [tuple(row) for row in self.f.catalog._connection.execute('select * from '+table)]
            for table in ('nutrition_snapshots','fd_menu_occurrences','meal_plans','meal_plan_items',
                          'accepted_intake_entries','meal_report_applications','meal_report_message_events','shake_intake')}

    def test_v15_migration_preserves_rows_and_relationships(self):
        with OfficialNutritionCatalog(self.path) as cat:
            con=cat._connection
            self.assertEqual(con.execute('pragma user_version').fetchone()[0],24)
            self.assertEqual(con.execute('pragma integrity_check').fetchone()[0],'ok')
            self.assertFalse(con.execute('pragma foreign_key_check').fetchall())
            self.assertEqual(con.execute('pragma foreign_keys').fetchone()[0],1)
            for table,old in self.rows.items():
                current=[tuple(row) for row in con.execute('select * from '+table)]
                self.assertEqual([row[:len(old[0])] for row in current] if old else current,old)
            self.assertEqual(con.execute('select count(*) from meal_report_proposals').fetchone()[0],0)

    def test_failure_rolls_back_tables_columns_triggers_and_version(self):
        from nutrition_optimizer.meal_report_proposal_schema import PROPOSAL_SCHEMA_STATEMENTS
        from nutrition_optimizer.fdmealplanner.catalog import NutritionCatalogError
        with patch('nutrition_optimizer.meal_report_proposal_schema.PROPOSAL_SCHEMA_STATEMENTS',
                   PROPOSAL_SCHEMA_STATEMENTS+('invalid migration statement',)):
            with self.assertRaises(NutritionCatalogError):
                OfficialNutritionCatalog(self.path)
        con=sqlite3.connect(self.path)
        self.addCleanup(con.close)
        self.assertEqual(con.execute('pragma user_version').fetchone()[0],15)
        self.assertFalse(con.execute("select name from sqlite_master where name like 'meal_report_proposals%'").fetchall())
        self.assertNotIn('proposal_revision_id',{r[1] for r in con.execute('pragma table_info(meal_report_message_events)')})
        self.assertEqual(con.execute('pragma integrity_check').fetchone()[0],'ok')
        self.assertFalse(con.execute('pragma foreign_key_check').fetchall())
        for table,old in self.rows.items():
            self.assertEqual(con.execute('select * from '+table).fetchall(),old)
