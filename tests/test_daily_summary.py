"""Daily totals, Detroit scheduling, durable ownership and real workflow wiring."""
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
import json
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pydantic import ValidationError
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.continuation_contract import ContinuationDecision
from nutrition_optimizer.daily_summary import DailySummaryDispatcher, render_daily_summary, deferred_dinner_shakes, summary_cutoff_reached
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.field_lab import Lab, RecordingSender, local_time
from nutrition_optimizer.nutrition import DailyMinimums
from nutrition_optimizer.recommendation_delivery import RecommendationNotAcceptedError
from tests import test_shake_intake_v14 as shakes
from tests import test_field_lab as lab_tests
from tests.test_food_resolution import component, mapped, menu_day


def daily_decision():
    return dict(intent='information', information_topic='daily_summary', context_id=None,
        proposal_id=None, shake_id=None, information_scope=None, information_plan_item_ids=[],
        information_fact_id=None, candidate_ids=[], completion_state='preserve',
        references=[], resolved_question_ids=[])


class DailySummaryTimeTests(unittest.TestCase):
    def test_2300_detroit_deadline_in_summer_and_winter_utc(self):
        for day, before, cutoff in (
            ('2026-07-03', '2026-07-04T02:59:59+00:00', '2026-07-04T03:00:00+00:00'),
            ('2026-12-03', '2026-12-04T03:59:59+00:00', '2026-12-04T04:00:00+00:00'),
        ):
            with self.subTest(day=day):
                self.assertFalse(summary_cutoff_reached(date.fromisoformat(day), datetime.fromisoformat(before)))
                self.assertTrue(summary_cutoff_reached(date.fromisoformat(day), datetime.fromisoformat(cutoff)))


class DailySummaryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = shakes.ShakeIntakeV14Tests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.state = self.fixture.state
        self.now = local_time(f'{shakes.DAY}T21:29:59')
        self.clock = NutritionApplicationClock(lambda: self.now)
        self.chat = 'field-lab:daily-summary'
        self.outgoing, self.receipts = [], {}
        self.sender = RecordingSender(self.chat, self.clock, self.outgoing, self.receipts)
        self.targets = replace(shakes.TARGETS, minimums=DailyMinimums(Decimal('38')))
        self.dispatcher = self.dispatch()

    def dispatch(self, state=None, sender=None, loader=None):
        return DailySummaryDispatcher(state or self.state, sender or self.sender,
            self.chat, self.clock, loader or (lambda: self.targets))

    def dinner(self):
        plan, _ = self.fixture._applied(3, 'Rice')
        self.assertTrue(self.state.claim_shake_reminder(plan.plan_id, self.chat, claimed_at=self.now))

    def due(self):
        self.now = local_time(f'{shakes.DAY}T21:30:00')
        return self.dispatcher.run_once()

    def test_exact_cutoff_and_restart_are_idempotent(self):
        self.assertEqual(self.dispatcher.run_once(), ())
        self.assertFalse(self.outgoing)
        self.assertEqual(self.due()[0]['outcome'], 'delivered')
        self.assertEqual(len(self.outgoing), 1)
        self.assertIn('Confirmed intake / daily goal', self.outgoing[0]['text'])
        self.assertIn('Unreported meals (intake unknown): breakfast, lunch, dinner.', self.outgoing[0]['text'])
        self.assertEqual(self.dispatcher.run_once(), ())
        with OfficialNutritionCatalog(self.fixture.path) as catalog:
            state = DurableMealState(catalog, clock=self.clock)
            self.assertEqual(self.dispatch(state).run_once(), ())
        self.assertEqual(len(self.outgoing), 1)
        row = self.state._connection().execute('SELECT * FROM daily_summary_dispatches').fetchone()
        self.assertEqual(row['delivery_token'], self.outgoing[0]['temp_guid'])
        self.assertEqual(row['status'], 'delivered')

    def test_wait_survives_restart_then_includes_confirmed_shake(self):
        self.dinner()
        meal_totals = self.state.load_actual_daily_nutrients(shakes.DAY)
        self.assertEqual(self.due()[0]['outcome'], 'waiting_for_dinner_shake')
        self.assertEqual(len(self.outgoing), 1)  # One reminder, no summary yet.
        with OfficialNutritionCatalog(self.fixture.path) as catalog:
            state = DurableMealState(catalog, clock=self.clock)
            dispatcher = self.dispatch(state)
            self.assertEqual(dispatcher.run_once()[0]['outcome'], 'waiting_for_dinner_shake')
            self.now += timedelta(minutes=7)
            state.resolve_shake(shakes.DAY, 'dinner_shake', self.chat, 'confirmed',
                                confirmed=True, resolved_at=self.now)
            self.assertEqual(dispatcher.run_once()[0]['outcome'], 'delivered')
        message = self.outgoing[-1]['text']
        self.assertIn(f'Calories: {meal_totals.calories_kcal + Decimal("580")} / 3000 kcal', message)
        self.assertIn('Fiber (food only): unknown / 38 g minimum', message)
        self.assertNotIn('Unresolved shakes', message)

    def test_food_fiber_remains_known_with_a_confirmed_shake(self):
        rice=component(301,'Rice')
        rice.update(dietaryFiber='38.5',dietaryFiberUOM='g')
        self.fixture.catalog.synchronize_fd_refresh(
            mapped(menu_day(shakes.DAY,3,'Dinner',((rice,'Grill'),))),
            requested_start=shakes.DAY,requested_end=shakes.DAY,observed_at=self.now)
        self.dinner()
        self.state.resolve_shake(shakes.DAY,'dinner_shake',self.chat,'fiber-shake',
            confirmed=True,resolved_at=self.now)
        con=self.state._connection()
        changes=con.total_changes
        # Actual aggregate retains unknown shake fiber; summary alone uses food.
        self.assertIsNone(self.state.load_actual_daily_nutrients(shakes.DAY).dietary_fiber_g)
        message=render_daily_summary(self.state,shakes.DAY,self.targets,chat_guid=self.chat)
        self.assertIn('Fiber (food only): 38.5 / 38 g minimum',message)
        self.assertIn('Calories: 680 / 3000 kcal',message)
        self.assertNotIn('shake fiber unknown',message.lower())
        self.assertEqual(con.total_changes,changes)
        self.assertEqual(self.due()[0]['outcome'],'delivered')
        self.assertEqual(self.outgoing[-1]['text'].split('Fiber (food only): ')[1].splitlines()[0],
            '38.5 / 38 g minimum')

    def test_skip_releases_wait_without_inventing_intake(self):
        self.dinner()
        before = self.state.load_actual_daily_nutrients(shakes.DAY)
        self.due()
        self.state.resolve_shake(shakes.DAY, 'dinner_shake', self.chat, 'skipped',
                                confirmed=False, resolved_at=self.now)
        self.assertEqual(self.dispatcher.run_once()[0]['outcome'], 'delivered')
        self.assertEqual(self.state.load_actual_daily_nutrients(shakes.DAY), before)

    def test_breakfast_shake_does_not_block_and_read_does_not_mutate(self):
        plan, _ = self.fixture._applied(1, 'Eggs')
        self.state.claim_shake_reminder(plan.plan_id, self.chat, claimed_at=self.now)
        con = self.state._connection()
        count = con.total_changes
        text = render_daily_summary(self.state, shakes.DAY, self.targets, chat_guid=self.chat)
        self.assertIn('Unresolved shakes (not included): breakfast.', text)
        self.assertEqual(con.total_changes, count)
        self.assertFalse(con.in_transaction)
        self.assertEqual(self.due()[0]['outcome'], 'delivered')

    def test_known_failure_retries_frozen_snapshot_and_token(self):
        with patch.object(self.sender, 'send_text', side_effect=RecommendationNotAcceptedError):
            self.assertEqual(self.due()[0]['outcome'], 'delivery_failed')
        con = self.state._connection()
        row = dict(con.execute('SELECT * FROM daily_summary_dispatches').fetchone())
        self.fixture._applied(2, 'Chicken')  # Changes after preparation must not change a retry.
        self.now += timedelta(minutes=5)
        self.assertEqual(self.dispatcher.run_once()[0]['outcome'], 'delivered')
        self.assertEqual(self.outgoing[0]['text'], row['message'])
        self.assertEqual(self.outgoing[0]['temp_guid'], row['delivery_token'])

    def test_uncertain_delivery_is_not_retried(self):
        with patch.object(self.sender, 'send_text', side_effect=TimeoutError) as send:
            self.assertEqual(self.due()[0]['outcome'], 'delivery_state_unknown')
            self.assertEqual(self.dispatch().run_once()[0]['outcome'], 'delivery_state_unknown')
        self.assertEqual(send.call_count, 1)

    def test_send_releases_sqlite_lock_and_competing_owner_cannot_send(self):
        original = self.sender.send_text
        def send(*args, **kwargs):
            with OfficialNutritionCatalog(self.fixture.path) as catalog:
                con = catalog._connection
                con.execute('BEGIN IMMEDIATE')
                con.rollback()
                self.assertEqual(self.dispatch(DurableMealState(catalog)).run_once()[0]['outcome'],
                                 'delivery_state_unknown')
            return original(*args, **kwargs)
        with patch.object(self.sender, 'send_text', side_effect=send):
            self.assertEqual(self.due()[0]['outcome'], 'delivered')
        self.assertEqual(len(self.outgoing), 1)

    def test_2300_sends_without_assuming_consumption_or_destroying_late_target(self):
        self.dinner()
        self.due()
        before = self.state.load_actual_daily_nutrients(shakes.DAY)
        self.now = local_time('2026-09-29T02:59:59+00:00')  # Still 22:59 Detroit.
        self.assertEqual(self.dispatcher.run_once()[0]['outcome'], 'waiting_for_dinner_shake')
        self.assertEqual(len(self.outgoing), 1)  # Reminder only until cutoff.
        self.now += timedelta(seconds=1)
        self.assertEqual(self.dispatcher.run_once()[0]['outcome'], 'delivered')
        message = self.outgoing[-1]['text']
        self.assertIn(f'Daily summary for {shakes.DAY}', message)
        self.assertIn('Dinner shake not confirmed by 11:00 PM; excluded from totals.', message)
        self.assertEqual(self.state.load_shake(shakes.DAY, 'dinner_shake')['status'], 'pending')
        self.assertEqual(self.state.load_actual_daily_nutrients(shakes.DAY), before)
        self.state.resolve_shake(shakes.DAY, 'dinner_shake', self.chat, 'late',
                                confirmed=True, resolved_at=self.now)
        self.assertEqual(self.dispatcher.run_once(), ())
        self.assertEqual(len(self.outgoing), 2)  # One reminder and one summary.
        self.assertEqual(self.outgoing[-1]['text'], message)

    def test_2300_wait_and_delivery_survive_process_restart(self):
        self.dinner()
        self.due()
        self.now = local_time('2026-09-28T23:00:00')
        with OfficialNutritionCatalog(self.fixture.path) as catalog:
            state = DurableMealState(catalog, clock=self.clock)
            self.assertEqual(self.dispatch(state).run_once()[0]['outcome'], 'delivered')
        with OfficialNutritionCatalog(self.fixture.path) as catalog:
            self.assertEqual(self.dispatch(DurableMealState(catalog)).run_once(), ())
        self.assertEqual(len(self.outgoing), 2)

    def test_prior_day_shakes_require_summary_context_in_same_chat(self):
        self.dinner()
        tomorrow = shakes.DAY + timedelta(days=1)
        self.assertFalse(deferred_dinner_shakes(self.state, self.chat, tomorrow))
        self.due()
        self.assertEqual(len(deferred_dinner_shakes(self.state, self.chat, tomorrow)), 1)
        self.assertFalse(deferred_dinner_shakes(self.state, 'field-lab:another-chat', tomorrow))
        self.assertFalse(deferred_dinner_shakes(self.state, self.chat, shakes.DAY))
        with self.state._connection() as con:
            con.execute("UPDATE daily_summary_dispatches SET status='delivered'")
        self.assertEqual(len(deferred_dinner_shakes(self.state, self.chat, tomorrow)), 1)

    def test_target_loading_failure_does_not_poison_claim(self):
        self.now = local_time(f'{shakes.DAY}T21:30:00')
        with self.assertRaises(ValueError):
            self.dispatch(loader=lambda: (_ for _ in ()).throw(ValueError('invalid targets'))).run_once()
        row = self.state._connection().execute('SELECT * FROM daily_summary_dispatches').fetchone()
        self.assertEqual(row['status'], 'waiting')
        self.assertIsNone(row['message'])
        self.assertEqual(self.dispatcher.run_once()[0]['outcome'], 'delivered')

    def test_detroit_winter_and_summer_utc_cutoffs(self):
        for day, offset in (('2026-07-03', '-04:00'), ('2026-12-03', '-05:00')):
            with self.subTest(day=day):
                self.now = local_time(day + 'T21:29:59' + offset)
                self.assertFalse(self.dispatcher.run_once())
                self.now += timedelta(seconds=1)
                self.assertEqual(self.dispatcher.run_once()[0]['outcome'], 'delivered')
                self.assertIn(day, self.outgoing[-1]['text'])

    def test_sunday_summary_uses_brunch_schedule(self):
        text = render_daily_summary(self.state, date(2026, 10, 25), self.targets)
        self.assertIn('Unreported meals (intake unknown): brunch, dinner.', text)

    def test_summary_contract_cannot_target_or_change_food_facts(self):
        ContinuationDecision.model_validate(daily_decision())
        for changes in ({'context_id':'meal_1'}, {'completion_state':'complete'},
                        {'proposal_id':'p'}, {'information_scope':'meal'},
                        {'candidate_ids':['food_1']}):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                ContinuationDecision.model_validate(dict(daily_decision(), **changes))


class DailySummaryWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.f = lab_tests.FieldLabTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def summary_response(self, command, **kwargs):
        params = json.loads(command[-1])
        return subprocess.CompletedProcess(command, 0, json.dumps(dict(ok=True,
            toolName='llm-task', source='plugin', output={'details':{'json':daily_decision(),
            'provider':'openai', 'model':params['args']['model'].split('/')[-1]}})), '')

    def shake_response(self, intent, day=None):
        def infer(command, **kwargs):
            params = json.loads(command[-1])
            world = json.loads(params['args']['input'])['conversation_world']
            result = daily_decision()
            shake = next(s for s in world['pending_shakes'] if day is None or s['local_date'] == day.isoformat())
            result.update(intent=intent, information_topic='availability', shake_id=shake['shake_id'])
            return subprocess.CompletedProcess(command, 0, json.dumps(dict(ok=True,
                toolName='llm-task', source='plugin', output={'details':{'json':result,
                'provider':'openai', 'model':params['args']['model'].split('/')[-1]}})), '')
        return infer

    def test_on_demand_summary_without_meal_and_without_intake_mutations(self):
        f = self.f
        before = f.subject.snapshot()['business']
        f.process.side_effect = self.summary_response
        f.send('How are my macros against my goals today?', 'summary-query')
        f.process.side_effect = f.infer
        trace = f.trace()
        self.assertIn('Calories: 0 / 3200 kcal', trace['outgoing'][0]['text'])
        for table in ('accepted_intake_entries', 'meal_report_drafts', 'meal_report_proposals', 'shake_intake'):
            self.assertEqual(trace['after']['business'][table], before[table])
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'], [])

    def test_on_demand_summary_preserves_pending_proposal_and_its_authority(self):
        f = self.f
        f.tick()
        f.send()
        before = f.subject.snapshot()['business']
        f.process.side_effect = self.summary_response
        f.send('Show my daily totals', 'summary-with-proposal')
        f.process.side_effect = f.infer
        after = f.trace()['after']['business']
        for table in ('accepted_intake_entries', 'meal_report_drafts', 'meal_report_proposals', 'shake_intake'):
            self.assertEqual(after[table], before[table])
        self.assertIn('Calories: 0 / 3200 kcal', f.trace()['outgoing'][0]['text'])
        f.send('yes', 'approve-original-proposal')
        self.assertTrue(f.trace()['after']['business']['accepted_intake_entries'])

    def seed_dinner(self):
        f = self.f
        # Seed a real applied dinner, with its authoritative food and reminder.
        # No user or model interaction is being fabricated by this offline fixture.
        with OfficialNutritionCatalog(f.subject.db) as catalog:
            catalog.synchronize_fd_refresh(mapped(menu_day(lab_tests.DAY, 3, 'Dinner',
                ((component(301, 'Dinner rice'), 'Grill'),))),
                requested_start=lab_tests.DAY, requested_end=lab_tests.DAY,
                observed_at=f.subject.clock.now())
            state = DurableMealState(catalog, clock=f.subject.clock)
            applied, _ = shakes.ShakeIntakeV14Tests._applied(
                SimpleNamespace(catalog=catalog, state=state), 3, 'Dinner rice', local_date=lab_tests.DAY)
            state.claim_shake_reminder(applied.plan_id, f.subject.manifest['chat'])
            state.mark_shake_reminder_delivered(applied.plan_id, f.subject.manifest['chat'])

    def test_real_message_pipeline_waits_through_proposal_then_delivers_once(self):
        f = self.f
        self.seed_dinner()
        with redirect_stdout(f.output):
            f.subject.checkpoint('pending-shake')
        f.tick('21:30:00')
        self.assertEqual(len(f.trace()['outgoing']), 1)
        self.assertIn('Did you drink your dinner shake?', f.trace()['outgoing'][0]['text'])
        self.assertEqual(f.trace()['after']['business']['daily_summary_dispatches'][0]['status'], 'waiting')
        f.process.side_effect = self.shake_response('shake_confirmation')
        f.send('I drank the dinner shake', 'shake-report')
        f.process.side_effect = f.infer
        self.assertFalse(any('Daily summary' in e['text'] for e in f.trace()['outgoing']))
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'pending')
        self.assertTrue(any(p['status'] == 'awaiting_confirmation'
                            for p in f.trace()['after']['business']['meal_report_proposals']))
        f.send('no', 'cancel-shake-proposal')
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'pending')
        self.assertFalse(any('Daily summary' in e['text'] for e in f.trace()['outgoing']))
        f.process.side_effect = self.shake_response('shake_confirmation')
        f.send('I had the dinner shake', 'shake-report-again')
        f.process.side_effect = f.infer
        f.subject = Lab(f.run)  # New process-equivalent composition reads disk state.
        f.send('yes', 'shake-approved')
        trace = f.trace()
        self.assertIn('Daily summary', trace['outgoing'][-1]['text'])
        self.assertEqual(trace['after']['business']['shake_intake'][0]['status'], 'confirmed')
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'][0]['status'], 'delivered')
        intake = trace['after']['business']['accepted_intake_entries']
        f.send('yes', 'shake-approved')
        self.assertFalse(any('Daily summary' in e['text'] for e in f.trace()['outgoing']))
        self.assertEqual(f.trace()['model_calls'], 0)
        self.assertEqual(f.trace()['after']['business']['accepted_intake_entries'], intake)
        with redirect_stdout(f.output):
            f.subject.restore('pending-shake')
        f.subject = Lab(f.run)
        self.assertEqual(f.subject.snapshot()['business'].get('daily_summary_dispatches', []), [])
        self.assertEqual(f.subject.snapshot()['business']['shake_intake'][0]['status'], 'pending')
        f.tick('21:30:00')
        f.process.side_effect = self.shake_response('shake_rejection')
        f.send('skip', 'skip-dinner')
        f.process.side_effect = f.infer
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'skipped')
        self.assertIn('Daily summary', f.trace()['outgoing'][-1]['text'])
        self.assertEqual(f.trace()['after']['business']['accepted_intake_entries'], intake)

    def test_done_logs_the_dinner_shake_and_releases_waiting_summary_once(self):
        f = self.f
        self.seed_dinner()
        f.tick('21:30:00')
        f.send('done', 'finish-shake')
        trace = f.trace()
        self.assertEqual(trace['outgoing'][0]['text'], 'Logged your dinner shake.')
        self.assertIn('Daily summary', trace['outgoing'][1]['text'])
        self.assertEqual(trace['model_calls'], 0)
        self.assertEqual(trace['after']['business']['shake_intake'][0]['status'], 'confirmed')
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'][0]['status'], 'delivered')
        self.assertFalse(trace['after']['business']['meal_report_proposals'])
        f.subject = Lab(f.run)
        f.send('done', 'finish-shake')
        replay = f.trace()
        self.assertFalse(any('Daily summary' in event['text'] for event in replay['outgoing']))
        self.assertEqual(replay['after']['business']['shake_intake'], trace['after']['business']['shake_intake'])

    def test_after_midnight_confirmation_uses_original_day_and_leaves_today_independent(self):
        f = self.f
        self.seed_dinner()
        f.tick('21:30:00')
        f.process.side_effect = self.shake_response('shake_confirmation', lab_tests.DAY)
        f.send('I had the dinner shake', 'old-shake-report')
        original = next(p for p in f.trace()['after']['business']['meal_report_proposals']
                        if p['status'] == 'awaiting_confirmation')
        next_day = lab_tests.DAY + timedelta(days=1)
        f.subject.manifest['now'] = f'{next_day}T00:05:00-04:00'
        f.send('yes', 'expired-shake-approval')
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'pending')
        self.assertEqual(f.trace()['after']['business']['daily_summary_dispatches'][0]['status'], 'delivered')
        cutoff = next(e['text'] for e in f.trace()['outgoing'] if e['text'].startswith('Daily summary'))
        self.assertIn('Dinner shake not confirmed by 11:00 PM; excluded from totals.', cutoff)
        # A separate current-day reminder must never consume the previous day's report.
        with OfficialNutritionCatalog(f.subject.db) as catalog:
            con = catalog._connection
            with con:
                con.execute("""INSERT INTO shake_intake
                    (local_date,shake_slot,chat_guid,reminder_claimed_at,status)
                    VALUES (?,'breakfast_shake',?,?,'pending')""",
                    (next_day.isoformat(), f.subject.manifest['chat'], f.subject.clock.now().isoformat()))
        f.subject = Lab(f.run)
        f.process.side_effect = self.shake_response('shake_confirmation', lab_tests.DAY)
        f.send('I had last night’s dinner shake', 'late-shake-report')
        trace = f.trace()
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'][0]['status'], 'delivered')
        proposal = next(p for p in trace['after']['business']['meal_report_proposals']
                        if p['status'] == 'awaiting_confirmation')
        self.assertNotEqual(proposal['proposal_revision_id'], original['proposal_revision_id'])
        self.assertEqual(proposal['local_date'], lab_tests.DAY.isoformat())
        self.assertIn(lab_tests.DAY.isoformat(), trace['outgoing'][0]['text'])
        f.process.side_effect = f.infer
        f.send('yes', 'late-shake-approved')
        trace = f.trace()
        rows = trace['after']['business']['shake_intake']
        self.assertEqual(next(r for r in rows if r['local_date'] == next_day.isoformat())['status'], 'pending')
        self.assertEqual(next(r for r in rows if r['local_date'] == lab_tests.DAY.isoformat())['status'], 'confirmed')
        self.assertFalse(any(e['text'].startswith('Daily summary') for e in trace['outgoing']))
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'][0]['message'], cutoff)
        self.assertIn(f'as of {next_day} 00:05 Detroit', cutoff)
        self.assertEqual(trace['after']['actual_nutrients_with_confirmed_shakes']['calories_kcal'], '0')
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'][0]['status'], 'delivered')

    def test_after_midnight_skip_does_not_postpone_cutoff_or_invent_shake_intake(self):
        f = self.f
        self.seed_dinner()
        f.tick('21:30:00')
        tomorrow = lab_tests.DAY + timedelta(days=1)
        f.subject.manifest['now'] = f'{tomorrow}T00:05:00-04:00'
        f.process.side_effect = self.shake_response('shake_rejection', lab_tests.DAY)
        f.send('Skip last night’s dinner shake', 'late-skip')
        trace = f.trace()
        self.assertEqual(trace['after']['business']['shake_intake'][0]['status'], 'skipped')
        self.assertTrue(trace['outgoing'][0]['text'].startswith(f'Daily summary for {lab_tests.DAY}'))
        self.assertIn('Dinner shake not confirmed by 11:00 PM', trace['outgoing'][0]['text'])
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'][0]['status'], 'delivered')
        self.assertEqual(len(trace['before']['business']['accepted_intake_entries']),
                         len(trace['after']['business']['accepted_intake_entries']))

    def test_late_approval_closes_2300_summary_before_adding_shake(self):
        f = self.f
        self.seed_dinner()
        f.tick('21:30:00')
        f.process.side_effect = self.shake_response('shake_confirmation')
        f.send('I had the dinner shake', 'before-cutoff-shake-report')
        with OfficialNutritionCatalog(f.subject.db) as catalog:
            before = DurableMealState(catalog).load_actual_daily_nutrients(lab_tests.DAY)
        f.process.side_effect = f.infer
        f.subject.manifest['now'] = f'{lab_tests.DAY}T23:00:00-04:00'
        f.send('yes', 'late-same-day-approval')
        trace = f.trace()
        self.assertTrue(trace['outgoing'][0]['text'].startswith('Daily summary'))
        summary = trace['outgoing'][0]['text']
        self.assertIn('Dinner shake not confirmed by 11:00 PM; excluded from totals.', summary)
        self.assertIn(f'Calories: {before.calories_kcal} / 3200 kcal', summary)
        self.assertEqual(trace['after']['business']['shake_intake'][0]['status'], 'confirmed')
        self.assertEqual(trace['after']['business']['daily_summary_dispatches'][0]['message'], summary)
        self.assertEqual(trace['model_calls'], 0)
        self.assertEqual(sum(e['text'].startswith('Daily summary') for e in trace['outgoing']), 1)
        f.subject = Lab(f.run)
        f.tick('23:05:00')
        self.assertFalse(f.trace()['outgoing'])
