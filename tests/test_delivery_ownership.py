"""Deterministic ownership interleavings, real SQLite and fake transport only."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import time, timedelta
from decimal import Decimal
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Thread
import unittest
from unittest.mock import patch

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState, MealReportApplicationError, RecommendationDeliveryOwnershipError
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.food_resolution import FoodResolutionRequest, LocalFDFoodResolver
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_recommendation_replacement import MealRecommendationReplacementDelivery
from nutrition_optimizer.meal_user_request import ImmediateMealRequestDelivery
from nutrition_optimizer.messaging import meal_workflow as cli
from nutrition_optimizer.messaging.bluebubbles import BlueBubblesAPIError
from nutrition_optimizer.phelps_service_calendar import PhelpsServiceCalendar, PhelpsServiceWindowDefinition
from nutrition_optimizer.recommendation_scheduler import RecommendationScheduler, ScheduledMealOpportunity
from tests.catalog_plan_fixture import pin_fixture_plan
from tests.test_catalog_generation import GenerationFixture, DAY, NOW, Sender, TARGETS

KINDS = ('scheduled', 'immediate', 'replacement')
CLAIMS = dict(scheduled='claim_scheduled_recommendation_delivery',
              immediate='claim_immediate_meal_request_delivery',
              replacement='claim_replacement_recommendation_delivery')
LOADS = dict(immediate='load_immediate_meal_request_dispatch',
             replacement='load_meal_recommendation_replacement_dispatch')


class OwnershipTests(GenerationFixture, unittest.TestCase):
    def plan(self, index=0, state=None):
        state = state or self.state
        food = LocalFDFoodResolver(state.catalog).resolve(FoodResolutionRequest(
            f'Meal 2 food {index}', DAY, meal=2))
        return pin_fixture_plan(state, MealPlan(DAY, 2, (
            PlannedMealItem(food, Decimal('1'), 'one official serving'),)))

    def prepare(self, kind, state=None):
        state = state or self.state
        if kind == 'scheduled':
            state.save_scheduled_meal_plan(self.plan())
            return state.load_scheduled_recommendation_dispatch(DAY, 2)
        if kind == 'replacement':
            prior = state.save_meal_plan(self.plan(1))
            return self.replace_plan(state, prior, 'replacement')
        return state.save_immediate_meal_request_plan(self.plan(), source_event_id='immediate',
            chat_guid='offline-only', requested_foods=(), whole_meal=True, reply_text='request')

    def replace_plan(self, state, prior, guid):
        return state.save_replacement_meal_plan(prior, self.plan(state=state), source_event_id=guid,
            chat_guid='offline-only', rejected_plan_item_ids=(), whole_meal=True,
            request_kind='meal_request', reply_text='replacement')

    def load(self, kind, dispatch, state=None):
        state = state or self.state
        if kind == 'scheduled':
            return state.load_scheduled_recommendation_dispatch(DAY, 2)
        return getattr(state, LOADS[kind])(dispatch.source_event_id)

    def deliver(self, kind, dispatch, sender, *, state=None, calendar=None, known=None):
        state = state or self.state
        if kind == 'scheduled':
            scheduler = RecommendationScheduler(state,
                clock=NutritionApplicationClock(lambda: self.instant),
                outbound_sender=sender, chat_guid='offline-only',
                **({'service_calendar': calendar} if calendar else {}),
                is_known_delivery_failure=known)
            return scheduler._send_pending_dispatch(ScheduledMealOpportunity(2, time(11, 30), 'lunch'), dispatch)
        cls = ImmediateMealRequestDelivery if kind == 'immediate' else MealRecommendationReplacementDelivery
        return cls(state, sender, is_known_delivery_failure=known).deliver(dispatch)

    def business(self):
        return tuple(self.catalog._connection.iterdump())

    def test_supersession_before_claim_suppresses_every_delivery_path(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                dispatch = self.prepare(kind)
                new = self.state.save_meal_plan(self.plan(2))
                self.assertFalse(getattr(self.state, CLAIMS[kind])(dispatch))
                sender = Sender()
                try:
                    self.instant = NOW
                    self.deliver(kind, dispatch, sender)
                except RuntimeError:
                    pass
                self.assertEqual(sender.calls, [])
                self.assertEqual(self.state.load_meal_plan(dispatch.plan_id).status, 'superseded')
                self.assertEqual(self.state.load_active_meal_plan(DAY, 2).plan_id, new.plan_id)

    def test_claim_blocks_ordinary_and_replacement_supersession_atomically(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                dispatch = self.prepare(kind)
                self.assertTrue(getattr(self.state, CLAIMS[kind])(dispatch))
                before = self.business()
                with self.assertRaises(MealReportApplicationError):
                    self.state.save_meal_plan(self.plan(2))
                self.assertEqual(self.business(), before)
                with self.assertRaises(MealReportApplicationError):
                    self.replace_plan(self.state, dispatch.persisted_plan, 'losing-replacement')
                self.assertEqual(self.business(), before)
                self.assertEqual(self.load(kind, dispatch).status, 'sending')

    def test_inflight_retirement_and_ack_across_closure_preserve_reportability(self):
        calendar = PhelpsServiceCalendar(date_overrides={DAY: (
            PhelpsServiceWindowDefinition('lunch', time(11, 30), time(11, 31), 2),)})
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                self.instant = NOW
                dispatch = self.prepare(kind)
                fixture = self
                class Inflight(Sender):
                    def send_text(self, *args, **kwargs):
                        result = super().send_text(*args, **kwargs)
                        fixture.instant = NOW + timedelta(minutes=2)
                        with OfficialNutritionCatalog(fixture.path) as other:
                            state = DurableMealState(other)
                            self_retired = state.retire_stale_active_meal_plans(calendar,
                                evaluated_at=fixture.instant)
                            fixture.assertNotIn(dispatch.plan_id, self_retired.retired_plan_ids)
                            fixture.assertEqual(state.load_meal_plan(dispatch.plan_id).status, 'active')
                            with fixture.assertRaises(RecommendationDeliveryOwnershipError):
                                state.save_meal_plan(fixture.plan(2))
                        return result
                sender = Inflight()
                self.deliver(kind, dispatch, sender, calendar=calendar)
                self.assertEqual(len(sender.calls), 1)
                current = self.load(kind, dispatch)
                self.assertEqual(current.status, 'delivered')
                self.assertEqual(current.persisted_plan.status, 'active')
                self.assertTrue(self.state.is_active_meal_plan_reportable(current.persisted_plan,
                    calendar, evaluated_at=self.instant))
                self.assertEqual(self.state.retire_stale_active_meal_plans(calendar,
                    evaluated_at=self.instant).retired_plan_ids, ())

    def test_retirement_before_claim_suppresses_every_delivery_path(self):
        from nutrition_optimizer.phelps_service_calendar import DEFAULT_PHELPS_SERVICE_CALENDAR
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                dispatch = self.prepare(kind)
                self.state.retire_stale_active_meal_plans(DEFAULT_PHELPS_SERVICE_CALENDAR,
                    evaluated_at=NOW + timedelta(days=1))
                self.assertFalse(getattr(self.state, CLAIMS[kind])(dispatch))
                self.assertEqual(self.state.load_meal_plan(dispatch.plan_id).status, 'superseded')

    def test_original_cli_interleavings_are_rejected_before_any_cli_action(self):
        for claimed_first in (False, True):
            with self.subTest(claimed_first=claimed_first):
                self.setUp()
                self.instant = NOW
                dispatch = self.prepare('scheduled')
                sender = Sender()
                claim = self.state.claim_scheduled_recommendation_delivery
                codes = []
                def interleave(value):
                    acquired = claim(value) if claimed_first else None
                    with patch.dict('os.environ', {
                            'NUTRITION_OPTIMIZER_BLUEBUBBLES_CHAT_GUID': 'offline-only'}), \
                         patch.object(cli.BlueBubblesClient, 'from_env', return_value=sender), \
                         patch.object(cli, 'load_production_daily_targets', return_value=TARGETS), \
                         patch.object(cli, 'DEFAULT_NUTRITION_APPLICATION_CLOCK', self.clock), \
                         redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        codes.append(cli.main(['send-recommendation', '--service-date', str(DAY),
                            '--meal', '2', '--catalog-path', str(self.path)]))
                    return acquired if claimed_first else claim(value)
                with patch.object(self.state, 'claim_scheduled_recommendation_delivery', side_effect=interleave):
                    self.deliver('scheduled', dispatch, sender)
                self.assertEqual(len(sender.calls), 1)
                self.assertEqual(codes, [1])
                self.assertEqual(self.count('meal_plans'), 1)
                self.assertEqual(self.load('scheduled', dispatch).status, 'delivered')
                self.assertEqual(self.state.load_meal_plan(dispatch.plan_id).status, 'active')

    def test_resend_cli_never_constructs_sender_or_opens_catalog(self):
        with patch.object(cli.BlueBubblesClient, 'from_env', side_effect=AssertionError('sender')), \
             patch.object(cli, 'OfficialNutritionCatalog', side_effect=AssertionError('catalog')), \
             redirect_stderr(StringIO()):
            self.assertEqual(cli.main(['resend-plan', '--plan-id', 'arbitrary']), 1)

    def test_generic_http_error_remains_uncertain_on_all_paths(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                self.instant = NOW
                dispatch = self.prepare(kind)
                class Uncertain(Sender):
                    def send_text(self, *args, **kwargs):
                        super().send_text(*args, **kwargs)
                        raise BlueBubblesAPIError('HTTP 500; acceptance unknown')
                sender = Uncertain()
                for _ in range(2):
                    try:
                        self.deliver(kind, dispatch, sender)
                    except RuntimeError:
                        pass
                self.assertEqual(len(sender.calls), 1)
                self.assertEqual(self.load(kind, dispatch).status, 'sending')
                self.assertEqual(self.state.load_meal_plan(dispatch.plan_id).status, 'active')

    def test_confirmed_nonacceptance_retries_same_message_and_token(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                self.instant = NOW
                dispatch = self.prepare(kind)
                class Rejected(Sender):
                    def send_text(self, *args, **kwargs):
                        result = super().send_text(*args, **kwargs)
                        if len(self.calls) == 1:
                            raise ValueError('fake provider certifies nonacceptance')
                        return result
                sender = Rejected()
                try:
                    self.deliver(kind, dispatch, sender, known=lambda exc: isinstance(exc, ValueError))
                except RuntimeError:
                    pass
                self.assertEqual(self.load(kind, dispatch).status, 'pending_delivery')
                self.deliver(kind, self.load(kind, dispatch), sender, known=lambda exc: isinstance(exc, ValueError))
                self.assertEqual(sender.calls[0], sender.calls[1])
                self.assertEqual(self.load(kind, dispatch).status, 'delivered')

    def test_only_claimant_can_release_ack_or_expire_claimed_work(self):
        releases = dict(scheduled='release_scheduled_recommendation_delivery',
            immediate='release_immediate_meal_request_delivery', replacement='release_replacement_recommendation_delivery')
        acks = dict(scheduled='mark_scheduled_recommendation_delivered',
            immediate='mark_immediate_meal_request_delivered', replacement='mark_replacement_recommendation_delivered')
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                dispatch = self.prepare(kind)
                self.assertTrue(getattr(self.state, CLAIMS[kind])(dispatch))
                with OfficialNutritionCatalog(self.path) as other:
                    loser = DurableMealState(other)
                    before = self.business()
                    for method in (releases[kind], acks[kind]):
                        with self.assertRaises(MealReportApplicationError):
                            getattr(loser, method)(dispatch)
                    if kind == 'scheduled':
                        with self.assertRaises(MealReportApplicationError):
                            loser.expire_scheduled_recommendation_dispatch(dispatch, claimed_not_sent=True)
                    self.assertEqual(self.business(), before)
                getattr(self.state, releases[kind])(dispatch)
                self.assertEqual(self.load(kind, dispatch).status, 'pending_delivery')

    def test_forged_token_and_message_cannot_claim(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                dispatch = self.prepare(kind)
                self.assertFalse(getattr(self.state, CLAIMS[kind])(replace(dispatch, delivery_token='forged')))
                forged = replace(dispatch, persisted_plan=replace(dispatch.persisted_plan, plan=self.plan(2)))
                self.assertFalse(getattr(self.state, CLAIMS[kind])(forged))
                self.assertEqual(self.load(kind, dispatch).status, 'pending_delivery')

    def test_concurrent_cross_table_claims_hold_one_slot_owner(self):
        # Existing schema can contain cross-table pending rows. Force all three
        # adapters to compete, holding the winner before ACK until both losers exit.
        prior = self.state.save_meal_plan(self.plan(1))
        with self.catalog._connection as con:
            con.execute("UPDATE meal_plans SET status='superseded' WHERE plan_id=?", (prior.plan_id,))
        dispatch = self.prepare('scheduled')
        con = self.catalog._connection
        with con:
            con.execute('''INSERT INTO immediate_meal_request_dispatches
                (source_event_id,chat_guid,plan_id,whole_meal,delivery_token,status,created_at)
                VALUES ('cross-immediate','offline-only',?,1,'cross-immediate-token','pending_delivery',?)''',
                (dispatch.plan_id, NOW.isoformat()))
            con.execute('''INSERT INTO meal_recommendation_replacements
                (source_event_id,chat_guid,prior_plan_id,replacement_plan_id,request_kind,
                 whole_meal,delivery_token,status,created_at)
                VALUES ('cross-replacement','offline-only',?,?,'meal_request',1,
                    'cross-replacement-token','pending_delivery',?)''',
                (prior.plan_id, dispatch.plan_id, NOW.isoformat()))
        ready, finished = Barrier(3), Barrier(3)
        results, errors, sends = [], [], []
        def worker(kind):
            try:
                with OfficialNutritionCatalog(self.path) as catalog:
                    state = DurableMealState(catalog)
                    current = (state.load_scheduled_recommendation_dispatch(DAY, 2) if kind == 'scheduled'
                        else getattr(state, LOADS[kind])('cross-'+kind))
                    ready.wait(10)
                    won = getattr(state, CLAIMS[kind])(current)
                    results.append(won)
                    if won:
                        # Actual fake transport call while ownership is retained.
                        sender = Sender()
                        sender.send_text('offline-only', 'frozen', temp_guid=current.delivery_token)
                        sends.extend(sender.calls)
                    finished.wait(10)
            except BaseException as exc:
                errors.append(exc)
        threads = [Thread(target=worker, args=(kind,)) for kind in KINDS]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(15)
        self.assertFalse(errors)
        self.assertTrue(all(not t.is_alive() for t in threads))
        self.assertEqual(sum(results), 1)
        self.assertEqual(len(sends), 1)
        statuses = [self.state.load_scheduled_recommendation_dispatch(DAY, 2).status,
            self.state.load_immediate_meal_request_dispatch('cross-immediate').status,
            self.state.load_meal_recommendation_replacement_dispatch('cross-replacement').status]
        self.assertEqual(statuses.count('sending'), 1)
        self.assertEqual(self.state.load_meal_plan(dispatch.plan_id).status, 'active')
        self.assertEqual(self.count('meal_plan_availability'), 2)

    def test_historical_sending_owner_blocks_new_claim_on_every_path(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.setUp()
                prior = self.state.save_meal_plan(self.plan(1))
                with self.catalog._connection as con:
                    con.execute("UPDATE meal_plans SET status='superseded' WHERE plan_id=?", (prior.plan_id,))
                current = self.prepare(kind)
                # Model a retained inconsistent record from the old writer:
                # its superseded plan must still fence the whole slot.
                table = 'immediate_meal_request_dispatches' if kind == 'scheduled' else 'scheduled_recommendation_dispatches'
                with self.catalog._connection as con:
                    if table.startswith('immediate'):
                        con.execute('''INSERT INTO immediate_meal_request_dispatches
                            (source_event_id,chat_guid,plan_id,whole_meal,delivery_token,status,created_at)
                            VALUES ('historical','offline-only',?,1,'historical-token','sending',?)''',
                            (prior.plan_id, NOW.isoformat()))
                    else:
                        con.execute('''INSERT INTO scheduled_recommendation_dispatches
                            (service_date,meal_context,meal_slot,plan_id,delivery_token,status,created_at)
                            VALUES (?,'fd:2','lunch',?,'historical-token','sending',?)''',
                            (DAY.isoformat(), prior.plan_id, NOW.isoformat()))
                self.assertFalse(getattr(self.state, CLAIMS[kind])(current))
                before = self.business()
                with self.assertRaises(MealReportApplicationError):
                    self.state.save_meal_plan(self.plan(2))
                self.assertEqual(self.business(), before)

    def test_process_crash_boundaries_on_all_three_paths(self):
        script = '''
import json,os,sys
from pathlib import Path
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from tests.test_delivery_ownership import CLAIMS,LOADS
from tests.test_catalog_generation import DAY
kind,path,phase,marker=sys.argv[1:]
with OfficialNutritionCatalog(path) as catalog:
 state=DurableMealState(catalog)
 dispatch=(state.load_scheduled_recommendation_dispatch(DAY,2) if kind=='scheduled'
  else getattr(state,LOADS[kind])(kind))
 if phase=='before_claim':os._exit(79)
 assert getattr(state,CLAIMS[kind])(dispatch)
 if phase=='after_claim':os._exit(79)
 class FakeProvider:
  def send_text(self,chat,message,*,temp_guid):
   Path(marker).write_text(json.dumps({'chat':chat,'message':message,'token':temp_guid}))
 FakeProvider().send_text('offline-only','frozen',temp_guid=dispatch.delivery_token)
 os._exit(79)
'''
        for kind in KINDS:
            for phase in ('before_claim', 'after_claim', 'after_handoff'):
                with self.subTest(kind=kind, phase=phase):
                    self.setUp()
                    self.instant = NOW
                    dispatch = self.prepare(kind)
                    marker = self.path.with_suffix('.handoff')
                    process = subprocess.run([sys.executable, '-B', '-c', script, kind,
                        str(self.path), phase, str(marker)], capture_output=True, text=True,
                        env={**os.environ, 'PYTHONPATH':str(Path('src').resolve())+os.pathsep+str(Path.cwd())}, timeout=20)
                    self.assertEqual(process.returncode, 79, process.stderr)
                    sender = Sender()
                    try:
                        self.deliver(kind, self.load(kind, dispatch), sender)
                    except RuntimeError:
                        pass
                    self.assertEqual(len(sender.calls), int(phase == 'before_claim'))
                    self.assertEqual(marker.exists(), phase == 'after_handoff')
                    if marker.exists():
                        self.assertEqual(json.loads(marker.read_text())['token'], dispatch.delivery_token)
                    current = self.load(kind, dispatch)
                    self.assertEqual(current.status, 'delivered' if phase == 'before_claim' else 'sending')
                    self.assertEqual(current.persisted_plan.status, 'active')

    def test_first_creation_and_replacement_races_leave_no_losing_residue(self):
        self.instant = NOW
        plan = self.plan()
        barrier = Barrier(2)
        outcomes, errors = [], []
        def create(kind):
            try:
                with OfficialNutritionCatalog(self.path) as catalog:
                    state = DurableMealState(catalog)
                    barrier.wait(10)
                    try:
                        if kind == 'scheduled':
                            state.save_scheduled_meal_plan(plan)
                        else:
                            state.save_immediate_meal_request_plan(plan, source_event_id='racing-immediate',
                                chat_guid='offline-only', requested_foods=(), whole_meal=True, reply_text='request')
                        outcomes.append('won')
                    except MealReportApplicationError:
                        outcomes.append('lost')
            except BaseException as exc:
                errors.append(exc)
        threads = [Thread(target=create, args=(kind,)) for kind in ('scheduled','immediate')]
        for thread in threads: thread.start()
        for thread in threads: thread.join(15)
        self.assertFalse(errors)
        self.assertCountEqual(outcomes, ['won','lost'])
        self.assertEqual(self.count('meal_plans'), 1)
        self.assertEqual(self.count('meal_plan_availability'), 1)
        self.assertEqual(self.count('scheduled_recommendation_dispatches')+self.count('immediate_meal_request_dispatches'), 1)
        prior = self.state.load_active_meal_plan(DAY, 2)
        scheduled = self.state.load_scheduled_recommendation_dispatch(DAY, 2)
        first = scheduled or self.state.load_immediate_meal_request_dispatch('racing-immediate')
        sender = Sender()
        self.deliver('scheduled' if scheduled else 'immediate', first, sender)
        self.assertEqual(len(sender.calls), 1)
        outcomes.clear()
        def replacement(guid):
            try:
                with OfficialNutritionCatalog(self.path) as catalog:
                    state = DurableMealState(catalog)
                    barrier.wait(10)
                    try:
                        self.replace_plan(state, prior, guid)
                        outcomes.append('won')
                    except MealReportApplicationError:
                        outcomes.append('lost')
            except BaseException as exc:
                errors.append(exc)
        threads = [Thread(target=replacement,args=(guid,)) for guid in ('replace-one','replace-two')]
        for thread in threads: thread.start()
        for thread in threads: thread.join(15)
        self.assertFalse(errors)
        self.assertCountEqual(outcomes,['won','lost'])
        self.assertEqual(self.count('meal_plans'),2)
        self.assertEqual(self.count('meal_plan_availability'),2)
        self.assertEqual(self.count('meal_recommendation_replacements'),1)
        self.assertEqual(self.state.load_meal_plan(prior.plan_id).status,'superseded')
        replacement_dispatches = [self.state.load_meal_recommendation_replacement_dispatch(guid)
            for guid in ('replace-one','replace-two')]
        winner = next(value for value in replacement_dispatches if value is not None)
        self.deliver('replacement', winner, sender)
        self.assertEqual(len(sender.calls), 2)
        self.assertEqual(self.load('replacement', winner).status, 'delivered')
        self.assertEqual(self.state.load_active_meal_plan(DAY, 2).plan_id, winner.plan_id)

    def test_live_client_cannot_use_the_untracked_library_adapter(self):
        with patch.object(self.orchestrator, 'prepare') as prepare:
            with self.assertRaises(RuntimeError):
                cli.ManualMealRecommendationDelivery(cli.BlueBubblesClient('offline-password'),
                    'offline-only', self.orchestrator, self.state)
            prepare.assert_not_called()

    def test_new_user_request_claims_do_not_cross_service_closure(self):
        calendar = PhelpsServiceCalendar(date_overrides={DAY: (
            PhelpsServiceWindowDefinition('lunch', time(11,30),time(11,31),2),)})
        for kind in ('immediate','replacement'):
            with self.subTest(kind=kind):
                self.setUp()
                dispatch = self.prepare(kind)
                sender = Sender()
                cls = ImmediateMealRequestDelivery if kind=='immediate' else MealRecommendationReplacementDelivery
                delivery = cls(self.state, sender, service_calendar=calendar,
                    clock=NutritionApplicationClock(lambda: NOW+timedelta(minutes=1)))
                with self.assertRaises(RuntimeError):
                    delivery.deliver(dispatch)
                self.assertEqual(sender.calls, [])
                self.assertEqual(self.load(kind,dispatch).status,'pending_delivery')
                self.state.retire_stale_active_meal_plans(calendar,evaluated_at=NOW+timedelta(minutes=1))
                delivery.deliver(dispatch)
                self.assertEqual(sender.calls, [])
                self.assertEqual(self.state.load_meal_plan(dispatch.plan_id).status,'superseded')
