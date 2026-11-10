"""Exact recovery authority through SQLite, real scheduler composition and claims."""
from datetime import date, datetime, time, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Thread
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import nutrition_optimizer.application as application
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner.catalog import OfficialNutritionCatalog
from nutrition_optimizer.fdmealplanner.menu_cache import refresh_menu_cache
from nutrition_optimizer.messaging import recommendation_scheduler as production
from nutrition_optimizer.phelps_service_calendar import PhelpsServiceCalendar, PhelpsServiceWindowDefinition
from nutrition_optimizer.recommendation_recovery import recovery_instant_microseconds
from nutrition_optimizer.recommendation_scheduler import RecommendationDispatchSchedule, RecommendationScheduler, ScheduledMealOpportunity
from tests.test_catalog_generation import GenerationFixture, DAY, Menus, OBSERVED, Sender, TARGETS
from tests import test_generation_recovery as recovery_tests
from tests.test_generation_recovery import at


class RecoveryPrecisionTests(GenerationFixture, unittest.TestCase):
    tick = recovery_tests.RecoveryTests.tick
    conflict = recovery_tests.RecoveryTests.conflict
    lunch = staticmethod(recovery_tests.RecoveryTests.lunch)

    def check_boundary(self, delta, *, deadline=None):
        sender = Sender()
        if deadline is None:
            deadline = at(12, 45)
            self.conflict(at(12, 30), sender)
        else:
            with patch.object(RecommendationScheduler, '_recovery_deadline', return_value=deadline):
                self.conflict(at(12, 30), sender)
        result = self.tick(deadline + timedelta(microseconds=delta), sender)
        if delta < 0:
            self.assertEqual(self.lunch(result).outcome, 'dispatched')
            self.assertEqual(len(sender.calls), 1)
            plan = self.state.load_active_meal_plan(DAY, 2)
            self.assert_agreement(plan, self.catalog.select_current_meal(DAY, 2).generation)
            self.assertTrue(all(i.record.nutrients.calories_kcal >= 500 for i in plan.plan.items))
            self.tick(deadline, sender)
            self.assertEqual(len(sender.calls), 1)
        else:
            self.assertFalse(sender.calls)
            self.assertEqual(self.count('meal_plans'), 0)
            self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'exhausted')
            self.assertTrue(result.has_operational_failure)
            code, output = self.tick(deadline + timedelta(days=1), sender, cli=True)
            self.assertEqual(code, 1)
            self.assertIn('exhausted', output)

    def test_actual_scheduler_deadline_minus_one_microsecond_delivers_once(self):
        self.check_boundary(-1)

    def test_actual_scheduler_exact_deadline_is_ineligible(self):
        self.check_boundary(0)

    def test_actual_scheduler_deadline_plus_one_microsecond_is_ineligible(self):
        self.check_boundary(1)

    def test_same_second_minus_one_microsecond_delivers(self):
        self.check_boundary(-1, deadline=at(12, 45).replace(microsecond=500001))

    def test_same_second_exact_deadline_is_ineligible(self):
        self.check_boundary(0, deadline=at(12, 45).replace(microsecond=500001))

    def test_same_second_plus_one_microsecond_is_ineligible(self):
        self.check_boundary(1, deadline=at(12, 45).replace(microsecond=500001))

    def test_fresh_python_process_delivers_one_microsecond_before_deadline(self):
        sender = Sender()
        self.conflict(at(12, 30), sender)
        script = '''
import json,sys
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.messaging import recommendation_scheduler as p
from nutrition_optimizer.messaging.application import CHAT_GUID_ENV_VAR
from nutrition_optimizer.messaging.bluebubbles import PASSWORD_ENV_VAR
from tests.test_catalog_generation import Sender,TARGETS
now=datetime(2026,10,21,12,44,59,999999,tzinfo=ZoneInfo('America/Detroit'))
sender=Sender()
with patch.object(p.BlueBubblesClient,'from_env',return_value=sender),patch.object(p,'load_production_daily_targets',return_value=TARGETS):
 result=p.run_production_scheduler_once(environ={CHAT_GUID_ENV_VAR:'offline-only',PASSWORD_ENV_VAR:'fake'},catalog_path=sys.argv[1],clock=NutritionApplicationClock(lambda:now))
print(json.dumps({'sends':len(sender.calls),'lunch':next(d.outcome for d in result.decisions if d.opportunity.meal_id==2)}))
'''
        result = subprocess.run([sys.executable, '-B', '-c', script, str(self.path)],
            env={**os.environ, 'PYTHONPATH': str(Path('src').resolve())+os.pathsep+str(Path.cwd())},
            text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(json.loads(result.stdout), {'sends': 1, 'lunch': 'dispatched'})
        self.assertEqual(self.lunch(self.tick(at(12, 45), sender)).outcome, 'already_delivered')
        self.assertFalse(sender.calls)

    def test_same_second_deadline_and_offset_record_keep_microseconds(self):
        sender = Sender()
        deadline = at(12, 45).replace(microsecond=500001)
        with patch.object(RecommendationScheduler, '_recovery_deadline', return_value=deadline):
            self.conflict(at(12, 30), sender)
        # Existing v24 text is read exactly, including non-UTC offset records.
        stored = deadline.astimezone(timezone(timedelta(hours=5, minutes=45))).isoformat()
        with self.catalog._connection as connection:
            connection.execute('UPDATE scheduled_recommendation_recoveries SET retry_until=?', (stored,))
        result = self.tick(deadline - timedelta(microseconds=1), sender)
        self.assertEqual(self.lunch(result).outcome, 'dispatched')
        self.assertEqual(len(sender.calls), 1)
        self.assertEqual(self.catalog._connection.execute(
            'SELECT retry_until FROM scheduled_recommendation_recoveries').fetchone()[0], stored)
        self.tick(deadline + timedelta(microseconds=1), sender)
        self.assertEqual(len(sender.calls), 1)

    def check_claim_boundary(self, delta):
        sender = Sender()
        self.conflict(at(12, 30), sender)
        deadline = at(12, 45)
        claim = DurableMealState.claim_scheduled_recommendation_delivery
        def clock_after_claim(state, dispatch, **kwargs):
            claimed = claim(state, dispatch, **kwargs)
            self.instant = deadline + timedelta(microseconds=delta)
            return claimed
        with patch.object(DurableMealState, 'claim_scheduled_recommendation_delivery', clock_after_claim):
            result = self.tick(deadline - timedelta(microseconds=1), sender)
        self.assertEqual(len(sender.calls), int(delta < 0))
        self.assertEqual(self.lunch(result).outcome, 'dispatched' if delta < 0 else 'expired')
        dispatch = self.state.load_scheduled_recommendation_dispatch(DAY, 2)
        self.assertEqual(dispatch.status, 'delivered' if delta < 0 else 'expired')
        self.assertFalse(self.catalog._connection.in_transaction)

    def test_claim_minus_one_microsecond_delivers(self):
        self.check_claim_boundary(-1)

    def test_claim_exact_deadline_expires_without_delivery(self):
        self.check_claim_boundary(0)

    def test_claim_plus_one_microsecond_expires_without_delivery(self):
        self.check_claim_boundary(1)

    def test_service_closure_microsecond_cap(self):
        sender = Sender()
        calendar = PhelpsServiceCalendar(date_overrides={DAY: (
            PhelpsServiceWindowDefinition('short lunch', time(11, 30), time(12, 31), 2),)})
        with patch.object(production, 'DEFAULT_PHELPS_SERVICE_CALENDAR', calendar):
            self.conflict(at(12, 30), sender)
            deadline = self.state.load_scheduled_recovery(DAY, 'lunch').retry_until
            self.assertEqual(deadline, at(12, 31))
            self.assertEqual(self.lunch(self.tick(deadline - timedelta(microseconds=1), sender)).outcome, 'dispatched')
            self.tick(deadline, sender)
        self.assertEqual(len(sender.calls), 1)

    def test_next_meal_microsecond_cap(self):
        sender = Sender()
        schedule = RecommendationDispatchSchedule(date_overrides={DAY: (
            ScheduledMealOpportunity(2, time(11, 30), 'lunch'),
            ScheduledMealOpportunity(3, time(12, 31), 'dinner'))})
        # Production constructs this scheduler; retain its real orchestration.
        init = RecommendationScheduler.__init__
        def with_schedule(scheduler, *args, **kwargs):
            return init(scheduler, *args, **dict(kwargs, schedule=schedule))
        with patch.object(RecommendationScheduler, '__init__', with_schedule):
            self.conflict(at(12, 30), sender)
            deadline = self.state.load_scheduled_recovery(DAY, 'lunch').retry_until
            self.assertEqual(deadline, at(12, 31))
            self.assertEqual(self.lunch(self.tick(deadline - timedelta(microseconds=1), sender)).outcome, 'dispatched')
        self.assertEqual(len(sender.calls), 1)

    def test_detroit_spring_and_fall_transition_days_through_scheduler(self):
        zone = ZoneInfo('America/Detroit')
        for service_day, utc_hour in ((date(2026, 3, 8), 15), (date(2026, 11, 1), 16)):
            with self.subTest(service_day=service_day):
                sender = Sender()
                def sync(calories, sequence):
                    refresh_menu_cache(catalog_path=self.path, start_date=service_day, days=1,
                        client=Menus(calories=calories), observed_at=OBSERVED + timedelta(minutes=sequence))
                sync(300, 10)
                render = application.render_meal_recommendation
                def gap(*args, **kwargs):
                    sync(500, 11)
                    return render(*args, **kwargs)
                with patch.object(application, 'render_meal_recommendation', side_effect=gap):
                    result = self.tick(datetime.combine(service_day, time(11, 30), tzinfo=zone), sender)
                self.assertEqual(self.lunch(result).diagnostic_reason, 'catalog_generation_conflict')
                recovery = self.state.load_scheduled_recovery(service_day, 'brunch')
                deadline = datetime.combine(service_day, time(11, 45), tzinfo=zone)
                self.assertEqual(recovery.retry_until, deadline)
                self.assertEqual(recovery.retry_until.astimezone(timezone.utc).hour, utc_hour)
                self.assertEqual(self.lunch(self.tick(deadline - timedelta(microseconds=1), sender)).outcome, 'dispatched')
                self.tick(deadline, sender)
                self.assertEqual(len(sender.calls), 1)

    def test_repeated_dst_hour_expiry_uses_utc_order(self):
        zone = ZoneInfo('America/Detroit')
        day = date(2026, 11, 1)
        deadline = datetime(2026, 11, 1, 1, 30, tzinfo=zone, fold=1)
        earlier_wall_later = datetime(2026, 11, 1, 1, 45, tzinfo=zone, fold=0)
        self.state.record_generation_conflict(day, 2, 'brunch', failed_at=earlier_wall_later, retry_until=deadline)
        self.state.expire_scheduled_recoveries(earlier_wall_later)
        self.assertEqual(self.state.load_scheduled_recovery(day, 'brunch').status, 'pending')
        before = deadline.astimezone(timezone.utc) - timedelta(microseconds=1)
        self.state.expire_scheduled_recoveries(before)
        self.assertEqual(self.state.load_scheduled_recovery(day, 'brunch').status, 'pending')
        self.state.expire_scheduled_recoveries(deadline)
        self.assertEqual(self.state.load_scheduled_recovery(day, 'brunch').status, 'exhausted')

    def test_concurrent_claims_one_microsecond_before_deadline_deliver_once(self):
        sender = Sender()
        self.conflict(at(12, 30), sender)
        self.orchestrator.prepare_scheduled(DAY, 2, TARGETS, meal_slot='lunch')
        self.clock = NutritionApplicationClock(lambda: at(12, 45) - timedelta(microseconds=1))
        barrier = Barrier(2)
        claim = DurableMealState.claim_scheduled_recommendation_delivery
        errors = []
        def compete(state, dispatch, **kwargs):
            barrier.wait(10)
            return claim(state, dispatch, **kwargs)
        def worker():
            try:
                with OfficialNutritionCatalog(self.path) as catalog:
                    self.scheduler(catalog=catalog, sender=sender).run_once()
            except BaseException as error:
                errors.append(error)
        with patch.object(DurableMealState, 'claim_scheduled_recommendation_delivery', compete):
            threads = [Thread(target=worker) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(15)
        self.assertFalse(errors)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(sender.calls), 1)
        self.assertEqual(self.count('meal_plans'), 1)
        self.assertEqual(self.count('scheduled_recommendation_dispatches'), 1)


class ExactRecoveryInstantTests(unittest.TestCase):
    def test_exact_offsets_and_negative_epoch(self):
        self.assertEqual(recovery_instant_microseconds('1969-12-31T23:59:59.999999Z'), -1)
        values = ('2026-10-22T12:45:00.000001-04:00', '2026-10-22T16:45:00.000001Z',
                  '2026-10-22T22:30:00.000001+05:45')
        self.assertEqual(len({recovery_instant_microseconds(v) for v in values}), 1)
        zone = ZoneInfo('America/Detroit')
        first = datetime(2026, 11, 1, 1, 30, tzinfo=zone, fold=0)
        second = first.replace(fold=1)
        self.assertEqual(recovery_instant_microseconds(second) - recovery_instant_microseconds(first), 3600000000)

    def test_invalid_or_naive_instants_fail_closed(self):
        for value in (None, 1.5, datetime(2026, 10, 22), '2026-10-22T12:45:00', 'invalid'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                recovery_instant_microseconds(value)
