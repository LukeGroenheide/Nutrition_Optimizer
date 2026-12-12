"""Real oneshot composition at deterministic timer/refresh boundaries; no sends."""
from contextlib import redirect_stdout
from datetime import datetime, time, timedelta
from decimal import Decimal
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import nutrition_optimizer.application as application
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.messaging import recommendation_scheduler as production
from nutrition_optimizer.messaging.application import CHAT_GUID_ENV_VAR
from nutrition_optimizer.messaging.bluebubbles import PASSWORD_ENV_VAR
from nutrition_optimizer.phelps_service_calendar import PhelpsServiceCalendar, PhelpsServiceWindowDefinition
from tests.test_catalog_generation import GenerationFixture, DAY, Sender, TARGETS

ZONE = ZoneInfo('America/Detroit')
ENV = {CHAT_GUID_ENV_VAR: 'offline-only', PASSWORD_ENV_VAR: 'fake'}


def at(hour, minute, second=0):
    return datetime.combine(DAY, time(hour, minute, second), tzinfo=ZONE)


class RecoveryTests(GenerationFixture, unittest.TestCase):
    def tick(self, instant, sender, *, cli=False):
        self.instant = instant
        clock = NutritionApplicationClock(lambda: self.instant)
        run = production.run_production_scheduler_once
        with patch.object(production.BlueBubblesClient, 'from_env', return_value=sender), \
             patch.object(production, 'load_production_daily_targets', return_value=TARGETS), \
             patch('nutrition_optimizer.durable_state._utc_now', side_effect=lambda: self.instant):
            if cli:
                with patch.object(production, 'run_production_scheduler_once',
                                  side_effect=lambda **kw: run(environ=ENV, clock=clock, **kw)):
                    output = StringIO()
                    with redirect_stdout(output):
                        code = production.main(['run-scheduler-once', '--catalog-path', str(self.path)])
                    return code, output.getvalue()
            return run(environ=ENV, catalog_path=self.path, clock=clock)

    @staticmethod
    def lunch(result):
        return next(d for d in result.decisions if d.opportunity.meal_id == 2)

    def conflict(self, instant, sender, *, failed=False, advance_to=None):
        render = application.render_meal_recommendation
        def between(*args, **kwargs):
            self.sync(failed=True) if failed else self.sync(calories=500)
            if advance_to is not None:
                self.instant = advance_to
            return render(*args, **kwargs)
        with patch.object(application, 'render_meal_recommendation', side_effect=between):
            result = self.tick(instant, sender)
        self.assertEqual(self.lunch(result).diagnostic_reason, 'catalog_generation_conflict')
        self.assertTrue(result.has_operational_failure)
        self.assertEqual(self.count('meal_plans'), 0)
        self.assertEqual(self.count('scheduled_recommendation_dispatches'), 0)
        self.assertFalse(sender.calls)
        return result

    def short_service(self):
        return patch.object(production, 'DEFAULT_PHELPS_SERVICE_CALENDAR',
            PhelpsServiceCalendar(date_overrides={DAY: (
                PhelpsServiceWindowDefinition('test lunch', time(10, 30), time(11, 31), 2),)}))

    def test_final_tick_failed_observation_then_next_timer_reselects_and_dispatches_once(self):
        sender = Sender()
        self.conflict(at(11, 30), sender, failed=True)
        recovery = self.state.load_scheduled_recovery(DAY, 'lunch')
        self.assertEqual(recovery.status, 'pending')
        self.assertEqual(recovery.retry_until, at(11, 45))
        self.sync(calories=500)
        result = self.tick(at(11, 35), sender)
        self.assertEqual(self.lunch(result).outcome, 'dispatched')
        plan = self.state.load_active_meal_plan(DAY, 2)
        self.assert_agreement(plan, self.catalog.select_current_meal(DAY, 2).generation)
        self.assertTrue(all(i.record.nutrients.calories_kcal >= 500 for i in plan.plan.items))
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'prepared')
        self.assertFalse(result.has_operational_failure)
        for instant in (at(11, 40), at(11, 45), at(12, 0)):
            self.assertEqual(self.lunch(self.tick(instant, sender)).outcome, 'already_delivered')
        self.assertEqual(len(sender.calls), 1)
        self.assertEqual(self.count('meal_plans'), 1)

    def test_changed_snapshot_final_reliable_tick_then_late_timer_recovers(self):
        sender = Sender()
        self.conflict(at(11, 25), sender)
        self.assertEqual(self.lunch(self.tick(at(11, 30, 1), sender)).outcome, 'dispatched')
        self.assertEqual(len(sender.calls), 1)
        plan = self.state.load_active_meal_plan(DAY, 2)
        self.assert_agreement(plan, self.catalog.select_current_meal(DAY, 2).generation)

    def test_recovery_survives_actual_python_process_restart(self):
        sender = Sender()
        self.conflict(at(11, 30), sender)
        script = '''
import json,sys
from unittest.mock import patch
from datetime import datetime
from zoneinfo import ZoneInfo
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.messaging import recommendation_scheduler as p
from nutrition_optimizer.messaging.application import CHAT_GUID_ENV_VAR
from nutrition_optimizer.messaging.bluebubbles import PASSWORD_ENV_VAR
from tests.test_catalog_generation import Sender,TARGETS
sender=Sender(); now=datetime(2026,10,21,11,35,tzinfo=ZoneInfo('America/Detroit'))
with patch.object(p.BlueBubblesClient,'from_env',return_value=sender),patch.object(p,'load_production_daily_targets',return_value=TARGETS):
 r=p.run_production_scheduler_once(environ={CHAT_GUID_ENV_VAR:'offline-only',PASSWORD_ENV_VAR:'fake'},catalog_path=sys.argv[1],clock=NutritionApplicationClock(lambda:now))
print(json.dumps({'sends':len(sender.calls),'lunch':next(d.outcome for d in r.decisions if d.opportunity.meal_id==2),'failure':r.has_operational_failure}))
'''
        result = subprocess.run([sys.executable, '-c', script, str(self.path)],
            env={**os.environ, 'PYTHONPATH': str(Path('src').resolve())+os.pathsep+str(Path.cwd())},
            text=True, capture_output=True, check=True, timeout=30)
        self.assertEqual(json.loads(result.stdout), {'sends': 1, 'lunch': 'dispatched', 'failure': False})
        self.assertEqual(self.lunch(self.tick(at(11, 40), sender)).outcome, 'already_delivered')
        self.assertFalse(sender.calls)
        self.assertEqual(self.count('scheduled_recommendation_dispatches'), 1)

    def test_pending_and_exhausted_failure_remain_actionable_across_rollover(self):
        sender = Sender()
        self.conflict(at(11, 30), sender, failed=True)
        for instant in (at(11, 35), at(11, 45), at(12, 0), at(7, 0)+timedelta(days=1)):
            code, text = self.tick(instant, sender, cli=True)
            self.assertEqual(code, 1)
            self.assertIn('Recovery 2026-10-21 lunch:', text)
            self.assertIn('retry_until=', text)
            self.assertIn('reason=', text)
        recovery = self.state.load_scheduled_recovery(DAY, 'lunch')
        self.assertEqual(recovery.status, 'exhausted')
        self.sync(calories=500)
        self.assertEqual(self.tick(at(12, 5), sender, cli=True)[0], 1)
        self.assertFalse(sender.calls)
        self.assertEqual(self.count('meal_plans'), 0)

    def test_conflict_just_before_closure_does_not_retry_after_closure(self):
        sender = Sender()
        with self.short_service():
            self.conflict(at(11, 30), sender)
            self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').retry_until, at(11, 31))
            code, text = self.tick(at(11, 35), sender, cli=True)
        self.assertEqual(code, 1)
        self.assertIn('exhausted', text)
        self.assertFalse(sender.calls)
        self.assertEqual(self.count('meal_plans'), 0)

    def test_conflict_with_no_remaining_service_window_reports_terminal_failure(self):
        sender = Sender()
        with self.short_service():
            result = self.conflict(at(11, 30), sender, advance_to=at(11, 31))
        self.assertEqual(result.unresolved_recoveries[0].status, 'exhausted')
        self.assertTrue(result.has_operational_failure)
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').retry_until, at(11, 31))

    def test_slow_recovery_preparation_rechecks_service_before_send(self):
        sender = Sender()
        with self.short_service():
            self.conflict(at(11, 30), sender)
            render = application.render_meal_recommendation
            def slow(*args, **kwargs):
                self.instant = at(11, 31)
                return render(*args, **kwargs)
            with patch.object(application, 'render_meal_recommendation', side_effect=slow):
                result = self.tick(at(11, 30, 30), sender)
        self.assertFalse(sender.calls)
        self.assertTrue(result.has_operational_failure)
        self.assertEqual(self.lunch(result).outcome, 'expired')
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'exhausted')
        self.assertEqual(self.count('meal_plan_availability'), 1)

    def test_repeated_conflicts_do_not_extend_recovery_window(self):
        sender = Sender()
        self.conflict(at(11, 30), sender)
        self.conflict(at(11, 35), sender)
        recovery = self.state.load_scheduled_recovery(DAY, 'lunch')
        self.assertEqual(recovery.retry_until, at(11, 45))
        self.assertEqual(recovery.conflict_count, 2)
        self.assertEqual(self.lunch(self.tick(at(11, 40), sender)).outcome, 'dispatched')
        self.assertEqual(len(sender.calls), 1)

    def test_normal_late_start_does_not_get_unearned_recovery_window(self):
        sender = Sender()
        result = self.tick(at(11, 35), sender)
        self.assertEqual(self.lunch(result).outcome, 'too_late')
        self.assertFalse(sender.calls)
        self.assertIsNone(self.state.load_scheduled_recovery(DAY, 'lunch'))

    def test_manual_recommendation_during_recovery_owns_slot_without_second_send(self):
        sender = Sender()
        self.conflict(at(11, 30), sender)
        manual = self.orchestrator.prepare(DAY, 2, TARGETS)
        result = self.tick(at(11, 35), sender)
        self.assertEqual(self.lunch(result).outcome, 'manual_plan_conflict')
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'superseded')
        self.assertEqual(self.count('meal_plans'), 1)
        self.assertFalse(sender.calls)
        self.assertEqual(self.state.load_active_meal_plan(DAY, 2).plan_id, manual.plan_id)

    def test_exhausted_recovery_cannot_reopen_during_normal_schedule(self):
        sender = Sender()
        calendar = PhelpsServiceCalendar(date_overrides={DAY: (
            PhelpsServiceWindowDefinition('first', time(10, 30), time(11, 1), 2),
            PhelpsServiceWindowDefinition('second', time(11, 5), time(14), 2))})
        with patch.object(production, 'DEFAULT_PHELPS_SERVICE_CALENDAR', calendar):
            self.conflict(at(11, 0), sender)
            self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').retry_until, at(11, 1))
            result = self.tick(at(11, 5), sender)
        self.assertEqual(self.lunch(result).diagnostic_reason, 'generation_recovery_exhausted')
        self.assertTrue(result.has_operational_failure)
        self.assertFalse(sender.calls)
        self.assertEqual(self.count('meal_plans'), 0)

    def test_clock_is_rechecked_after_delivery_claim_before_outbound_handoff(self):
        from nutrition_optimizer.durable_state import DurableMealState
        sender = Sender()
        self.conflict(at(11, 30), sender)
        claim = DurableMealState.claim_scheduled_recommendation_delivery
        def delayed_claim(state, dispatch, **kwargs):
            claimed = claim(state, dispatch, **kwargs)
            self.instant = at(11, 45, 1)
            return claimed
        with patch.object(DurableMealState, 'claim_scheduled_recommendation_delivery', delayed_claim):
            result = self.tick(at(11, 44, 59), sender)
        self.assertEqual(self.lunch(result).outcome, 'expired')
        self.assertTrue(result.has_operational_failure)
        self.assertFalse(sender.calls)
        dispatch = self.state.load_scheduled_recommendation_dispatch(DAY, 2)
        self.assertEqual(dispatch.status, 'expired')
        self.assertEqual(dispatch.persisted_plan.status, 'superseded')
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'exhausted')

    def test_successful_inflight_ack_reconciles_concurrent_expiry(self):
        from nutrition_optimizer.durable_state import DurableMealState
        from nutrition_optimizer.fdmealplanner.catalog import OfficialNutritionCatalog
        fixture = self
        class SlowSender(Sender):
            def send_text(self, *args, **kwargs):
                with OfficialNutritionCatalog(fixture.path) as other:
                    other_state = DurableMealState(other)
                    other_state.expire_scheduled_recoveries(at(11, 45, 1))
                    fixture.assertEqual(other_state.load_scheduled_recovery(DAY, 'lunch').status, 'exhausted')
                fixture.instant = at(11, 45, 2)
                return super().send_text(*args, **kwargs)
        sender = SlowSender()
        self.conflict(at(11, 30), sender)
        result = self.tick(at(11, 44, 59), sender)
        self.assertEqual(self.lunch(result).outcome, 'dispatched')
        self.assertFalse(result.has_operational_failure)
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'prepared')
        self.assertEqual(self.state.load_scheduled_recommendation_dispatch(DAY, 2).status, 'delivered')
        self.tick(at(11, 50), sender)
        self.assertEqual(len(sender.calls), 1)

    def test_concurrent_recovery_invocations_have_one_plan_and_delivery(self):
        from threading import Barrier, Thread
        from nutrition_optimizer.fdmealplanner.catalog import OfficialNutritionCatalog
        sender = Sender()
        self.conflict(at(11, 30), sender)
        self.clock = NutritionApplicationClock(lambda: at(11, 35))
        barrier = Barrier(2)
        render = application.render_meal_recommendation
        errors = []
        def synchronized_render(*args, **kwargs):
            barrier.wait(10)
            return render(*args, **kwargs)
        def worker():
            try:
                with OfficialNutritionCatalog(self.path) as catalog:
                    self.scheduler(catalog=catalog, sender=sender).run_once()
            except BaseException as error:
                errors.append(error)
        with patch.object(application, 'render_meal_recommendation', side_effect=synchronized_render):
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
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'prepared')

    def test_actual_second_sqlite_writer_crosses_claim_deadline_without_send(self):
        import sqlite3
        from threading import Event, Thread
        from nutrition_optimizer.durable_state import DurableMealState
        sender = Sender()
        self.conflict(at(11, 30), sender)
        acquired, attempted = Event(), Event()
        errors = []
        connect = sqlite3.connect
        original_claim = DurableMealState.claim_scheduled_recommendation_delivery
        class ObservedConnection(sqlite3.Connection):
            def execute(self, sql, parameters=(), /):
                # Claim arbitration now waits at BEGIN IMMEDIATE, before its
                # owner reads or UPDATE. Observe that actual lock boundary.
                if sql.strip() == 'BEGIN IMMEDIATE':
                    attempted.set()
                return super().execute(sql, parameters)
        def writer():
            try:
                with connect(self.path) as connection:
                    connection.execute('BEGIN IMMEDIATE')
                    acquired.set()
                    if not attempted.wait(5):
                        raise AssertionError('delivery claim not attempted')
                    self.instant = at(11, 45, 1)
            except BaseException as error:
                errors.append(error)
                acquired.set()
        def blocked_claim(state, dispatch, **kwargs):
            worker = Thread(target=writer)
            worker.start()
            self.assertTrue(acquired.wait(5))
            try:
                return original_claim(state, dispatch, **kwargs)
            finally:
                worker.join(10)
                self.assertFalse(worker.is_alive())
        with patch('sqlite3.connect', side_effect=lambda *a, **kw: connect(*a, **dict(kw, factory=ObservedConnection))), \
             patch.object(DurableMealState, 'claim_scheduled_recommendation_delivery', blocked_claim):
            result = self.tick(at(11, 44, 59), sender)
        self.assertFalse(errors)
        self.assertEqual(self.lunch(result).outcome, 'expired')
        self.assertTrue(result.has_operational_failure)
        self.assertFalse(sender.calls)
        self.assertEqual(self.state.load_scheduled_recommendation_dispatch(DAY, 2).status, 'expired')

    def test_recorded_early_deadline_also_bounds_slow_preparation_within_normal_schedule(self):
        sender = Sender()
        calendar = PhelpsServiceCalendar(date_overrides={DAY: (
            PhelpsServiceWindowDefinition('first', time(10, 30), time(11, 1), 2),
            PhelpsServiceWindowDefinition('second', time(11, 5), time(14), 2))})
        with patch.object(production, 'DEFAULT_PHELPS_SERVICE_CALENDAR', calendar):
            self.conflict(at(11, 0), sender)
            render = application.render_meal_recommendation
            def crosses_early_deadline(*args, **kwargs):
                self.instant = at(11, 5)
                return render(*args, **kwargs)
            with patch.object(application, 'render_meal_recommendation', side_effect=crosses_early_deadline):
                result = self.tick(at(11, 0, 30), sender)
        self.assertEqual(self.lunch(result).outcome, 'expired')
        self.assertTrue(result.has_operational_failure)
        self.assertFalse(sender.calls)
        self.assertEqual(self.state.load_scheduled_recovery(DAY, 'lunch').status, 'exhausted')
        self.assertEqual(self.state.load_scheduled_recommendation_dispatch(DAY, 2).status, 'expired')
