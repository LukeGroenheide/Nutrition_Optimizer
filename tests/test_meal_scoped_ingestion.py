"""Scope isolation and authority regressions; entirely offline fixtures."""

from tests.catalog_plan_fixture import pin_fixture_plan
import copy
from contextlib import redirect_stdout
from io import StringIO
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from nutrition_optimizer.fdmealplanner.catalog import OfficialNutritionCatalog, NutritionCatalogError
from nutrition_optimizer.fdmealplanner.client import FDMealPlannerClient, FDMealPlannerHTTPError, FDMealPlannerError, FDMealPlannerProtocolError
from nutrition_optimizer.fdmealplanner.models import FDMealsPayload
from nutrition_optimizer.fdmealplanner.menu_cache import refresh_menu_cache, menu_coverage_status
from nutrition_optimizer.fdmealplanner.refresh import refresh_phelps_catalog
from nutrition_optimizer.meal_optimizer import LocalMealOptimizer
from nutrition_optimizer.nutrition import DailyTargets, DailyLedger
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.meal_availability import freeze_plan_availability
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.food_resolution import LocalFDFoodResolver, FoodResolutionRequest
from tests.test_menu_cache_maintenance import FakeRollingFDClient
from tests.test_fdmealplanner import initial_payload, FakeResponse
DAY = date(2026, 10, 19)
AT = datetime(2026, 10, 19, 10, tzinfo=timezone.utc)
TARGETS = DailyTargets(Decimal(2400), Decimal(150), Decimal(250), Decimal(80))

def rows(path):
    with sqlite3.connect(path) as c:
        return {t: sorted(c.execute('select * from "' + t + '"').fetchall(), key=repr) for t, in c.execute("select name from sqlite_master where type='table'")}

class ScopeTests(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'scope.sqlite3'

    def refresh(self, client=None, at=AT, day=DAY, days=7):
        return refresh_menu_cache(catalog_path=self.path, start_date=day, days=days, client=client or FakeRollingFDClient(), observed_at=at)

    def no_meal(self, meal):
        return FakeRollingFDClient(omitted={(DAY + timedelta(days=i), meal) for i in range(7)})

    def test_october_week_missing_breakfast_independent_lunch_dinner(self):
        report = self.refresh(self.no_meal(1))
        self.assertFalse(report.refresh.validated_complete_snapshot)
        with OfficialNutritionCatalog(self.path, read_only=True) as c:
            optimizer = LocalMealOptimizer(c)
            for i in range(7):
                day = DAY + timedelta(days=i)
                self.assertEqual(c.meal_coverage(day, 1).state, 'unpublished')
                self.assertFalse(c.list_current_meal_occurrences(day, 1))
                for meal in (2, 3):
                    self.assertEqual(c.meal_coverage(day, meal).state, 'published')
                    self.assertTrue(optimizer.optimize_meal(day, meal, TARGETS, DailyLedger()).is_recommendation)
                self.assertEqual(optimizer.optimize_meal(day, 1, TARGETS, DailyLedger()).diagnostics.outcome, 'empty_menu')

    def test_breakfast_published_missing_dinner(self):
        self.refresh(self.no_meal(3))
        with OfficialNutritionCatalog(self.path) as c:
            self.assertTrue(c.list_current_meal_occurrences(DAY, 1))
            self.assertFalse(c.list_current_meal_occurrences(DAY, 3))

    def test_complete_week(self):
        report = self.refresh()
        self.assertTrue(report.refresh.validated_complete_snapshot)
        self.assertFalse(report.coverage.missing_expected)

    def test_refresh_cli_reports_degradation_after_committing_valid_meals(self):
        from nutrition_optimizer.fdmealplanner.menu_cache import main

        output = StringIO()
        with patch('nutrition_optimizer.fdmealplanner.refresh.FDMealPlannerClient', return_value=self.no_meal(1)), redirect_stdout(output):
            status = main(['refresh-menu-cache', '--catalog-path', str(self.path),
                           '--start-date', str(DAY), '--days', '7'])
        self.assertEqual(status, 2)
        self.assertIn('publication=unpublished', output.getvalue())
        with OfficialNutritionCatalog(self.path, read_only=True) as catalog:
            self.assertTrue(catalog.list_current_meal_occurrences(DAY, 2))
            self.assertTrue(catalog.list_current_meal_occurrences(DAY, 3))
            self.assertFalse(catalog.list_current_meal_occurrences(DAY, 1))

    # Retained legacy-state/transport regression; new meal-resolution policy is tested separately.
    @patch('nutrition_optimizer.earlier_meals.require_resolved',new=lambda *args: None)
    def test_scheduler_uses_each_meal_scope_with_only_a_fake_transport(self):
        from nutrition_optimizer.application import MealRecommendationOrchestrator
        from nutrition_optimizer.recommendation_scheduler import RecommendationScheduler
        from tests.test_recommendation_scheduler import FakeSender, local_instant

        self.refresh(self.no_meal(1))
        sender = FakeSender()
        with OfficialNutritionCatalog(self.path) as catalog:
            for meal, hour, minute in ((1, 7, 30), (2, 11, 30), (3, 17, 0)):
                instant = local_instant(DAY, hour, minute)
                clock = NutritionApplicationClock(lambda: instant.astimezone(timezone.utc))
                scheduler = RecommendationScheduler(
                    DurableMealState(catalog), clock=clock,
                    recommendation_preparer=MealRecommendationOrchestrator(catalog, clock=clock),
                    target_loader=lambda: TARGETS, outbound_sender=sender, chat_guid='offline-fixture',
                )
                result = next(d for d in scheduler.run_once().decisions if d.opportunity.meal_id == meal)
                self.assertEqual(result.outcome, 'unavailable' if meal == 1 else 'dispatched')
                if meal == 1:
                    self.assertEqual(result.diagnostic_reason, 'menu_coverage_missing')
                    self.assertFalse(sender.calls)
            self.assertEqual(len(sender.calls), 2)

    def test_malformed_recipe_isolates_only_affected_daily_meal(self):
        self.refresh(FakeRollingFDClient(malformed={(DAY, 2)}))
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(c.meal_coverage(DAY, 2).state, 'failed')
            self.assertFalse(c.list_current_meal_occurrences(DAY, 2))
            self.assertTrue(c.list_current_meal_occurrences(DAY, 1))
            self.assertTrue(c.list_current_meal_occurrences(DAY, 3))
            self.assertTrue(c.list_current_meal_occurrences(DAY + timedelta(days=1), 2))

    def test_pagination_failure_rejects_entire_response_meal(self):
        base = FakeRollingFDClient()

        class Partial:

            def fetch_phelps_month(self, **kw):
                p = base.fetch_phelps_month(**kw)
                if kw['meal_period_id'] == 2:
                    p.payload['paging']['hasNextPage'] = True
                return p
        self.refresh(Partial())
        with OfficialNutritionCatalog(self.path) as c:
            for i in range(7):
                self.assertFalse(c.list_current_meal_occurrences(DAY + timedelta(days=i), 2))
            self.assertTrue(c.list_current_meal_occurrences(DAY, 3))

    def test_wrong_total_count_rejected(self):
        base = FakeRollingFDClient()

        class Partial:

            def fetch_phelps_month(self, **kw):
                p = base.fetch_phelps_month(**kw)
                p.payload['paging']['totalCount'] += 1
                return p
        self.refresh(Partial())
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(c.snapshot_count, 0)

    def test_global_failure_records_errors_not_empty_publications(self):

        class Down:

            def fetch_phelps_month(self, **kw):
                raise FDMealPlannerHTTPError(503, 'https://fixture.invalid', phase='bootstrap')
        report = self.refresh(Down())
        self.assertTrue(all((s.state == 'failed' for s in report.refresh.meal_scopes)))
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(c.snapshot_count, 0)
            self.assertFalse(c.list_current_meal_occurrences(DAY))

    def test_stale_cache_retained_but_not_recommended(self):
        self.refresh()
        with OfficialNutritionCatalog(self.path) as c:
            old = c.list_current_meal_occurrences(DAY, 1)[0]
        self.refresh(self.no_meal(1), at=AT + timedelta(hours=1))
        with OfficialNutritionCatalog(self.path) as c:
            self.assertTrue(c.meal_coverage(DAY, 1).stale)
            self.assertEqual(c.get_occurrence_by_id(old.occurrence_id), old)
            self.assertFalse(c.list_current_meal_occurrences(DAY, 1))
        status = menu_coverage_status(catalog_path=self.path, start_date=DAY, days=1)
        self.assertEqual(status.items[0].coverage, 'stale')
        self.assertEqual(status.items[0].publication_state, 'unpublished')

    def test_repeated_refresh_membership_idempotent(self):
        self.refresh(self.no_meal(1))
        before = rows(self.path)
        self.refresh(self.no_meal(1), at=AT + timedelta(hours=1))
        after = rows(self.path)
        self.assertEqual(len(before['nutrition_snapshots']), len(after['nutrition_snapshots']))
        self.assertEqual(len(before['fd_menu_occurrences']), len(after['fd_menu_occurrences']))
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(len(c.list_current_meal_occurrences(DAY, 2)), 1)

    def test_delayed_old_observation_does_not_override_newer_failure(self):
        self.refresh()
        self.refresh(self.no_meal(1), at=AT + timedelta(hours=2))
        self.refresh(at=AT + timedelta(hours=1))
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(c.meal_coverage(DAY, 1).state, 'unpublished')

    def test_detroit_rollover_uses_requested_local_day(self):
        clock = NutritionApplicationClock(lambda: datetime(2026, 10, 20, 1, tzinfo=timezone.utc))
        result = refresh_menu_cache(catalog_path=self.path, clock=clock, client=self.no_meal(1))
        self.assertEqual(result.refresh.requested_start, DAY)

    def test_frozen_lunch_availability_survives_breakfast_failure(self):
        self.refresh()
        with OfficialNutritionCatalog(self.path) as c:
            state = DurableMealState(c)
            occurrence = c.list_current_meal_occurrences(DAY, 2)[0]
            food = LocalFDFoodResolver(c).resolve(FoodResolutionRequest(occurrence.nutrition_record.name, DAY, meal=2))
            saved = state.save_meal_plan(pin_fixture_plan(state, MealPlan(DAY, 2, (PlannedMealItem(food, Decimal(1), 'one serving'),))), created_at=AT + timedelta(minutes=5))
            before = c._connection.execute('select * from meal_plan_availability where plan_id=?', (saved.plan_id,)).fetchone()
            before = tuple(before)
        self.refresh(self.no_meal(1), at=AT + timedelta(hours=1))
        with OfficialNutritionCatalog(self.path) as c:
            after = tuple(c._connection.execute('select * from meal_plan_availability where plan_id=?', (saved.plan_id,)).fetchone())
            self.assertEqual(before, after)
            self.assertEqual(DurableMealState(c).load_meal_plan(saved.plan_id).plan.items[0].food.record, food.record)

    def test_new_plan_freezes_own_meal_not_unrelated_global_failure(self):
        self.refresh(self.no_meal(1))
        with OfficialNutritionCatalog(self.path) as c:
            state = DurableMealState(c)
            occurrence = c.list_current_meal_occurrences(DAY, 2)[0]
            food = LocalFDFoodResolver(c).resolve(FoodResolutionRequest(occurrence.nutrition_record.name, DAY, meal=2))
            saved = state.save_meal_plan(pin_fixture_plan(state, MealPlan(DAY, 2, (PlannedMealItem(food, Decimal(1), 'one serving'),))), created_at=AT + timedelta(minutes=5))
            ids = json.loads(c._connection.execute('select occurrence_ids_json from meal_plan_availability where plan_id=?', (saved.plan_id,)).fetchone()[0])
            self.assertEqual(ids, [occurrence.occurrence_id])

    def test_atomic_failure_rolls_back_snapshots_membership_and_coverage(self):
        self.refresh()
        before = rows(self.path)
        connect = sqlite3.connect

        class Fault(sqlite3.Connection):
            n = 0

            def execute(self, sql, parameters=(), /):
                if sql.startswith('INSERT INTO fd_meal_coverage'):
                    self.n += 1
                    if self.n == 2:
                        raise sqlite3.OperationalError('injected coverage write failure')
                return super().execute(sql, parameters)
        with patch('sqlite3.connect', side_effect=lambda *a, **kw: connect(*a, **dict(kw, factory=Fault))):
            with self.assertRaises(NutritionCatalogError):
                self.refresh(at=AT + timedelta(hours=1))
        self.assertEqual(rows(self.path), before)

    def test_coverage_cannot_be_rewritten_or_falsely_published(self):
        self.refresh(self.no_meal(1))
        with OfficialNutritionCatalog(self.path) as c:
            for sql in ('DELETE FROM fd_meal_coverage', "UPDATE fd_meal_coverage SET state='published'"):
                with self.assertRaises(sqlite3.IntegrityError), c._connection:
                    c._connection.execute(sql)

    def test_missing_paging_is_failed_not_published(self):
        base = FakeRollingFDClient()

        class NoPaging:

            def fetch_phelps_month(self, **kw):
                p = base.fetch_phelps_month(**kw)
                p.payload.pop('paging')
                return p
        self.refresh(NoPaging())
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(c.meal_coverage(DAY, 1).state, 'failed')

    def test_one_bad_visible_recipe_cannot_hide_among_valid_recipes(self):
        base = FakeRollingFDClient()

        class Mixed:

            def fetch_phelps_month(self, **kw):
                p = base.fetch_phelps_month(**kw)
                if kw['meal_period_id'] == 2:
                    bad = copy.deepcopy(p.days[0]['allMenuRecipes'][0])
                    bad['componentId'] = 9999
                    bad['recipePortionSize'] = 'invalid'
                    p.days[0]['allMenuRecipes'].append(bad)
                return p
        self.refresh(Mixed())
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(c.meal_coverage(DAY, 2).state, 'failed')
            self.assertFalse(c.list_current_meal_occurrences(DAY, 2))
            self.assertTrue(c.list_current_meal_occurrences(DAY, 3))

    def test_recovery_after_failure_restores_only_new_published_scope(self):
        self.refresh()
        self.refresh(self.no_meal(1), at=AT + timedelta(hours=1))
        self.refresh(at=AT + timedelta(hours=2))
        with OfficialNutritionCatalog(self.path) as c:
            self.assertEqual(c.meal_coverage(DAY, 1).state, 'published')
            self.assertFalse(c.meal_coverage(DAY, 1).stale)

    def test_scope_table_cannot_claim_published_without_membership(self):
        self.refresh(self.no_meal(1))
        with OfficialNutritionCatalog(self.path) as c:
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'publication coverage does not match membership'), c._connection:
                run = c._connection.execute('''INSERT INTO fd_refresh_runs
                    (provider,requested_start_date,requested_end_date,observed_at,status)
                    VALUES ('FDMealPlanner',?,?,?,'complete')''',
                    (str(DAY), str(DAY), AT.isoformat())).lastrowid
                c._connection.execute('INSERT INTO fd_meal_coverage VALUES (?,?,?,?,?)',
                                      (run, str(DAY), 1, 'published', None))

class QueueHTTP:

    def __init__(self, values):
        self.values = list(values)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(('GET', url, kwargs))
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def post(self, url, **kwargs):
        self.calls.append(('POST', url, kwargs))
        return FakeResponse({'data': {'accessToken': 'SECRET_FIXTURE_TOKEN'}})

class RetryTests(unittest.TestCase):

    def client(self, values):
        http = QueueHTTP(values)
        sleeps = []
        return (FDMealPlannerClient(http=http, sleeper=sleeps.append, encryptor=lambda *a: 'encrypted'), http, sleeps)

    def test_transient_bootstrap404_recovers_with_same_route(self):
        c, h, s = self.client([FakeResponse({}, 404), FakeResponse(initial_payload())])
        c.bootstrap()
        self.assertEqual(len(s), 1)
        self.assertEqual(h.calls[0][1], h.calls[1][1])

    def test_repeated_bootstrap404_terminal_after_one_retry(self):
        c, h, s = self.client([FakeResponse({}, 404)] * 3)
        with self.assertRaises(FDMealPlannerHTTPError) as e:
            c.bootstrap()
        self.assertEqual(e.exception.phase, 'bootstrap')
        self.assertEqual(len(h.calls), 2)

    def test_meal404_does_not_guess_or_retry_route(self):
        c, h, s = self.client([FakeResponse({}, 404)])
        with self.assertRaises(FDMealPlannerHTTPError):
            c._request_json('GET', 'https://fixture.invalid/meals', phase='meals')
        self.assertEqual(len(h.calls), 1)

    def test_temporary_503_and_network_failure_retry_bounded(self):
        c, h, s = self.client([RuntimeError('network'), FakeResponse({}, 503), FakeResponse({'ok': True})])
        self.assertEqual(c._request_json('GET', 'https://fixture.invalid', phase='meals'), {'ok': True})
        self.assertEqual(len(s), 2)

    def test_retry_exhaustion_bounded(self):
        c, h, s = self.client([FakeResponse({}, 503)] * 4)
        with self.assertRaises(FDMealPlannerHTTPError):
            c._request_json('GET', 'https://fixture.invalid', phase='meals')
        self.assertEqual(len(h.calls), 3)

    def test_retry_after_above_budget_does_not_hammer(self):
        response = FakeResponse({}, 429)
        response.headers = {'Retry-After': '120'}
        c, h, s = self.client([response])
        with self.assertRaises(FDMealPlannerHTTPError):
            c._request_json('GET', 'https://fixture.invalid', phase='meals')
        self.assertFalse(s)
        self.assertEqual(len(h.calls), 1)

    def test_nonfinite_retry_after_remains_an_http_failure(self):
        for value in ('NaN', 'Infinity'):
            response = FakeResponse({}, 429)
            response.headers = {'Retry-After': value}
            client, transport, sleeps = self.client([response])
            with self.assertRaises(FDMealPlannerHTTPError):
                client._request_json('GET', 'https://fixture.invalid', phase='meals')
            self.assertEqual(len(transport.calls), 1)
            self.assertFalse(sleeps)

    def test_retry_logs_never_contain_bearer(self):
        c, h, s = self.client([FakeResponse({}, 503), FakeResponse({'ok': True})])
        with self.assertLogs('nutrition_optimizer.fdmealplanner.client', level='WARNING') as logs:
            c._request_json('GET', 'https://fixture.invalid', phase='meals', headers={'Authorization': 'Bearer SECRET_FIXTURE_TOKEN'})
        self.assertNotIn('SECRET_FIXTURE_TOKEN', ' '.join(logs.output))
        self.assertIn('phase=meals', ' '.join(logs.output))

    def test_invalid_json_not_retried_as_transient(self):

        class Invalid(FakeResponse):

            def json(self):
                raise ValueError('bad schema')
        c, h, s = self.client([Invalid({})])
        with self.assertRaises(FDMealPlannerProtocolError):
            c._request_json('GET', 'https://fixture.invalid', phase='meals')
        self.assertEqual(len(h.calls), 1)


from tests import test_reportable_quantity as quantity_fixture
from tests.test_semantic_continuity import quantity
from tests.test_meal_report_world import DAY as REPORT_DAY, T0, CHAT


class PendingReportCoverageTests(quantity_fixture.QuantityFixture):
    def test_pending_draft_proposal_and_confirmation_survive_missing_current_meal(self):
        self.save('Whole Rolls')
        amount = quantity('count', '3', None, 'three rolls')
        self.output('Whole Rolls', amount, scope='partial')
        self.send('three rolls', 'scope-partial')
        self.output('Whole Rolls', amount, existing=True, operation='correction')
        self.send('three rolls, complete', 'scope-complete')
        proposal = self.store.pending(CHAT)[0]
        self.assertIsNotNone(proposal.draft_id)
        self.assertFalse(self.f.intake())
        before = rows(self.f.catalog.path)
        client = FakeRollingFDClient(omitted={(REPORT_DAY + timedelta(days=i), 1) for i in range(7)})
        refresh_menu_cache(catalog_path=self.f.catalog.path, start_date=REPORT_DAY,
                           client=client, observed_at=T0 + timedelta(minutes=5))
        after = rows(self.f.catalog.path)
        reference_tables = {'nutrition_snapshots', 'nutrition_snapshot_dietary_fiber',
                            'fd_menu_occurrences', 'fd_refresh_occurrences', 'fd_refresh_runs',
                            'fd_meal_coverage', 'sqlite_sequence'}
        for table in set(before) - reference_tables:
            self.assertEqual(after[table], before[table], table)
        self.assertEqual(self.store.pending(CHAT)[0].payload_json, proposal.payload_json)
        self.assertFalse(self.f.catalog.list_current_meal_occurrences(REPORT_DAY, 1))
        self.assertTrue(self.f.catalog.list_current_meal_occurrences(REPORT_DAY, 2))
        calls = len(self.runner.calls)
        self.send('yes', 'scope-confirm')
        self.assertEqual(len(self.runner.calls), calls)
        self.assertEqual(len(self.f.intake()), 1)
        self.assertEqual(self.f.intake()[0].official_servings, Decimal('1.5'))
        self.assertFalse(self.f.catalog._connection.execute('PRAGMA foreign_key_check').fetchall())
