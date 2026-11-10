"""Deterministic publication interleavings through real creation/dispatch paths."""
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Thread
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import nutrition_optimizer.application as application
import nutrition_optimizer.meal_availability as availability
import nutrition_optimizer.meal_optimizer as optimizer_module
from nutrition_optimizer.application import MealRecommendationOrchestrator
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState, MealReportApplicationError
from nutrition_optimizer.fdmealplanner.catalog import OfficialNutritionCatalog, NutritionCatalogError, CatalogGenerationConflict
from nutrition_optimizer.fdmealplanner.client import FDMealPlannerHTTPError
from nutrition_optimizer.fdmealplanner.menu_cache import refresh_menu_cache
from nutrition_optimizer.fdmealplanner.models import FDMealsPayload
from nutrition_optimizer.food_resolution import LocalFDFoodResolver, FoodResolutionRequest
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.nutrition import DailyTargets, DailyLedger
from nutrition_optimizer.recommendation_rendering import format_meal_message, render_meal_recommendation
from nutrition_optimizer.recommendation_scheduler import RecommendationScheduler
from tests.test_menu_cache_maintenance import component, menu_day

DAY = date(2026, 10, 21)
OBSERVED = datetime(2026, 10, 20, 1, tzinfo=timezone.utc)
NOW = datetime(2026, 10, 21, 11, 30, tzinfo=ZoneInfo('America/Detroit')).astimezone(timezone.utc)
TARGETS = DailyTargets(Decimal(2400), Decimal(150), Decimal(250), Decimal(80))


class Menus:
    def __init__(self, *, calories=300, failed=False, breakfast=True, same_names=False):
        self.calories = calories
        self.failed = failed
        self.breakfast = breakfast
        self.same_names = same_names

    def fetch_phelps_month(self, **request):
        if self.failed:
            raise FDMealPlannerHTTPError(503, 'https://offline.invalid', phase='meals')
        meal = request['meal_period_id']
        recipes = []
        for index in range(3):
            value = component(910000 + meal * 10 + index,
                              'Same name' if self.same_names else f'Meal {meal} food {index}')
            value['calories'] = str(self.calories + index)
            recipes.append(value)
        days = []
        current = request['start_date']
        while current <= request['end_date']:
            if meal != 1 or self.breakfast:
                days.append(menu_day(current, meal, recipes))
            current += timedelta(days=1)
        return FDMealsPayload.from_payload({'result': days, 'paging': {
            'totalCount': len(days), 'hasNextPage': False, 'hasPreviousPage': False}})


class Sender:
    def __init__(self):
        self.calls = []

    def send_text(self, chat, text, **kwargs):
        self.calls.append((chat, text, kwargs))
        return object()


class GenerationFixture:
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'state.sqlite3'
        self.sequence = 0
        self.sync()
        self.catalog = OfficialNutritionCatalog(self.path)
        self.addCleanup(self.catalog.close)
        self.state = DurableMealState(self.catalog)
        self.clock = NutritionApplicationClock(lambda: NOW)
        self.orchestrator = MealRecommendationOrchestrator(self.catalog, clock=self.clock)
        self.time_patch = patch('nutrition_optimizer.durable_state._utc_now', return_value=NOW)
        self.time_patch.start()
        self.addCleanup(self.time_patch.stop)

    def sync(self, **kwargs):
        self.sequence += 1
        return refresh_menu_cache(catalog_path=self.path, start_date=DAY, days=1,
                                  client=Menus(**kwargs), observed_at=OBSERVED + timedelta(minutes=self.sequence))

    def count(self, table):
        return self.catalog._connection.execute(f'SELECT count(*) FROM {table}').fetchone()[0]

    def assert_agreement(self, plan, generation):
        self.assertIsNotNone(generation)
        frozen = self.catalog._connection.execute(
            'SELECT refresh_id, occurrence_ids_json FROM meal_plan_availability WHERE plan_id=?',
            (plan.plan_id,)).fetchone()
        self.assertEqual(frozen[0], generation.refresh_id)
        self.assertEqual(tuple(json.loads(frozen[1])), generation.occurrence_ids)
        for item in plan.plan.items:
            occurrence = self.catalog.get_occurrence_by_id(item.food.occurrence.occurrence_id)
            self.assertIn(occurrence.occurrence_id, generation.occurrence_ids)
            self.assertEqual(item.food.nutrition_snapshot_id, occurrence.nutrition_snapshot_id)
            self.assertEqual(item.food.content_signature, occurrence.content_signature)
            self.assertEqual(item.record, occurrence.record)
        self.assertEqual(self.state.load_meal_plan(plan.plan_id).plan, plan.plan)
        self.assertFalse(self.catalog._connection.execute('PRAGMA foreign_key_check').fetchall())

    def scheduler(self, catalog=None, sender=None):
        catalog = catalog or self.catalog
        return RecommendationScheduler(DurableMealState(catalog), clock=self.clock,
            recommendation_preparer=MealRecommendationOrchestrator(catalog, clock=self.clock),
            target_loader=lambda: TARGETS, outbound_sender=sender or Sender(), chat_guid='offline-only')

    def scheduler_race(self, **refresh_kwargs):
        sender = Sender()
        old = self.catalog.select_current_meal(DAY, 2)
        render = application.render_meal_recommendation
        def interleave(*args, **kwargs):
            self.sync(**refresh_kwargs)
            return render(*args, **kwargs)
        with patch.object(application, 'render_meal_recommendation', side_effect=interleave):
            result = self.scheduler(sender=sender).run_once()
        lunch = next(d for d in result.decisions if d.opportunity.meal_id == 2)
        self.assertEqual(lunch.outcome, 'preparation_failed')
        self.assertFalse(sender.calls)
        self.assertEqual(self.count('meal_plans'), 0)
        self.assertEqual(self.count('scheduled_recommendation_dispatches'), 0)
        self.assertEqual(self.count('meal_plan_availability'), 0)
        self.assertIsNotNone(self.catalog.get_snapshot_by_id(old.occurrences[0].nutrition_snapshot_id))

class GenerationTests(GenerationFixture, unittest.TestCase):
    def test_A_failed_refresh_after_selection_never_dispatches(self):
        self.scheduler_race(failed=True)

    def test_B_changed_recipe_after_selection_never_dispatches(self):
        self.scheduler_race(calories=500)

    def test_retry_recalculates_changed_generation_before_dispatch(self):
        self.scheduler_race(calories=500)
        sender = Sender()
        self.scheduler(sender=sender).run_once()
        plan = self.state.load_active_meal_plan(DAY, 2)
        self.assert_agreement(plan, self.catalog.select_current_meal(DAY, 2).generation)
        self.assertTrue(all(item.record.nutrients.calories_kcal >= 500 for item in plan.plan.items))
        self.assertEqual(sender.calls[0][1], format_meal_message(plan.plan))

    def test_failed_scope_requires_new_publication_before_retry(self):
        self.scheduler_race(failed=True)
        sender = Sender()
        self.scheduler(sender=sender).run_once()
        self.assertFalse(sender.calls)
        self.sync(calories=500)
        self.scheduler(sender=sender).run_once()
        plan = self.state.load_active_meal_plan(DAY, 2)
        self.assert_agreement(plan, self.catalog.select_current_meal(DAY, 2).generation)
        self.assertEqual(len(sender.calls), 1)

    def test_identical_new_refresh_also_requires_recalculation(self):
        self.scheduler_race()

    def test_C_refresh_during_optimization_rejects_before_persistence(self):
        optimize = optimizer_module.optimize_meal
        def interleave(*args, **kwargs):
            self.assertFalse(self.catalog._connection.in_transaction)
            self.sync(calories=500)
            return optimize(*args, **kwargs)
        with patch.object(optimizer_module, 'optimize_meal', side_effect=interleave):
            with self.assertRaises(MealReportApplicationError) as raised:
                self.orchestrator.prepare(DAY, 2, TARGETS)
        self.assertIsInstance(raised.exception.__cause__, CatalogGenerationConflict)
        self.assertEqual(self.count('meal_plans'), 0)

    def test_capture_does_not_mix_coverage_and_rows_when_wal_writer_commits(self):
        self.catalog._connection.execute('PRAGMA journal_mode=WAL')
        original = self.catalog.list_current_meal_occurrences
        generation = self.catalog.select_current_meal(DAY, 2).generation
        def between_coverage_and_rows(*args, **kwargs):
            self.sync(calories=500)
            return original(*args, **kwargs)
        with patch.object(self.catalog, 'list_current_meal_occurrences', side_effect=between_coverage_and_rows):
            selected = self.catalog.select_current_meal(DAY, 2)
        self.assertEqual(selected.generation, generation)
        self.assertEqual({row.record.nutrients.calories_kcal for row in selected.occurrences},
                         {Decimal(300), Decimal(301), Decimal(302)})
        self.assertNotEqual(self.catalog.select_current_meal(DAY, 2).generation, generation)
        self.assertFalse(self.catalog._connection.in_transaction)

    def test_D_frozen_availability_is_under_the_short_write_lock(self):
        freeze = availability.freeze_plan_availability
        connect = sqlite3.connect
        attempts = []
        def during(connection, plan_id, **kwargs):
            self.assertTrue(connection.in_transaction)
            with patch('sqlite3.connect', side_effect=lambda *a, **kw: connect(*a, **dict(kw, timeout=0))):
                with self.assertRaises(NutritionCatalogError):
                    self.sync(calories=500)
            attempts.append(True)
            return freeze(connection, plan_id, **kwargs)
        with patch.object(availability, 'freeze_plan_availability', side_effect=during):
            prepared = self.orchestrator.prepare(DAY, 2, TARGETS)
        self.assertTrue(attempts)
        self.assert_agreement(prepared.persisted_plan, prepared.recommendation.catalog_generation)
        # The writer can commit afterwards; the already frozen plan stays pinned.
        self.sync(calories=500)
        self.assert_agreement(prepared.persisted_plan, prepared.recommendation.catalog_generation)

    def test_E_concurrent_requests_with_refresh_both_abort_without_dispatch(self):
        self.concurrent_scheduler(refresh=True)

    def test_concurrent_same_generation_requests_have_one_dispatch(self):
        self.concurrent_scheduler(refresh=False)

    def concurrent_scheduler(self, *, refresh):
        barrier = Barrier(3)
        release = Event()
        errors = []
        sender = Sender()
        render = application.render_meal_recommendation
        def interleave(*args, **kwargs):
            barrier.wait(10)
            if not release.wait(10):
                raise TimeoutError('test release missing')
            return render(*args, **kwargs)
        def worker():
            try:
                with OfficialNutritionCatalog(self.path) as catalog:
                    self.scheduler(catalog=catalog, sender=sender).run_once()
            except BaseException as error:
                errors.append(error)
        with patch.object(application, 'render_meal_recommendation', side_effect=interleave):
            workers = [Thread(target=worker) for _ in range(2)]
            for worker_thread in workers:
                worker_thread.start()
            try:
                barrier.wait(10)
                if refresh:
                    self.sync(calories=500)
            finally:
                release.set()
                for worker_thread in workers:
                    worker_thread.join(10)
        self.assertFalse(errors)
        self.assertTrue(all(not worker_thread.is_alive() for worker_thread in workers))
        self.assertEqual(len(sender.calls), 0 if refresh else 1)
        self.assertEqual(self.count('meal_plans'), 0 if refresh else 1)
        if not refresh:
            plan = self.state.load_active_meal_plan(DAY, 2)
            self.assert_agreement(plan, self.catalog.select_current_meal(DAY, 2).generation)
            self.assertEqual(sender.calls[0][1], format_meal_message(plan.plan))

    def test_F_same_generation_scheduler_matches_delivered_frozen_plan(self):
        generation = self.catalog.select_current_meal(DAY, 2).generation
        sender = Sender()
        scheduler = self.scheduler(sender=sender)
        scheduler.run_once()
        plan = self.state.load_active_meal_plan(DAY, 2)
        self.assert_agreement(plan, generation)
        self.assertEqual(sender.calls[0][1], format_meal_message(plan.plan))
        scheduler.run_once()
        self.assertEqual(len(sender.calls), 1)

    def test_G_identical_names_do_not_merge_distinct_snapshots(self):
        self.sync(same_names=True)
        prepared = self.orchestrator.prepare(DAY, 2, TARGETS)
        generation = prepared.recommendation.catalog_generation
        self.assert_agreement(prepared.persisted_plan, generation)
        members = [self.catalog.get_occurrence_by_id(i) for i in generation.occurrence_ids]
        self.assertEqual(len({row.nutrition_snapshot_id for row in members}), 3)
        self.assertEqual(len({row.record.name for row in members}), 1)

    def test_H_missing_breakfast_does_not_block_pinned_lunch_or_dinner(self):
        self.sync(breakfast=False)
        for meal in (2, 3):
            prepared = self.orchestrator.prepare(DAY, meal, TARGETS)
            self.assert_agreement(prepared.persisted_plan, prepared.recommendation.catalog_generation)
        self.assertFalse(self.catalog.list_current_meal_occurrences(DAY, 1))

    def test_I_frozen_old_plan_and_nutrition_survive_new_failed_generation(self):
        prepared = self.orchestrator.prepare(DAY, 2, TARGETS)
        generation = prepared.recommendation.catalog_generation
        before = [item.record for item in prepared.persisted_plan.plan.items]
        self.sync(calories=500)
        self.sync(failed=True)
        self.assert_agreement(prepared.persisted_plan, generation)
        self.assertEqual([item.record for item in self.state.load_meal_plan(prepared.persisted_plan.plan_id).plan.items], before)

    def test_committed_dispatch_remains_pinned_if_later_refresh_fails(self):
        prepared = self.orchestrator.prepare_scheduled(DAY, 2, TARGETS)
        self.sync(failed=True)
        sender = Sender()
        scheduler = self.scheduler(sender=sender)
        scheduler.run_once()
        self.assert_agreement(prepared.persisted_plan, prepared.recommendation.catalog_generation)
        self.assertEqual(sender.calls[0][1], format_meal_message(prepared.persisted_plan.plan))
        scheduler.run_once()
        self.assertEqual(len(sender.calls), 1)

    def test_rendered_calculation_cannot_bypass_guard_with_missing_generation(self):
        rec = self.orchestrator._optimizer.optimize_meal(DAY, 2, TARGETS, DailyLedger())
        rendering = render_meal_recommendation(replace(rec, catalog_generation=None), self.orchestrator._renderer)
        with self.assertRaises(MealReportApplicationError):
            self.state.save_meal_plan(rendering.plan)
        self.assertEqual(self.count('meal_plans'), 0)

    def test_forged_membership_or_context_is_rejected(self):
        rec = self.orchestrator._optimizer.optimize_meal(DAY, 2, TARGETS, DailyLedger())
        generation = rec.catalog_generation
        for invalid in (replace(generation, occurrence_ids=generation.occurrence_ids[:-1]),
                        replace(generation, meal_period_id=3)):
            plan = replace(render_meal_recommendation(rec, self.orchestrator._renderer).plan, catalog_generation=invalid)
            with self.assertRaises(MealReportApplicationError):
                self.state.save_meal_plan(plan)
        self.assertEqual(self.count('meal_plans'), 0)

    def test_old_food_same_name_cannot_be_combined_with_new_generation(self):
        old = self.orchestrator._optimizer.optimize_meal(DAY, 2, TARGETS, DailyLedger())
        self.sync(calories=500)
        new = self.orchestrator._optimizer.optimize_meal(DAY, 2, TARGETS, DailyLedger())
        forged = replace(render_meal_recommendation(old, self.orchestrator._renderer).plan, catalog_generation=new.catalog_generation)
        with self.assertRaises(MealReportApplicationError):
            self.state.save_meal_plan(forged)
        self.assertEqual(self.count('meal_plans'), 0)

    def requested(self):
        food = LocalFDFoodResolver(self.catalog).resolve(FoodResolutionRequest('Meal 2 food 2', DAY, meal=2))
        return (food,)

    def prior_plan(self):
        food = LocalFDFoodResolver(self.catalog).resolve(FoodResolutionRequest('Meal 2 food 0', DAY, meal=2))
        return self.state.save_meal_plan(MealPlan(DAY, 2, (PlannedMealItem(food, Decimal(1), 'one serving'),),
            catalog_generation=self.catalog.select_current_meal(DAY, 2).generation))

    def test_immediate_requested_meal_guard_and_atomic_delivery_state(self):
        for conflict in (False, True):
            with self.subTest(conflict=conflict):
                prepared = self.orchestrator.prepare_requested_meal(DAY, 2, self.requested(), TARGETS)
                if conflict:
                    self.sync(calories=500)
                call = lambda: self.state.save_immediate_meal_request_plan(prepared.rendering.plan,
                    source_event_id='immediate-'+str(conflict), chat_guid='offline-only',
                    requested_foods=prepared.requested_foods, whole_meal=False, reply_text=prepared.rendering.message)
                if conflict:
                    before = self.count('meal_plans')
                    with self.assertRaises(MealReportApplicationError):
                        call()
                    self.assertEqual(self.count('meal_plans'), before)
                    self.assertEqual(self.count('immediate_meal_request_dispatches'), 1)
                else:
                    dispatch = call()
                    self.assert_agreement(dispatch.persisted_plan, prepared.recommendation.catalog_generation)
                    from nutrition_optimizer.meal_user_request import ImmediateMealRequestDelivery
                    sender = Sender()
                    ImmediateMealRequestDelivery(self.state, sender).deliver(dispatch)
                    self.assertEqual(sender.calls[0][1], "Here's your recommendation:\n" + format_meal_message(dispatch.persisted_plan.plan))

    def test_rejection_replacement_guard_preserves_prior_on_conflict(self):
        prior = self.prior_plan()
        prepared = self.orchestrator.prepare_replacement(prior, ('item_1',), whole_meal=True, targets=TARGETS)
        self.sync(calories=500)
        with self.assertRaises(MealReportApplicationError):
            self.state.save_replacement_meal_plan(prior, prepared.rendering.plan,
                source_event_id='replace-conflict', chat_guid='offline-only', rejected_plan_item_ids=('item_1',),
                whole_meal=True, reply_text=prepared.rendering.message)
        self.assertEqual(self.state.load_meal_plan(prior.plan_id).status, 'active')
        self.assertEqual(self.count('meal_recommendation_replacements'), 0)
        self.assertEqual(self.count('meal_report_message_events'), 0)

    def test_requested_replacement_uses_pinned_generation_and_rejects_conflict(self):
        prior = self.prior_plan()
        prepared = self.orchestrator.prepare_requested_replacement(prior, self.requested(), whole_meal=True, targets=TARGETS)
        self.sync(failed=True)
        with self.assertRaises(MealReportApplicationError):
            self.state.save_replacement_meal_plan(prior, prepared.rendering.plan,
                source_event_id='requested-conflict', chat_guid='offline-only', rejected_plan_item_ids=(),
                whole_meal=True, reply_text=prepared.rendering.message, request_kind='meal_request',
                requested_foods=prepared.requested_foods)
        self.assertEqual(self.state.load_meal_plan(prior.plan_id).status, 'active')
        self.assertEqual(self.count('meal_recommendation_replacements'), 0)

    def test_successful_rejection_and_requested_replacements_have_exact_generation(self):
        for requested in (False, True):
            prior = self.prior_plan()
            prepared = (self.orchestrator.prepare_requested_replacement(
                prior, self.requested(), whole_meal=True, targets=TARGETS) if requested else
                self.orchestrator.prepare_replacement(prior, ('item_1',), whole_meal=True, targets=TARGETS))
            dispatch = self.state.save_replacement_meal_plan(prior, prepared.rendering.plan,
                source_event_id='replacement-'+str(requested), chat_guid='offline-only',
                rejected_plan_item_ids=() if requested else ('item_1',), whole_meal=True,
                reply_text=prepared.rendering.message, request_kind='meal_request' if requested else 'rejection',
                requested_foods=prepared.requested_foods if requested else ())
            self.assert_agreement(dispatch.persisted_plan, prepared.recommendation.catalog_generation)
            from nutrition_optimizer.meal_recommendation_replacement import MealRecommendationReplacementDelivery
            sender = Sender()
            MealRecommendationReplacementDelivery(self.state, sender).deliver(dispatch)
            self.assertEqual(sender.calls[0][1], 'Updated recommendation:\n' + format_meal_message(dispatch.persisted_plan.plan))

    def pending_request(self):
        return self.state.save_pending_meal_request(
            source_event_id='pending', chat_guid='offline-only', service_date=DAY, meal=2,
            requested_foods=(), whole_meal=True, reply_text='planned for lunch')

    def test_pending_scheduled_request_carries_generation(self):
        prepared = self.orchestrator.prepare_scheduled_pending_request(self.pending_request(), TARGETS)
        self.assert_agreement(prepared.persisted_plan, prepared.recommendation.catalog_generation)

    def test_pending_request_not_consumed_on_generation_conflict(self):
        pending = self.pending_request()
        render = application.render_meal_recommendation
        def interleave(*args, **kwargs):
            self.sync(failed=True)
            return render(*args, **kwargs)
        with patch.object(application, 'render_meal_recommendation', side_effect=interleave):
            with self.assertRaises(MealReportApplicationError):
                self.orchestrator.prepare_scheduled_pending_request(pending, TARGETS)
        self.assertEqual(self.count('meal_plans'), 0)
        self.assertEqual(self.count('scheduled_recommendation_dispatches'), 0)
        self.assertEqual(self.state.load_pending_meal_request_for_source_event('pending').status, 'pending')

    def test_manual_render_gap_aborts_without_superseding_existing_plan(self):
        prior = self.prior_plan()
        render = application.render_meal_recommendation
        def interleave(*args, **kwargs):
            self.sync(failed=True)
            return render(*args, **kwargs)
        with patch.object(application, 'render_meal_recommendation', side_effect=interleave):
            with self.assertRaises(MealReportApplicationError):
                self.orchestrator.prepare(DAY, 2, TARGETS)
        self.assertEqual(self.state.load_meal_plan(prior.plan_id).status, 'active')
        self.assertEqual(self.count('meal_plans'), 1)

    def test_immediate_generation_conflict_rolls_back_before_next_success_same_connection(self):
        from nutrition_optimizer.meal_user_request import ImmediateMealRequestPreparer
        preparer = ImmediateMealRequestPreparer(self.state, self.orchestrator, lambda: TARGETS)
        render = application.render_meal_recommendation
        for mode in ('failed', 'updated'):
            with self.subTest(mode=mode):
                self.sync()
                def interleave(*args, **kwargs):
                    self.sync(failed=True) if mode == 'failed' else self.sync(calories=500)
                    return render(*args, **kwargs)
                with patch.object(application, 'render_meal_recommendation', side_effect=interleave):
                    with self.assertRaises(MealReportApplicationError) as raised:
                        preparer.prepare(service_date=DAY, meal=2, meal_slot='lunch',
                            requested_foods=(), whole_meal=True, source_event_id='conflict-'+mode,
                            chat_guid='offline-only')
                self.assertIsInstance(raised.exception.__cause__, CatalogGenerationConflict)
                self.assertFalse(self.catalog._connection.in_transaction)
                self.state.retire_stale_pending_meal_requests(DAY)
                for table in ('meal_plans', 'meal_plan_items', 'meal_plan_availability',
                              'immediate_meal_request_dispatches', 'meal_report_message_events'):
                    self.assertEqual(self.count(table), 0)
                with sqlite3.connect(self.path) as observer:
                    self.assertEqual(observer.execute('SELECT count(*) FROM meal_plans').fetchone()[0], 0)
        self.sync(calories=500)
        dispatch = preparer.prepare(service_date=DAY, meal=2, meal_slot='lunch',
            requested_foods=(), whole_meal=True, source_event_id='success', chat_guid='offline-only')
        self.assertFalse(self.catalog._connection.in_transaction)
        self.assert_agreement(dispatch.persisted_plan, self.catalog.select_current_meal(DAY, 2).generation)
        self.assertEqual(self.count('meal_plans'), 1)
        self.assertEqual(self.count('immediate_meal_request_dispatches'), 1)

    def test_every_creation_boundary_rolls_back_unexpected_failure(self):
        from nutrition_optimizer.meal_user_request import ImmediateMealRequestPreparer
        prepared = self.orchestrator.prepare_requested_meal(DAY, 2, (), TARGETS, whole_meal=True)
        for error in (RuntimeError('injected'), KeyboardInterrupt()):
            for boundary in ('ordinary', 'scheduled', 'immediate', 'replacement'):
                with self.subTest(error=type(error).__name__, boundary=boundary):
                    prior = self.orchestrator.prepare(DAY, 2, TARGETS).persisted_plan if boundary == 'replacement' else None
                    before = {t: [tuple(r) for r in self.catalog._connection.execute('SELECT * FROM '+t)]
                              for t in ('meal_plans', 'meal_plan_items', 'meal_plan_availability',
                                        'scheduled_recommendation_dispatches', 'immediate_meal_request_dispatches',
                                        'meal_recommendation_replacements', 'meal_report_message_events')}
                    with patch.object(self.state, '_save_presentation_binding', side_effect=error):
                        with self.assertRaises(type(error)):
                            if boundary == 'ordinary':
                                self.state.save_meal_plan(prepared.rendering.plan)
                            elif boundary == 'scheduled':
                                self.state.save_scheduled_meal_plan(prepared.rendering.plan)
                            elif boundary == 'immediate':
                                ImmediateMealRequestPreparer(self.state, self.orchestrator, lambda: TARGETS).prepare(
                                    service_date=DAY, meal=2, meal_slot='lunch', requested_foods=(),
                                    whole_meal=True, source_event_id='injected', chat_guid='offline-only')
                            else:
                                self.state.save_replacement_meal_plan(prior, prepared.rendering.plan,
                                    source_event_id='injected', chat_guid='offline-only',
                                    rejected_plan_item_ids=(), whole_meal=True, reply_text='offline',
                                    request_kind='meal_request', requested_foods=())
                    self.assertFalse(self.catalog._connection.in_transaction)
                    self.state.retire_stale_pending_meal_requests(DAY)
                    for table, rows in before.items():
                        self.assertEqual([tuple(r) for r in self.catalog._connection.execute('SELECT * FROM '+table)], rows)
                    if prior is not None:
                        self.catalog.close()
                        self.temp.cleanup()
                        self.setUp()
                        prepared = self.orchestrator.prepare_requested_meal(DAY, 2, (), TARGETS, whole_meal=True)

    def test_public_helpers_reject_both_missing_and_partial_generation_metadata(self):
        rendering = self.orchestrator.prepare_requested_meal(DAY, 2, (), TARGETS, whole_meal=True).rendering
        for flag in (False, True):
            for boundary in ('ordinary', 'scheduled', 'immediate'):
                with self.subTest(flag=flag, boundary=boundary):
                    unpinned = replace(rendering.plan, catalog_generation=None, catalog_generation_required=flag)
                    with self.assertRaises(MealReportApplicationError):
                        if boundary == 'ordinary':
                            self.state.save_meal_plan(unpinned)
                        elif boundary == 'scheduled':
                            self.state.save_scheduled_meal_plan(unpinned)
                        else:
                            self.state.save_immediate_meal_request_plan(unpinned,
                                source_event_id='missing', chat_guid='offline-only',
                                requested_foods=(), whole_meal=True, reply_text='offline')
                    self.assertFalse(self.catalog._connection.in_transaction)
                    self.assertEqual(self.count('meal_plans'), 0)
        prior = self.prior_plan()
        for flag in (False, True):
            with self.assertRaises(MealReportApplicationError):
                self.state.save_replacement_meal_plan(prior,
                    replace(rendering.plan, catalog_generation=None, catalog_generation_required=flag),
                    source_event_id='missing', chat_guid='offline-only',
                    rejected_plan_item_ids=(), whole_meal=True, reply_text='offline',
                    request_kind='meal_request', requested_foods=())
            self.assertFalse(self.catalog._connection.in_transaction)
            self.assertEqual(self.count('meal_plans'), 1)
            self.assertEqual(self.state.load_meal_plan(prior.plan_id).status, 'active')
