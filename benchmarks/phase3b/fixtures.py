from tests.calibration_fixtures import calibration_for
"""Synthetic temporary SQLite setup; no production catalog or chat data is opened."""
from datetime import timedelta
from decimal import Decimal

from tests.catalog_plan_fixture import pin_fixture_plan
from nutrition_optimizer.durable_state import DraftClarification, DraftPlannedItem, DraftUnplannedItem
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.presentation_binding import PresentationKind, freeze_presentation
from nutrition_optimizer.serving_presentation import DEFAULT_PHELPS_PRESENTATION_CALIBRATIONS
from tests.test_meal_report_world import MealReportWorldTests, DAY, T0, CHAT, menu_food
from tests.test_food_resolution import mapped, menu_day


def build_fixtures():
    f = MealReportWorldTests('test_active_plan_current_menu_and_personal_authority_are_distinct')
    f.setUp()
    try:
        sausage = f.resolved('Chicken Breakfast Sausage')
        eggs = f.resolved('Scrambled Eggs')
        old = f.state.save_scheduled_meal_plan(pin_fixture_plan(f.state, MealPlan(DAY, 1, (
            PlannedMealItem(sausage, Decimal('2'), '2 sausages'),
            PlannedMealItem(eggs, Decimal('2'), 'about 2 baseball-sized portions'),
            PlannedMealItem(f.resolved('Breakfast Potatoes'), Decimal('1'), '1 portion'),
        ))), created_at=T0)
        dispatch = f.state.load_scheduled_recommendation_dispatch_for_plan(old.plan_id)
        f.state.claim_scheduled_recommendation_delivery(dispatch, started_at=T0)
        f.state.mark_scheduled_recommendation_delivered(dispatch, delivered_at=T0 + timedelta(minutes=5))
        # The sausage is now absent from the current menu: only the eligible
        # delivered predecessor can supply it. No invented aliases or history.
        foods = [
            (menu_food(101, 'Cinnamon Rolls'), 'Bakery'),
            (menu_food(102, 'Scrambled Eggs', quantity='4', unit='Ounce'), 'Grill'),
            (menu_food(103, 'Biscuits and Gravy', quantity='10', unit='Ounce'), 'Grill'),
            (menu_food(105, 'Breakfast Potatoes', quantity='4', unit='Ounce'), 'Grill'),
            (menu_food(107, 'Corn Spaghetti', quantity='4', unit='Ounce'), 'Grill'),
            (menu_food(62889, 'Baked Sweet Potatoes-Master'), 'Grill'),
        ]
        f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY, 1, 'Breakfast', tuple(foods))),
                                        requested_start=DAY, requested_end=DAY,
                                        observed_at=T0 + timedelta(minutes=10))
        replacement = f.state.save_replacement_meal_plan(
            old, pin_fixture_plan(f.state, f.active_plan()), source_event_id='synthetic-benchmark', chat_guid=CHAT,
            rejected_plan_item_ids=('item_1',), whole_meal=False,
            reply_text='Synthetic recommendation', created_at=T0 + timedelta(minutes=20))
        f.state.claim_replacement_recommendation_delivery(replacement, started_at=T0 + timedelta(minutes=25))
        f.state.mark_replacement_recommendation_delivered(replacement, delivered_at=T0 + timedelta(minutes=30))
        active = f.state.load_meal_plan(replacement.plan_id)
        worlds = {'breakfast': f.build(active, at=T0 + timedelta(minutes=45)),
                  'stale': f.build(active, at=T0 + timedelta(hours=6))}
        draft = None
        for key, planned, unplanned, clarification, question in (
            ('draft_biscuit', (DraftPlannedItem('item_3', 'eaten', Decimal('2'), 'explicit_deterministic', '2 biscuits', '2 biscuits'),), (),
             DraftClarification('completion_required'), 'Anything else?'),
            ('draft_number', (DraftPlannedItem('item_3', 'eaten', None, None, 'biscuit', quantity_status='unresolved', unresolved_reason='missing_quantity'),), (),
             DraftClarification('missing_quantity', plan_item_id='item_3'), 'How many biscuits did you eat?'),
            ('draft_rolls', (DraftPlannedItem('item_1', 'eaten', Decimal('2'), 'explicit_deterministic', '2 rolls', '2 rolls'),), (),
             DraftClarification('completion_required'), 'Anything else?'),
            ('draft_identity', (), (DraftUnplannedItem('biscuit or sausage', '2', None, None, None, None, identity_status='unresolved', identity_unresolved_reason='ambiguous_food', quantity_status='unresolved', quantity_unresolved_reason='missing_quantity'),),
             DraftClarification('ambiguous_food', food_text='biscuit or sausage', quantity_text='2'), 'Did you mean biscuits or chicken breakfast sausages?'),
        ):
            draft, _ = f.state.save_meal_report_draft(
                chat_guid=CHAT, persisted_plan=active, current_draft=draft, planned_items=planned,
                unplanned_items=unplanned, clarifications=(clarification,), last_prompt=question,
                source_event_id=key, intent='meal_report', processed_at=T0 + timedelta(minutes=40))
            worlds[key] = f.build(active, at=T0 + timedelta(minutes=45), draft=draft)
        only_eggs = f.state.save_meal_plan(pin_fixture_plan(f.state, MealPlan(DAY, 1, (active.plan.items[1],))),
                                         created_at=T0 + timedelta(hours=1))
        worlds['only_eggs'] = f.build(only_eggs, at=T0 + timedelta(hours=2))
        potato = f.resolved('Baked Sweet Potatoes-Master')
        calibration = calibration_for(potato)
        display = calibration.render(Decimal('2')).natural_quantity_text
        pasta = f.resolved('Corn Spaghetti')
        visual_plan = f.state.save_meal_plan(pin_fixture_plan(f.state, MealPlan(DAY, 1, (
            PlannedMealItem(potato, Decimal('2'), display, presentation_binding=freeze_presentation(
                potato, Decimal('2'), display, PresentationKind.REVERSIBLE_CALIBRATED, calibration)),
            PlannedMealItem(pasta, Decimal('2'), 'about 2 scoop-sized portions', presentation_binding=freeze_presentation(
                pasta, Decimal('2'), 'about 2 scoop-sized portions', PresentationKind.DESCRIPTIVE_ONLY)),
        ))), created_at=T0 + timedelta(hours=2))
        worlds['visual'] = f.build(visual_plan, at=T0 + timedelta(hours=3))
        # Genuine ambiguity with two supplied, equally countable sausage foods.
        foods.extend([(menu_food(104, 'Chicken Breakfast Sausage'), 'Grill'),
                      (menu_food(106, 'Vegan Sausage Patties'), 'Plant Based')])
        f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY, 1, 'Breakfast', tuple(foods))),
                                        requested_start=DAY, requested_end=DAY,
                                        observed_at=T0 + timedelta(hours=3))
        worlds['ambiguous'] = f.build(f.state.load_meal_plan(visual_plan.plan_id), at=T0 + timedelta(hours=6))
        # Freeze all temporary state read-only after setup. Validation and model
        # execution cannot create intake, materialize foods, or edit drafts.
        f.catalog._connection.execute('PRAGMA query_only=ON')
        return f, worlds
    except BaseException:
        f.doCleanups()
        raise
