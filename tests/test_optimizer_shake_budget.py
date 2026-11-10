"""Budget policy at real SQLite boundaries, independently of model answers."""
from datetime import timedelta
from decimal import Decimal
import unittest
from nutrition_optimizer.earlier_meals import require_resolved,EarlierMealUnresolvedError,request_resolution
from tests import test_shake_intake_v14 as fixtures
from tests.test_food_resolution import component,mapped,menu_day


class OptimizerBudgetTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.ShakeIntakeV14Tests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.state=self.f.state

    def test_confirmed_shake_is_extra_and_does_not_reduce_food_budget(self):
        food=component(101,'Eggs');food.update(dietaryFiber='3',dietaryFiberUOM='g')
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(fixtures.DAY,1,'Breakfast',((food,'Grill'),))),requested_start=fixtures.DAY,requested_end=fixtures.DAY,observed_at=fixtures.NOW+timedelta(seconds=1))
        plan,_=self.f._applied(1,'Eggs')
        self.state.claim_shake_reminder(plan.plan_id,fixtures.CHAT)
        base=self.state.load_optimizer_ledger(fixtures.DAY).total_consumed_nutrients
        self.state.resolve_shake(fixtures.DAY,'breakfast_shake',fixtures.CHAT,'confirmed',confirmed=True)
        ledger=self.state.load_optimizer_ledger(fixtures.DAY)
        self.assertEqual(ledger.total_consumed_nutrients,base)
        self.assertEqual(ledger.total_consumed_nutrients.dietary_fiber_g,Decimal('3'))
        actual=self.state.load_actual_daily_nutrients(fixtures.DAY)
        self.assertEqual(actual.calories_kcal,base.calories_kcal+580)
        self.assertIsNone(actual.dietary_fiber_g)
        from dataclasses import replace
        from nutrition_optimizer.nutrition import DailyMinimums
        from nutrition_optimizer.meal_optimizer import LocalMealOptimizer
        targets=replace(fixtures.TARGETS,minimums=DailyMinimums(Decimal('38')))
        recommendation=LocalMealOptimizer(self.f.catalog).optimize_meal(fixtures.DAY,1,targets,ledger)
        self.assertNotEqual(recommendation.diagnostics.outcome,'unknown_current_balance')
        before=LocalMealOptimizer(self.f.catalog).optimize_meal(fixtures.DAY,1,targets,self.state.load_daily_ledger(fixtures.DAY))
        self.assertEqual(recommendation,before)
        item=self.state.get_daily_intake(fixtures.DAY)[0].as_ledger_entry()
        added=ledger.add_entry(item).total_consumed_nutrients
        self.assertEqual(added.calories_kcal,base.calories_kcal*2)
        self.assertEqual(added.dietary_fiber_g,Decimal('6'))
        self.assertEqual(self.state.load_daily_ledger(fixtures.DAY).total_consumed_nutrients,base)

    def test_delivered_unconfirmed_meal_blocks_but_confirmed_meal_does_not(self):
        from tests.catalog_plan_fixture import pin_fixture_plan
        from nutrition_optimizer.food_resolution import LocalFDFoodResolver,FoodResolutionRequest
        from nutrition_optimizer.meal_report import MealPlan,PlannedMealItem,ReconciledMealReport,ProposedEatenMealItem
        breakfast=component(101,'Eggs');breakfast.update(recipePortionSizeUnit='Each',dietaryFiber='2',dietaryFiberUOM='g')
        lunch=component(201,'Chicken');lunch.update(recipePortionSizeUnit='Each',dietaryFiber='2',dietaryFiberUOM='g')
        self.f.catalog.synchronize_fd_refresh(mapped(
            menu_day(fixtures.DAY,1,'Breakfast',((breakfast,'Grill'),)),
            menu_day(fixtures.DAY,2,'Lunch',((lunch,'Grill'),))),
            requested_start=fixtures.DAY,requested_end=fixtures.DAY,observed_at=fixtures.NOW+timedelta(seconds=1))
        food=LocalFDFoodResolver(self.f.catalog).resolve(FoodResolutionRequest('Eggs',fixtures.DAY,meal=1))
        plan=pin_fixture_plan(self.state,MealPlan(fixtures.DAY,1,(PlannedMealItem(food,Decimal('1'),'one serving'),)))
        saved=self.state.save_scheduled_meal_plan(plan)
        require_resolved(self.state,fixtures.DAY,2)  # Not delivered: no user obligation.
        dispatch=self.state.load_scheduled_recommendation_dispatch_for_plan(saved.plan_id)
        self.assertTrue(self.state.claim_scheduled_recommendation_delivery(dispatch))
        self.state.mark_scheduled_recommendation_delivered(dispatch)
        with self.assertRaises(EarlierMealUnresolvedError):
            self.state.load_optimizer_ledger(fixtures.DAY,2)
        from nutrition_optimizer.application import MealRecommendationOrchestrator
        from nutrition_optimizer.application_clock import NutritionApplicationClock
        from nutrition_optimizer.recommendation_scheduler import RecommendationScheduler
        from tests.test_recommendation_scheduler import FakeSender
        sender=FakeSender()
        clock=NutritionApplicationClock(lambda:fixtures.NOW+timedelta(minutes=30))
        scheduler=RecommendationScheduler(self.state,clock=clock,
            recommendation_preparer=MealRecommendationOrchestrator(self.f.catalog,clock=clock),
            target_loader=lambda:fixtures.TARGETS,outbound_sender=sender,chat_guid=fixtures.CHAT)
        for _ in range(2):
            result=scheduler.run_once()
            self.assertEqual(next(d for d in result.decisions if d.opportunity.meal_id==2).diagnostic_reason,'earlier_meal_unresolved')
        self.assertEqual(len(sender.calls),1)
        self.assertIsNone(self.state.load_active_meal_plan(fixtures.DAY,2))
        report=ReconciledMealReport(plan,(ProposedEatenMealItem(plan.items[0],Decimal('1'),
            'explicit_deterministic','one serving'),),(),(),(),())
        self.state.apply_reconciled_meal_report(saved,report,source_event_id='resolved-earlier',recorded_at=fixtures.NOW)
        require_resolved(self.state,fixtures.DAY,2)
        result=scheduler.run_once()
        self.assertEqual(next(d for d in result.decisions if d.opportunity.meal_id==2).outcome,'dispatched',str(result))

    def test_resolution_prompt_is_not_repeated_after_uncertain_delivery(self):
        class Sender:
            calls=0
            def send_text(self,*args,**kwargs):
                self.calls+=1
                raise TimeoutError()
        sender=Sender()
        for _ in range(2):request_resolution(self.state,sender,fixtures.CHAT,fixtures.DAY,'lunch','Resolve breakfast',fixtures.NOW)
        self.assertEqual(sender.calls,1)
        self.assertEqual(self.state._connection().execute('SELECT status FROM meal_resolution_prompts').fetchone()[0],'sending')
