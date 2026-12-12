"""Explanations use actual objective terms and preserve frozen meal authority."""
from dataclasses import replace
from decimal import Decimal as D
import sqlite3
import unittest

from nutrition_optimizer.meal_optimizer import _objective, MealOptimizationPolicy
from nutrition_optimizer.nutrition import DailyTargets, DailyMinimums, NutrientProfile, add_nutrients, calculate_daily_balance
from nutrition_optimizer.recommendation_priority import priority_details, priorities
from nutrition_optimizer.recommendation_rendering import format_meal_message
from nutrition_optimizer.meal_report_proposal import _plan_dependency
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from tests import test_recommendation_priority as fixtures
from tests import test_meal_recommendation_replacement as replacements
from tests import test_recommendation_rendering as rendering


class PriorityExplanationTests(unittest.TestCase):
    def recommendation(self,*args,**kwargs):
        return fixtures.PriorityTests().recommendation(*args,**kwargs)

    def fiber(self,consumed_fiber=0,minimum=38,missing=False):
        r=self.recommendation('dietary_fiber_g')
        items=[]
        for i,item in enumerate(r.items):
            record=replace(item.record,nutrients=replace(item.record.nutrients,
                dietary_fiber_g=None if missing else D(20 if i==1 else 0)))
            items.append(replace(item,record=record,occurrence=rendering.occurrence(i+1,record)))
        items=tuple(items)
        total=add_nutrients(*(i.nutrition_contribution for i in items))
        prior=NutrientProfile(D(0),D(0),D(0),D(0),D(0),D(consumed_fiber))
        targets=replace(r.projected_balance.targets,minimums=DailyMinimums(D(minimum) if minimum is not None else None))
        return replace(r,items=items,projected_meal_nutrition=total,projected_daily_total=add_nutrients(prior,total),
            projected_balance=calculate_daily_balance(targets,add_nutrients(prior,total)))

    def test_reason_tracks_weighted_need_and_never_invents_a_met_fiber_gap(self):
        self.assertIn('protein gap',priority_details(self.recommendation('protein_g'))[0][2])
        self.assertIn('carb gap',priority_details(self.recommendation('carbohydrates_g'))[1][2])
        self.assertIn('fiber gap',priority_details(self.fiber())[1][2])
        self.assertTrue(all('fiber' not in x[2] for x in priority_details(self.fiber(consumed_fiber=38))))

    def test_missing_fiber_authority_or_goal_never_gets_a_fiber_explanation(self):
        details=priority_details(self.fiber(minimum=None,missing=True))
        self.assertTrue(all('fiber' not in reason for _,_,reason in details))
        self.assertEqual(priority_details(replace(self.recommendation(),objective_policy=None)),((None,None,None),)*3)

    def test_low_priority_is_neutral_when_a_food_does_not_improve_target_fit(self):
        r=self.recommendation('protein_g',NutrientProfile(D(1000),D(150),D(0),D(0),D(0),D(0)))
        label,score,reason=priority_details(r)[0]
        self.assertEqual(label,'low');self.assertLessEqual(score,0)
        self.assertNotIn('protein gap',reason)
        self.assertLess(len(reason),100)
        self.assertEqual(tuple((a,b) for a,b,_ in priority_details(r)),priorities(r))

    def test_original_optimizer_scores_are_unchanged_by_term_extraction(self):
        targets=DailyTargets(D(3200),D(125),D(450),D(100),minimums=DailyMinimums(D(38)))
        # Golden values captured from the installed, unmodified pre-feature optimizer.
        cases=[((0,0,0,0,0,0),(800,30,100,20,0,8),'0.25',3,'0.1488274853801169590643274854'),
               ((1500,80,200,50,0,20),(1100,40,180,35,0,12),'0.6',2,'0.4554833333333333333333333333'),
               ((3400,140,480,110,0,42),(200,10,20,5,0,0),'1',1,'0.4245972222222222222222222222')]
        for consumed,meal,stage,count,expected in cases:
            with self.subTest(consumed=consumed):
                balance=calculate_daily_balance(targets,NutrientProfile(*(D(x) for x in consumed)))
                self.assertEqual(_objective(NutrientProfile(*(D(x) for x in meal)),balance,targets,D(stage),
                    MealOptimizationPolicy(),item_count=count),D(expected))

    def test_reasons_survive_file_reopen_and_are_immutable_without_touching_bindings(self):
        f=replacements.MealRecommendationReplacementTests();f.setUp();self.addCleanup(f.doCleanups)
        saved=f._replace().replacement_dispatch.persisted_plan
        self.assertTrue(all(x.priority_reason for x in saved.plan.items))
        text=format_meal_message(saved.plan)
        self.assertIn('priority: high — ',text)
        baseline=_plan_dependency(saved)
        changed=replace(saved,plan=replace(saved.plan,items=tuple(replace(x,priority_reason='another explanation') for x in saved.plan.items)))
        self.assertEqual(_plan_dependency(changed),baseline)
        with OfficialNutritionCatalog(f.path,read_only=True) as cat:
            restored=DurableMealState(cat).load_meal_plan(saved.plan_id)
            self.assertEqual(restored.plan.items,saved.plan.items)
            self.assertEqual(format_meal_message(restored.plan),text)
        with self.assertRaises(sqlite3.IntegrityError):
            f.catalog._connection.execute("UPDATE meal_plan_item_priority_reasons SET reason='changed'")
        f.catalog._connection.rollback()
        self.assertEqual(f._counts(),(0,0))

    def test_legacy_priority_rows_load_without_creating_or_inventing_reasons(self):
        f=replacements.MealRecommendationReplacementTests();f.setUp();self.addCleanup(f.doCleanups)
        saved=f._replace().replacement_dispatch.persisted_plan
        # Rehearse an old database layout; production never drops or backfills this metadata.
        with f.catalog._connection:f.catalog._connection.execute('DROP TABLE meal_plan_item_priority_reasons')
        with OfficialNutritionCatalog(f.path,read_only=True) as cat:
            restored=DurableMealState(cat).load_meal_plan(saved.plan_id)
            self.assertTrue(all(x.priority and x.priority_reason is None for x in restored.plan.items))
            self.assertNotIn('helps close',format_meal_message(restored.plan))
