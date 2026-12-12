"""Priority changes presentation only and survives real SQLite reloads."""
from dataclasses import replace
from decimal import Decimal
import sqlite3
import unittest

from nutrition_optimizer.meal_optimizer import MealOptimizationPolicy,NutrientObjectiveWeights,RecommendedMealItem
from nutrition_optimizer.nutrition import DailyTargets,NutrientProfile,add_nutrients,calculate_daily_balance
from nutrition_optimizer.recommendation_priority import priorities
from nutrition_optimizer.recommendation_rendering import format_meal_message,render_meal_recommendation
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from tests import test_recommendation_rendering as rendering
from tests import test_meal_recommendation_replacement as replacement


class PriorityTests(unittest.TestCase):
    def recommendation(self,weight='protein_g',consumed=None):
        items=[]
        for i,(name,cal,p,c,f) in enumerate([('Protein','200','40','0','0'),('Starch','240','0','60','0'),('Fat','180','0','0','20')],1):
            rec=replace(rendering.record(name,unit='Ounce',source_value=str(i)),
                nutrients=NutrientProfile(*(Decimal(x) for x in (cal,p,c,f,'0','0'))))
            occ=rendering.occurrence(i,rec)
            items.append(RecommendedMealItem(occ,rec,Decimal(1)))
        r=rendering.recommendation(*items)
        total=add_nutrients(*(i.nutrition_contribution for i in items))
        prior=consumed or NutrientProfile(*(Decimal(0) for _ in range(6)))
        return replace(r,projected_meal_nutrition=total,projected_daily_total=add_nutrients(prior,total),
            projected_balance=calculate_daily_balance(r.projected_balance.targets,add_nutrients(prior,total)),
            objective_policy=replace(MealOptimizationPolicy(),weights=replace(NutrientObjectiveWeights(),**{weight:Decimal(10)})))

    def test_priority_uses_configured_objective_and_changes_with_nutrient_need(self):
        a=priorities(self.recommendation('protein_g'));b=priorities(self.recommendation('carbohydrates_g'))
        self.assertEqual(a[0][0],'high');self.assertEqual(b[1][0],'high')
        self.assertNotEqual(a,b)

    def test_missing_policy_does_not_invent_legacy_labels(self):
        r=self.recommendation();self.assertEqual(priorities(replace(r,objective_policy=None)),((None,None),)*3)

    def test_non_improving_food_is_not_high_priority(self):
        r=self.recommendation('protein_g',NutrientProfile(Decimal(1000),Decimal(150),Decimal(0),Decimal(0),Decimal(0),Decimal(0)))
        self.assertEqual(priorities(r)[0][0],'low')
        self.assertEqual(priorities(r)[1][0],'high')

    def test_priorities_persist_without_changing_foods_quantities_or_bindings(self):
        f=replacement.MealRecommendationReplacementTests();f.setUp();self.addCleanup(f.doCleanups)
        outcome=f._replace();saved=outcome.replacement_dispatch.persisted_plan
        self.assertTrue(all(i.priority is not None for i in saved.plan.items))
        before=[(i.food,i.recommended_official_servings,i.presentation_binding) for i in saved.plan.items]
        text=format_meal_message(saved.plan);self.assertIn('priority: high',text)
        with OfficialNutritionCatalog(f.path,read_only=True) as catalog:
            loaded=DurableMealState(catalog).load_meal_plan(saved.plan_id)
            self.assertEqual(format_meal_message(loaded.plan),text)
            self.assertEqual([(i.food,i.recommended_official_servings,i.presentation_binding) for i in loaded.plan.items],before)
        with self.assertRaises(sqlite3.IntegrityError):
            f.catalog._connection.execute('UPDATE meal_plan_item_priorities SET label=\'low\' WHERE plan_id=?',(saved.plan_id,))
        f.catalog._connection.rollback()
        self.assertEqual(f._counts(),(0,0))
