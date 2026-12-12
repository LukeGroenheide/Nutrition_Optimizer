"""Explicit food preferences constrain recommendations, not food interpretation."""
from dataclasses import replace
from datetime import date
import unittest

from nutrition_optimizer.personal_foods import is_personally_excluded
from nutrition_optimizer.nutrition.models import SourceIdentifier
from nutrition_optimizer.nutrition import DailyLedger
from nutrition_optimizer.meal_optimizer import LocalMealOptimizer
from tests.test_meal_optimizer import record,occurrence,targets


class PersonalFoodExclusionTests(unittest.TestCase):
    def test_requested_dish_and_existing_preferences_are_excluded(self):
        for name in ('Jackfruit BBQ','JACKFRUIT BBQ','Jackfruit-BBQ',
                     'Vegan Sausage Patties','Veggie Breakfast Sausage',"Vegan Scrambled 'Eggs'",'JUST Egg','Plant-Based Egg Substitute'):
            with self.subTest(name=name):self.assertTrue(is_personally_excluded(record(name)))

    def test_no_blanket_vegetarian_jackfruit_or_pork_ban(self):
        for name in ('BBQ Pulled Pork','Jackfruit Curry','Fresh Jackfruit','Cheese Pizza',
                     'Roasted Sweet Potatoes','Chicken Nuggets','Beef Bolognese',
                     'Pork Sausage Patties','Scrambled Eggs'):
            with self.subTest(name=name):self.assertFalse(is_personally_excluded(record(name)))

    def test_authoritative_identity_survives_renaming_but_is_provider_scoped(self):
        r=record('Renamed barbecue dish')
        identity=SourceIdentifier('component','7:181:75037')
        r=replace(r,provenance=replace(r.provenance,provider='FDMealPlanner',identifiers=(identity,)))
        self.assertTrue(is_personally_excluded(r))
        self.assertFalse(is_personally_excluded(replace(r,provenance=replace(r.provenance,provider='other'))))
        self.assertFalse(is_personally_excluded(replace(r,provenance=replace(r.provenance,
            identifiers=(SourceIdentifier('component','7:181:99999'),)))))

    def test_real_optimizer_cannot_select_the_banned_dish(self):
        class Menu:
            def list_current_meal_occurrences(self,service_date,meal=None):
                return (occurrence(1,record('Jackfruit BBQ'),meal='lunch'),
                        occurrence(2,record('BBQ Pulled Pork'),meal='lunch'))
        result=LocalMealOptimizer(Menu()).optimize_meal(date(2026,8,25),'lunch',targets(),DailyLedger())
        self.assertEqual([i.record.name for i in result.items],['BBQ Pulled Pork'])
        self.assertEqual(result.diagnostics.candidate_occurrences,1)

    def test_selected_dishes_and_all_retained_recipe_identities_are_excluded(self):
        from nutrition_optimizer.personal_foods import _EXCLUDED_MENU_DISHES
        self.assertEqual(len(_EXCLUDED_MENU_DISHES),32)  # Prior dishes plus seven tofu dishes.
        for name,identities in _EXCLUDED_MENU_DISHES.items():
            with self.subTest(name=name):
                self.assertTrue(is_personally_excluded(record(name)))
                for identity in identities:
                    r=record('Renamed menu item')
                    r=replace(r,provenance=replace(r.provenance,provider='FDMealPlanner',
                        identifiers=(SourceIdentifier('component',identity),)))
                    self.assertTrue(is_personally_excluded(r))
        self.assertTrue(is_personally_excluded(record('Vegetarian Pot Pie')))
        self.assertTrue(is_personally_excluded(record('Plant Based General Tso’s Chicken')))

    def test_tofu_dishes_are_excluded_in_real_optimizer(self):
        tofu=('Dashi Sesame Ginger Roasted Tofu','Green Curried Tofu',
              'Hunan Tofu with Shiitake Mushrooms','Pan Seared Chesapeake Tofu and Tomatoes',
              'Sesame Broccoli and Tofu','Tofu Sofritas','Vegan Mapo Tofu',
              'Tofu','New Spicy Tofu Bowl')
        class Menu:
            def __init__(self,name):self.name=name
            def list_current_meal_occurrences(self,service_date,meal=None):
                return (occurrence(1,record(self.name),meal='lunch'),
                        occurrence(2,record('Roast Chicken'),meal='lunch'))
        for name in tofu:
            with self.subTest(name=name):
                self.assertTrue(is_personally_excluded(record(name)))
                result=LocalMealOptimizer(Menu(name)).optimize_meal(date(2026,8,25),'lunch',targets(),DailyLedger())
                self.assertEqual([i.record.name for i in result.items],['Roast Chicken'])
