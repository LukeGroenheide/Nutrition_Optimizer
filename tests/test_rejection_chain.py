"""Meal-scoped rejection history prevents replacement loops without global bans."""
from decimal import Decimal
import unittest

from nutrition_optimizer.application import MealRecommendationOrchestrator,MealRecommendationReplacementUnavailableError
from nutrition_optimizer.meal_report import MealPlan,PlannedMealItem
from tests.catalog_plan_fixture import pin_fixture_plan
from tests import test_meal_recommendation_replacement as fixtures


class RejectionChainTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.MealRecommendationReplacementTests();self.f.setUp();self.addCleanup(self.f.doCleanups)

    def test_repeated_rejections_do_not_reintroduce_an_earlier_food(self):
        first=self.f._replace(source_event_id='no-pork').replacement_dispatch.persisted_plan
        added=next(i for i in first.plan.items if i.display_name in {'Chicken','Beans'})
        second=self.f._replace(source_event_id='no-new-protein',item_ids=(first.plan.item_id(added),)).replacement_dispatch.persisted_plan
        names=self.f._identity_names(second.plan)
        self.assertNotIn('Pork',names);self.assertNotIn(added.display_name,names)
        self.assertEqual(len(self.f.state.rejected_meal_source_identities(second.plan_id)),2)
        last=next(i for i in second.plan.items if i.display_name in {'Chicken','Beans'})
        with self.assertRaises(MealRecommendationReplacementUnavailableError):
            MealRecommendationOrchestrator(self.f.catalog).prepare_replacement(second,(second.plan.item_id(last),),whole_meal=False,targets=fixtures.targets())
        self.assertEqual(self.f.state.load_meal_plan(second.plan_id).status,'active')
        self.assertEqual(self.f._counts(),(0,0))

    def test_legacy_reintroduced_food_is_not_retained_on_the_next_replacement(self):
        first=self.f._replace(source_event_id='no-pork').replacement_dispatch.persisted_plan
        protein=next(i for i in first.plan.items if i.display_name in {'Chicken','Beans'})
        legacy=self.f.state.save_replacement_meal_plan(first,
            pin_fixture_plan(self.f.state,self.f.old_plan),source_event_id='legacy-reintroduction',
            chat_guid=fixtures.CHAT_GUID,rejected_plan_item_ids=(first.plan.item_id(protein),),
            whole_meal=False,reply_text='Legacy recommendation').persisted_plan
        rice=next(i for i in legacy.plan.items if i.display_name=='Rice')
        result=self.f._replace(source_event_id='no-rice',item_ids=(legacy.plan.item_id(rice),)).replacement_dispatch.persisted_plan
        self.assertNotIn('Pork',self.f._identity_names(result.plan))
        self.assertNotIn(protein.display_name,self.f._identity_names(result.plan))
        self.assertEqual(self.f._counts(),(0,0))

    def test_history_does_not_cross_to_another_meal(self):
        self.f._replace(source_event_id='no-pork')
        plan=MealPlan(fixtures.DAY,3,(PlannedMealItem(self.f._resolved('Dinner Chicken',meal=3),Decimal(1),'one portion'),))
        saved=self.f.state.save_meal_plan(pin_fixture_plan(self.f.state,plan))
        self.assertFalse(self.f.state.rejected_meal_source_identities(saved.plan_id))

    def test_explicit_positive_request_can_restore_a_previously_rejected_food(self):
        first=self.f._replace(source_event_id='no-pork').replacement_dispatch.persisted_plan
        prepared=MealRecommendationOrchestrator(self.f.catalog).prepare_requested_replacement(
            first,(self.f._resolved('Pork'),),whole_meal=False,targets=fixtures.targets())
        self.assertIn('Pork',{i.record.name for i in prepared.recommendation.items})
        restored=self.f._preparer().prepare_requested(prior_plan_id=first.plan_id,
            requested_foods=(self.f._resolved('Pork'),),whole_meal=False,source_event_id='want-pork-back',
            chat_guid=fixtures.CHAT_GUID).persisted_plan
        pork=self.f._resolved('Pork').source_identifier
        self.assertNotIn((pork.kind,pork.value),self.f.state.rejected_meal_source_identities(restored.plan_id))
