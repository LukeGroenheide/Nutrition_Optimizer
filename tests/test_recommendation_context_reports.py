"""Typed contextual amounts retain exact recommendation/proposal authority.

Controlled semantics test Python invariants; fresh-model checks are separately
retained in the field lab and are necessary to validate the prompt change.
"""
from decimal import Decimal
import unittest
from tests import test_semantic_continuation as workflow
from tests.test_semantic_continuity import decision, reference, quantity, stable
from tests.test_meal_report_world import CHAT


class RecommendationContextReportTests(unittest.TestCase):
    def setUp(self):
        self.flow = workflow.ContinuationTests()
        self.flow.setUp()
        self.addCleanup(self.flow.doCleanups)
        self.flow.f.save(*self.flow.f.fixture.active_plan().items)

    def report(self, world, *, egg_kind='as_recommended', scope='complete'):
        c = workflow.context(world)
        return decision(c, [
            reference(c, ['Cinnamon Rolls'], planned='item_1', q=quantity('count','1',None,'1 roll')),
            reference(c, ['Scrambled Eggs'], planned='item_2', q=quantity(egg_kind,None,None,'the eggs')),
            reference(c, ['Biscuit'], planned='item_3', q=quantity('as_recommended',None,None,'the biscuits')),
        ], scope=scope)

    def test_mixed_explicit_and_recommended_amounts_only_freeze_until_approval(self):
        self.flow.runner.payload = self.report
        self.flow.send('I had 1 roll, the eggs, and the biscuits', 'mixed-report')
        proposal = self.flow.store.pending(CHAT)[0]
        self.assertEqual([Decimal(f['official_servings']) for f in proposal.payload['planned']],
                         [Decimal('1'), Decimal('2'), Decimal('2')])
        self.assertFalse(self.flow.f.intake())
        calls = len(self.flow.runner.calls)
        self.flow.send('I had 1 roll, the eggs, and the biscuits', 'mixed-report')
        self.assertEqual(len(self.flow.runner.calls), calls)
        self.assertEqual(len(self.flow.store.pending(CHAT)), 1)
        self.flow.send('yes', 'approve-mixed')
        self.assertEqual([e.official_servings for e in self.flow.f.intake()],
                         [Decimal('1'), Decimal('2'), Decimal('2')])
        self.assertEqual(len(self.flow.runner.calls), calls)

    def test_explicit_uncertainty_is_not_filled_in_by_python(self):
        self.flow.runner.payload = lambda w:self.report(w, egg_kind='unspecified')
        self.flow.send('I had 1 roll and the biscuits, but I am not sure how much eggs', 'uncertain')
        self.assertFalse(self.flow.store.pending(CHAT))
        self.assertFalse(self.flow.f.intake())
        eggs = next(f for f in self.flow.draft().planned_items if f.plan_item_id=='item_2')
        self.assertIsNone(eggs.official_servings)

    def test_existing_reduced_quantity_survives_contextual_restatement(self):
        def seed(world):
            c=workflow.context(world)
            return decision(c,[reference(c,['Scrambled Eggs'],planned='item_2',
                q=quantity('recommendation_relative','1/2',None,'half the recommended eggs'))],scope='partial')
        self.flow.runner.payload=seed
        self.flow.send('So far I ate half the recommended eggs', 'half-seed')
        original_proof=self.flow.draft().planned_items[0].quantity_evidence_json
        def restate(world):
            c=workflow.context(world)
            return decision(c,[reference(c,['Scrambled Eggs'],existing=stable(c,'Scrambled Eggs'),
                planned='item_2',q=quantity('same_as_draft',None,None,'the eggs'))],scope='complete')
        self.flow.runner.payload=restate
        self.flow.send('I had the eggs. That is all.', 'restate')
        fact=self.flow.store.pending(CHAT)[0].payload['planned'][0]
        self.assertEqual(Decimal(fact['official_servings']),Decimal('1'))
        self.assertEqual(fact['quantity_evidence_json'],original_proof)
        self.assertFalse(self.flow.f.intake())

    def test_nonrecommended_food_without_amount_stays_unresolved(self):
        def report(world):
            c=workflow.context(world)
            return decision(c,[reference(c,['Chicken Breakfast Sausage'],
                q=quantity('unspecified',None,None,'the sausage'))],scope='complete')
        self.flow.runner.payload=report
        self.flow.send('I also had the sausage', 'nonrecommended')
        self.assertFalse(self.flow.store.pending(CHAT))
        self.assertFalse(self.flow.f.intake())
        self.assertIsNone(self.flow.draft().unplanned_items[0].official_servings)
