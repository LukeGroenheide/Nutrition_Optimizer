"""Partial knowledge stays attached to its food across identity clarifications."""
from decimal import Decimal
from fractions import Fraction
import json
import unittest
from unittest.mock import patch

from tests.test_semantic_continuity import ContinuityFixture, decision, reference, quantity, stable
from tests.test_semantic_continuation import context
from tests.test_meal_report_world import CHAT


class UncertainFoodReportsTests(unittest.TestCase):
    def setUp(self):
        self.f=ContinuityFixture();self.f.setUp();self.addCleanup(self.f.doCleanups)

    def seed(self):
        def output(w):
            c=context(w)
            return decision(c,[
                reference(c,['Grilled Chicken'],wording='chicken',q=quantity('measure','12','oz','12 oz')),
                reference(c,['Steamed Vegetables','Roasted Vegetables'],wording='vegetables',q=quantity('measure','4','oz','4 oz')),
                reference(c,['Tomato Soup','Vegetable Soup'],wording='soup',q=quantity('measure','5','oz','5 oz')),
            ],scope='partial')
        self.f.runner.payload=output
        return self.f.send('I ate 12 oz chicken, 4 oz vegetables, 5 oz soup','report')

    def test_two_uncertain_identities_keep_independent_amounts_and_resolved_food(self):
        reply=self.seed();draft=self.f.draft()
        self.assertEqual(len(draft.unplanned_items),3)
        self.assertIn('Grilled Chicken — 12 oz',reply)
        self.assertIn('not logged yet',reply)
        self.assertIn('4 oz',reply);self.assertIn('5 oz',reply)
        self.assertIn('Steamed Vegetables',reply);self.assertIn('Roasted Vegetables',reply)
        self.assertFalse(self.f.f.intake());self.assertFalse(self.f.store.pending(CHAT))
        ids=[f.fact_id for f in draft.unplanned_items]
        for name,selected,amount in [('soup','Tomato Soup','5 oz'),('vegetables','Steamed Vegetables','4 oz')]:
            def output(w,name=name,selected=selected):
                c=context(w)
                return decision(c,[reference(c,[selected],existing=stable(c,name),wording=name,
                    q=quantity('same_as_draft',None,None,None))],intent='clarification')
            self.f.runner.payload=output
            self.f.send(selected)
            draft=self.f.draft()
            self.assertEqual([f.fact_id for f in draft.unplanned_items],ids)
            fact=next(f for f in draft.unplanned_items if f.food and f.food.record.name==selected)
            self.assertEqual(fact.quantity_text,amount)
            self.assertEqual(fact.quantity_status,'resolved')
        self.f.runner.payload=lambda w:decision(context(w),intent='completion',scope='complete')
        self.f.send('That’s all','complete')
        p=self.f.store.pending(CHAT)[0]
        ratios=[json.loads(x['quantity_evidence_json'])['exact_official_servings'] for x in p.payload['additional']]
        self.assertEqual([Fraction(int(x['numerator']),int(x['denominator'])) for x in ratios],
            [Fraction(4),Fraction(4,3),Fraction(5,3)])
        self.assertFalse(self.f.f.intake())
        self.f.send('yes','approve');self.f.send('yes','approve')
        self.assertEqual(len(self.f.f.intake()),3)

    def test_unknown_identity_keeps_quantity_and_other_food(self):
        def output(w):
            c=context(w)
            return decision(c,[reference(c,['Grilled Chicken'],wording='chicken',q=quantity('measure','12','oz','12 oz')),
                reference(c,[],wording='unidentified side',q=quantity('measure','7','oz','7 oz'))],scope='complete')
        self.f.runner.payload=output;self.f.send('Chicken and an unidentified side','unknown')
        d=self.f.draft()
        self.assertEqual(len(d.unplanned_items),2)
        unknown=next(x for x in d.unplanned_items if x.identity_status=='unresolved')
        self.assertEqual(unknown.quantity_text,'7 oz')
        self.assertFalse(self.f.f.intake());self.assertFalse(self.f.store.pending(CHAT))

    def test_empty_report_asks_for_content_instead_of_more_food(self):
        self.f.runner.payload=lambda w:decision(context(w),intent='new_report')
        reply=self.f.send('Reporting what I ate','meta')
        self.assertIn('What foods did you eat',reply)
        self.assertNotIn('Anything else',reply)
        self.f.runner.payload=lambda w:decision(context(w),intent='completion',scope='complete')
        reply=self.f.send('That’s all','empty-complete')
        self.assertNotIn('Anything else',reply)
        self.assertFalse(self.f.store.pending(CHAT));self.assertFalse(self.f.f.intake())


class PhysicalUnitMismatchTests(unittest.TestCase):
    def fixture(self):
        from tests.test_reportable_quantity import QuantityFixture, UNITS
        f=QuantityFixture()
        with patch.dict(UNITS,{'volume':('Garden Stew','0.5','Cup')}):f.setUp()
        self.addCleanup(f.doCleanups);f.save('Scrambled Eggs')
        return f

    def report(self,f,kind,value,text):
        from tests.test_semantic_continuation import food
        def output(w):
            c=context(w);unit=food(c,'Garden Stew')['reportable_units'][0]['unit_id']
            return decision(c,[reference(c,['Garden Stew'],wording='stew',
                q=quantity(kind,value,unit,text))],scope='complete')
        f.runner.payload=output
        return f.send('I had the stated amount of stew')

    def test_weight_cannot_become_owned_volume_for_either_model_kind(self):
        for kind in ('measure','presentation_unit'):
            with self.subTest(kind=kind):
                f=self.fixture();reply=self.report(f,kind,'4','4 oz')
                fact=f.draft().unplanned_items[0]
                self.assertEqual(fact.quantity_text,'4 oz')
                self.assertEqual(fact.quantity_status,'unresolved')
                self.assertIsNone(fact.official_servings)
                self.assertIn('4 oz',reply);self.assertIn('Cup',reply)
                self.assertFalse(f.store.pending(CHAT));self.assertFalse(f.f.intake())

    def test_actual_volume_and_exact_standard_volume_conversion_still_work(self):
        for value,text,expected in [('4','4 cups',Decimal(8)),('8','8 tablespoons',Decimal(1))]:
            with self.subTest(text=text):
                f=self.fixture();self.report(f,'presentation_unit',value,text)
                p=f.store.pending(CHAT)[0]
                self.assertEqual(Decimal(p.payload['additional'][0]['official_servings']),expected)
                self.assertFalse(f.f.intake())

    def test_plain_volume_fragments_have_portable_unit_names(self):
        from nutrition_optimizer.standard_volume import literal_measure
        from nutrition_optimizer.meal_report_whole_message import SemanticQuantity
        for text,unit in [('4 cups','cup'),('8 tablespoons','tablespoon'),('2 fl. oz.','fluid ounce')]:
            q=literal_measure(SemanticQuantity(kind='measure',value='4',unit='cup',text=text))
            self.assertEqual(q.unit,unit)
