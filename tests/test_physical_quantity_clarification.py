"""Identity clarification carries physical amounts, never another recipe's serving ratio."""
from decimal import Decimal
from fractions import Fraction
import json
import unittest
from unittest.mock import patch

from tests.test_reportable_quantity import QuantityFixture,UNITS
from tests.test_semantic_continuity import decision,reference,quantity,stable
from tests.test_semantic_continuation import context,food
from tests.test_meal_report_world import CHAT


class PhysicalQuantityClarificationTests(unittest.TestCase):
    def fixture(self):
        f=QuantityFixture()
        with patch.dict(UNITS,{'other_weight':('Roasted Roots','3','Ounce'),
                              'other_volume':('Vegetable Stew','1','Cup')}):f.setUp()
        self.addCleanup(f.doCleanups);f.save('Scrambled Eggs');return f

    def seed(self,f,names=('Braised Vegetables','Roasted Roots'),amount='6',label='side'):
        def output(w):
            c=context(w)
            unit=food(c,names[0])['reportable_units'][0]['unit_id']
            return decision(c,[reference(c,['Scrambled Eggs'],planned='item_1',wording='eggs',
                q=quantity('as_recommended',None,text='the eggs')),
                reference(c,list(names),wording=label,q=quantity('presentation_unit',amount,unit,'the stated amount'))],scope='complete')
        f.runner.payload=output;f.send('The eggs and the stated amount of the side','seed')
        self.assertEqual(f.draft().unplanned_items[0].identity_status,'unresolved')
        return f.draft().unplanned_items[0].fact_id

    def clarify(self,f,name='Roasted Roots',kind='same_as_draft',repeat=False,label='side'):
        def output(w):
            c=context(w)
            q=quantity(kind,None,None,None)
            if repeat:
                old=food(c,'Braised Vegetables')['reportable_units'][0]['unit_id']
                q=quantity('presentation_unit','6',old,'6 ounces')
            return decision(c,[reference(c,[name],existing=stable(c,label),wording=name,
                q=q,operation='correction')],intent='clarification')
        f.runner.payload=output;return f.send(name,'clarify')

    def test_short_identity_answer_retains_six_ounces_and_revalidates_new_three_ounce_serving(self):
        f=self.fixture();fid=self.seed(f);self.clarify(f)
        p=f.store.pending(CHAT)[0];fact=p.payload['additional'][0]
        self.assertEqual(fact['fact_id'],fid)
        self.assertEqual(Decimal(fact['official_servings']),Decimal(2))
        self.assertEqual(Decimal(p.payload['planned'][0]['official_servings']),Decimal(2))
        self.assertFalse(f.f.intake())
        f.send('yes','approval');self.assertEqual(len(f.f.intake()),2)
        f.send('yes','approval');self.assertEqual(len(f.f.intake()),2)

    def test_explicit_restatement_cannot_reuse_old_recipe_conversion_factor(self):
        f=self.fixture();self.seed(f);self.clarify(f,repeat=True)
        fact=f.store.pending(CHAT)[0].payload['additional'][0]
        self.assertEqual(Decimal(fact['official_servings']),Decimal(2))
        self.assertNotEqual(Decimal(fact['official_servings']),Decimal('1.5'))
        proof=json.loads(fact['quantity_evidence_json'])
        self.assertEqual(proof['unit']['official_servings_per_unit'],{'numerator':'1','denominator':'3'})

    def test_same_quantity_clarification_works_for_standard_volumes(self):
        f=self.fixture();self.seed(f,('Tomato Soup','Vegetable Stew'),amount='1.5')
        self.clarify(f,'Vegetable Stew')
        self.assertEqual(Decimal(f.store.pending(CHAT)[0].payload['additional'][0]['official_servings']),Decimal('1.5'))

    def test_counts_and_serving_utensils_do_not_transfer(self):
        for names in [('Whole Rolls','Toasted Grain Sticks'),('Cottage Cheese','Vegetable Stew')]:
            with self.subTest(names=names):
                f=self.fixture();self.seed(f,names)
                self.clarify(f,names[1])
                self.assertFalse(f.store.pending(CHAT));self.assertFalse(f.f.intake())
                self.assertEqual(f.draft().unplanned_items[0].quantity_status,'unresolved')

    def test_unrelated_foreign_unit_is_not_authorized_by_an_existing_fact(self):
        f=self.fixture();self.seed(f);before=f.draft()
        def output(w):
            c=context(w);foreign=food(c,'Scrambled Eggs')['reportable_units'][0]['unit_id']
            return decision(c,[reference(c,['Roasted Roots'],existing=stable(c,'side'),
                q=quantity('presentation_unit','6',foreign,'6 ounces'),operation='correction')],intent='clarification')
        f.runner.payload=output;f.send('The clarified side','unrelated-unit')
        self.assertEqual(f.draft(),before);self.assertFalse(f.store.pending(CHAT));self.assertFalse(f.f.intake())
        diagnostic=f.f.catalog._connection.execute("SELECT error_code FROM meal_report_continuation_diagnostics WHERE source_event_id='unrelated-unit'").fetchone()
        self.assertIn('presentation_unit_not_owned',diagnostic[0])

    def test_new_claim_cannot_borrow_another_recipe_unit(self):
        f=self.fixture()
        def output(w):
            c=context(w);foreign=food(c,'Braised Vegetables')['reportable_units'][0]['unit_id']
            return decision(c,[reference(c,['Roasted Roots'],
                q=quantity('presentation_unit','6',foreign,'6 ounces'))],scope='complete')
        f.runner.payload=output;f.send('New side report','new-foreign-unit')
        self.assertFalse(f.store.pending(CHAT));self.assertFalse(f.f.intake())

    def test_explicit_quantity_uncertainty_is_not_replaced_by_saved_six_ounces(self):
        f=self.fixture();self.seed(f)
        def output(w):
            c=context(w)
            return decision(c,[reference(c,['Roasted Roots'],existing=stable(c,'side'),
                q=quantity('unspecified',None,None,'amount now unknown'),operation='correction')],intent='clarification')
        f.runner.payload=output;f.send('I cannot confirm the amount','uncertain')
        self.assertFalse(f.store.pending(CHAT));self.assertFalse(f.f.intake())
        self.assertEqual(f.draft().unplanned_items[0].quantity_status,'unresolved')

    def test_weight_does_not_become_volume(self):
        f=self.fixture();self.seed(f)
        self.clarify(f,'Vegetable Stew')
        self.assertFalse(f.store.pending(CHAT));self.assertFalse(f.f.intake())
