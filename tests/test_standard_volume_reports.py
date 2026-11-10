"""Standard volumes use native source units, exact proof and normal confirmation."""
from decimal import Decimal
from fractions import Fraction
import json
import unittest
from unittest.mock import patch

from tests.test_reportable_quantity import QuantityFixture,UNITS
from tests.test_semantic_continuity import decision,reference,quantity,stable
from tests.test_semantic_continuation import context
from tests.test_meal_report_world import CHAT
from nutrition_optimizer.quantity_units import authoritative_decimal
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore


class StandardVolumeReportTests(unittest.TestCase):
    def fixture(self,name):
        f=QuantityFixture()
        with patch.dict(UNITS,{
            'fluid_sauce':('Herb Sauce','4','Fluid Ounce'),
            'volume_stew':('Vegetable Stew','1','Cup'),
        }):f.setUp()
        self.addCleanup(f.doCleanups)
        f.save(name)
        return f

    def test_standard_volume_matrix_preserves_exact_proof_through_restart_and_approval(self):
        for name,value,unit,expected in (
            ('Herb Sauce','1.5','cup',Fraction(3)),
            ('Tomato Soup','8','fluid ounces',Fraction(2)),
            ('Tomato Soup','3','tablespoons',Fraction(3,8)),
            ('Fruit Spread','6','teaspoons',Fraction(1)),
            ('Herb Sauce','1','tsp',Fraction(1,24)),
        ):
            with self.subTest(food=name,value=value,unit=unit):
                f=self.fixture(name)
                f.output(name,quantity('measure',value,unit,'the stated amount'))
                f.send('I had the stated amount. That is all.','volume-report')
                p=f.store.pending(CHAT)[0];fact=p.payload['planned'][0]
                proof=json.loads(fact['quantity_evidence_json'])
                self.assertEqual(Decimal(fact['official_servings']),authoritative_decimal(expected))
                self.assertEqual(Fraction(int(proof['exact_official_servings']['numerator']),
                    int(proof['exact_official_servings']['denominator'])),expected)
                self.assertFalse(f.f.intake())
                with OfficialNutritionCatalog(f.f.catalog.path,read_only=True) as cat:
                    self.assertEqual(MealReportProposalStore(DurableMealState(cat)).load(p.proposal_revision_id).payload_json,p.payload_json)
                f.send('yes','approve')
                self.assertEqual(f.f.intake()[0].official_servings,authoritative_decimal(expected))
                self.assertEqual(f.f.intake()[0].quantity_evidence_json,fact['quantity_evidence_json'])

    def test_clarification_keeps_other_foods_and_resolves_existing_sauce_fact(self):
        f=self.fixture('Scrambled Eggs')
        f.runner.payload=lambda w:decision(context(w),[
            reference(context(w),['Scrambled Eggs'],planned='item_1',q=quantity('as_recommended',None,None,'the eggs')),
            reference(context(w),['Herb Sauce'],wording='Herb Sauce',q=quantity('unspecified',None,None,None))],scope='complete')
        f.send('I had the eggs with sauce. That is all.','seed')
        draft=f.draft();planned=draft.planned_items;fact_id=draft.unplanned_items[0].fact_id
        f.runner.payload=lambda w:decision(context(w),[
            reference(context(w),[],existing=stable(context(w),'Herb Sauce'),identity='preserve',
                wording='sauce',operation='correction',q=quantity('measure','1.5','cup','a cup and a half'))],intent='clarification')
        f.send('I had a cup and a half of sauce','clarify')
        p=f.store.pending(CHAT)[0]
        self.assertEqual(f.draft().planned_items,planned)
        self.assertEqual(p.payload['additional'][0]['fact_id'],fact_id)
        self.assertEqual(Decimal(p.payload['additional'][0]['official_servings']),Decimal(3))
        self.assertIn('a cup and a half',p.payload['additional'][0]['quantity_evidence_json'])
        self.assertFalse(f.f.intake())

    def test_volume_does_not_imply_density_or_utensil_calibration(self):
        for name,kind,unit in (
            ('Braised Vegetables','measure','cup'),
            ('Herb Sauce','measure','scoop'),
            ('Herb Sauce','measure','ounce'),
            ('Herb Sauce','measure','metric cup'),
            ('Herb Sauce','visual','cup'),
        ):
            with self.subTest(food=name,kind=kind,unit=unit):
                f=self.fixture(name);f.output(name,quantity(kind,'1.5',unit,'my estimate'))
                f.send('My estimate. That is all.','unsupported')
                self.assertFalse(f.store.pending(CHAT));self.assertFalse(f.f.intake())
                self.assertTrue(f.draft().clarifications)

    def test_identity_correction_revalidates_volume_in_new_source_unit(self):
        f=self.fixture('Scrambled Eggs')
        f.runner.payload=lambda w:decision(context(w),[
            reference(context(w),['Herb Sauce'],wording='Herb Sauce',q=quantity('measure','1.5','cup','a cup and a half'))],scope='partial')
        f.send('I had a cup and a half of herb sauce','seed-volume')
        self.assertEqual(f.draft().unplanned_items[0].official_servings,Decimal(3))
        f.runner.payload=lambda w:decision(context(w),[
            reference(context(w),['Vegetable Stew'],wording='Vegetable Stew',existing=stable(context(w),'Herb Sauce'),
                operation='correction',q=quantity('same_as_draft',None,None,'same amount'))],intent='correction',scope='complete')
        f.send('Actually that was vegetable stew, same amount. That is all.','change-identity')
        p=f.store.pending(CHAT)[0]
        self.assertEqual(Decimal(p.payload['additional'][0]['official_servings']),Decimal('1.5'))
        self.assertFalse(f.f.intake())
