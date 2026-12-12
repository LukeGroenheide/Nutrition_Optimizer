"""Owned source-unit IDs are authority tokens even when a model labels them measure."""
from decimal import Decimal
import unittest
from unittest.mock import patch

from tests.test_reportable_quantity import QuantityFixture
from tests.test_semantic_continuity import decision,reference,quantity,stable
from tests.test_semantic_continuation import context,food
from tests.test_meal_report_world import CHAT


class UnitContractTests(unittest.TestCase):
    def setUp(self):
        self.f=QuantityFixture();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.f.save('Scrambled Eggs')

    def report(self,name,value,kind='measure',unit=None,existing=False):
        def output(w):
            c=context(w);u=unit or food(c,name)['reportable_units'][0]['unit_id']
            return decision(c,[reference(c,[name] if not existing else [],
                existing=stable(c,name) if existing else None,identity='preserve' if existing else 'match',
                wording=name,q=quantity(kind,value,u,value+' oz'),operation='correction' if existing else 'state')],scope='complete')
        self.f.runner.payload=output
        return self.f.send('A measured report','report-'+str(self.f.counter))

    def test_owned_measure_token_resolves_exact_weight_and_waits_for_confirmation(self):
        self.report('Braised Vegetables','15')
        p=self.f.store.pending(CHAT)[0]
        self.assertEqual(Decimal(p.payload['additional'][0]['official_servings']),Decimal('3.75'))
        self.assertFalse(self.f.f.intake());self.f.send('yes','approve');self.f.send('yes','approve')
        self.assertEqual(len(self.f.f.intake()),1)

    def test_foreign_unit_does_not_grant_measurement_authority(self):
        def output(w):
            c=context(w);u=food(c,'Scrambled Eggs')['reportable_units'][0]['unit_id']
            return decision(c,[reference(c,['Braised Vegetables'],q=quantity('measure','15',u,'15 ounces'))],scope='complete')
        self.f.runner.payload=output;self.f.send('A foreign token','foreign')
        self.assertFalse(self.f.store.pending(CHAT));self.assertFalse(self.f.f.intake())
        self.assertEqual(self.f.draft().unplanned_items[0].quantity_status,'unresolved')

    def test_next_report_revalidates_only_legacy_owned_measure_rejections(self):
        def output(w):
            c=context(w)
            return decision(c,[reference(c,[name],wording=name,q=quantity('measure',value,
                food(c,name)['reportable_units'][0]['unit_id'],value+' oz'))
                for name,value in [('Braised Vegetables','10'),('Observed Grain Bowl','15')]],scope='complete')
        self.f.runner.payload=output
        with patch('nutrition_optimizer.standard_volume.normalize_owned_unit',return_value=None):
            self.f.send('The original report','old-contract')
        ids=[i.fact_id for i in self.f.draft().unplanned_items]
        self.assertTrue(all(i.quantity_status=='unresolved' for i in self.f.draft().unplanned_items))
        self.report('Observed Grain Bowl','15',existing=True)
        p=self.f.store.pending(CHAT)[0]
        self.assertEqual([f['fact_id'] for f in p.payload['additional']],ids)
        self.assertEqual([Decimal(f['official_servings']) for f in p.payload['additional']],[Decimal('2.5'),Decimal(3)])
        self.assertFalse(self.f.f.intake())

    def test_unverified_visual_count_explains_the_known_menu_unit(self):
        self.report('Braised Vegetables','1.5',kind='visual',unit='whole vegetables')
        text=self.f.f.sender.calls[-1][1]
        self.assertIn('1.5',text);self.assertIn('menu serving',text);self.assertIn('Ounce',text)
        self.assertFalse(self.f.store.pending(CHAT));self.assertFalse(self.f.f.intake())
