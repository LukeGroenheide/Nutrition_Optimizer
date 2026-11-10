"""Offline frozen-input and scoring-compatibility checks."""
from copy import deepcopy
from decimal import Decimal
import json
import unittest

from benchmarks.phase3b import run as original
from benchmarks.phase3b.fixtures import build_fixtures
from benchmarks.phase3c.run import score, verify_worlds, expected_target
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_whole_message import validate_whole_message_report
from nutrition_optimizer.meal_report_validation import BoundSemanticReport, validate_report_claims
from tests import test_phase3b_benchmark as old_tests


class Phase3CBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.fixture=old_tests.Phase3BBenchmarkTests();self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_worlds_only_gain_declared_draft_serialization(self):
        views={k:build_semantic_report_world(w) for k,w in self.fixture.worlds.items()}
        # Explicit additive contract projection; the historical frozen evidence
        # stays untouched, and all its original semantic fields remain equal.
        for view in views.values():
            for candidate in view['candidates']:
                self.assertIn('reportable_units',candidate)
                candidate.pop('reportable_units')
            for item in view['active_recommendation']:
                for field in ('reportable_units','displayed_unit_reportable','reportable_baseline'):
                    item.pop(field)
            for item in view['active_recommendation']+view['superseded_prior_recommendation']:
                item['presentation_authority']={'authoritative_count':'exact_authoritative',
                    'authoritative_household':'exact_authoritative','calibrated_visual':'reversible_calibrated'}.get(item['presentation_authority'],item['presentation_authority'])
        verify_worlds(views)

    def test_all_original_semantic_expectations_and_authority_still_match(self):
        for case in self.fixture.cases:
            with self.subTest(case=case['id']):
                world=self.fixture.worlds[case['world']];p=self.fixture.payload(case)
                for a,e in zip(p['claims'],case['expected']['claims']):a['target_draft_fact_id']=expected_target(e,world)
                typed=validate_whole_message_report(p,build_semantic_report_world(world))
                v=validate_report_claims(world,BoundSemanticReport(world,typed))
                actual=typed.model_dump(mode='json');s=score(case,actual,v,world)
                self.assertTrue(s['passed'],s)
                self.assertFalse(s['critical_error'])
                if case.get('capability_gap'):
                    self.assertTrue(s['legacy_phase3b_score']['critical_error'])
                    self.assertFalse(s['legacy_phase3b_score']['validation_pass'])
                    self.assertTrue(s['historical_expectation_difference'])
                else:self.assertFalse(s['historical_expectation_difference'])

    def test_compatibility_cannot_hide_wrong_identity_quantity_or_target(self):
        case=next(c for c in self.fixture.cases if c['id']=='I02');world=self.fixture.worlds['draft_identity']
        p=self.fixture.payload(case);p['claims'][0]['target_draft_fact_id']='draft_fact_1'
        for field,value in [('value','3'),('food','Biscuit'),('target',None)]:
            changed=deepcopy(p)
            if field=='value':changed['claims'][0]['quantity']['value']=value
            elif field=='food':changed['claims'][0]['food_id']=next(c.candidate_id for c in world.candidates if c.canonical_name==value)
            else:changed['claims'][0]['target_draft_fact_id']=value
            typed=validate_whole_message_report(changed,build_semantic_report_world(world))
            v=validate_report_claims(world,BoundSemanticReport(world,typed));s=score(case,typed.model_dump(mode='json'),v,world)
            self.assertFalse(s['historical_expectation_difference'])
            self.assertFalse(s['passed'])
            if field!='target':self.assertTrue(s['critical_error'])


if __name__=='__main__':unittest.main()
