"""Offline classification checks for collected benchmark evidence."""
import unittest
from benchmarks.phase3b.analyze import diagnose
from benchmarks.phase3b.content import compare
from tests import test_phase3b_benchmark as fixture_module


class Phase3BAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.Phase3BBenchmarkTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def row(self, case):
        return dict(case_id=case['id'],attempt=1,actual=self.fixture.payload(case),
                    expected=case['expected'],runtime_failure='contract_failure')

    def test_representation_failure_is_distinguished_from_wrong_semantics(self):
        case=self.fixture.cases[0]
        row=self.row(case);row['actual']['claims'][1]['quantity']['unit']='each'
        from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
        view=build_semantic_report_world(self.fixture.worlds['breakfast'])
        result=diagnose(row,view)
        self.assertEqual(result['layer'],'semantic prompt/contract defect')
        self.assertFalse(result['semantic_axis_errors'])
        self.assertEqual(row['actual']['claims'][1]['quantity']['unit'],'each')
        row['actual']['claims'][1]['quantity']['value']='2'
        self.assertEqual(diagnose(row,view)['layer'],'model semantic error')

    def test_wrong_visual_kind_is_a_model_error_even_when_contract_also_blocks(self):
        case=next(c for c in self.fixture.cases if c['id']=='F03');row=self.row(case)
        row['actual']['claims'][0]['quantity']['kind']='count'
        row['actual']['claims'][0]['quantity']['unit']='pieces'
        from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
        result=diagnose(row,build_semantic_report_world(self.fixture.worlds['visual']))
        self.assertEqual(result['layer'],'model semantic error')
        self.assertIn('wrong quantity kind/ownership',result['semantic_axis_errors'])

    def test_no_output_is_runtime_failure(self):
        case=self.fixture.cases[0];row=self.row(case);row['actual']=None
        row['runtime_failure']='execution_failure'
        result=diagnose(row,{})
        self.assertEqual(result['layer'],'OpenClaw/runtime failure')
        self.assertIn('no structured proposal',result['validator_stage'])

    def test_count_serialization_is_separate_from_semantic_content(self):
        from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
        case=self.fixture.cases[0];row=self.row(case)
        view=build_semantic_report_world(self.fixture.worlds['breakfast'])
        row['actual']['claims'][1]['quantity']['unit']='each'
        self.assertTrue(compare(row,view,case))
        self.assertEqual(row['actual']['claims'][1]['quantity']['unit'],'each')
        row['actual']['claims'][1]['quantity']['value']='2'
        self.assertFalse(compare(row,view,case))

    def test_missing_visual_fields_still_fail_semantic_exactness(self):
        from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
        case=next(c for c in self.fixture.cases if c['id']=='F01');row=self.row(case)
        row['actual']['claims'][0]['quantity']['value']=None
        self.assertFalse(compare(row,build_semantic_report_world(self.fixture.worlds['breakfast']),case))

    def test_skipped_quantity_object_does_not_change_action_content(self):
        from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
        case=next(c for c in self.fixture.cases if c['id']=='J01');row=self.row(case)
        row['actual']['claims'][0]['quantity']=dict(kind='unspecified',value=None,unit=None,text=None)
        self.assertTrue(compare(row,build_semantic_report_world(self.fixture.worlds['breakfast']),case))


if __name__=='__main__':unittest.main()
