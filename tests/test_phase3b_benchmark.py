"""Offline benchmark setup/scorer/transport checks; no live inference."""
import json
import sqlite3
import subprocess
import unittest
from dataclasses import replace
from unittest.mock import patch

from benchmarks.phase3b.fixtures import build_fixtures
from benchmarks.phase3b.run import HERE, BenchmarkTask, score, summarize
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_whole_message import validate_whole_message_report
from nutrition_optimizer.meal_report_validation import BoundSemanticReport, validate_report_claims, ReportProposalBindingError
from nutrition_optimizer.openclaw_semantic import OpenClawSemanticError, _OpenClawStructuredTaskInvoker


class Phase3BBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.fixture, self.worlds = build_fixtures()
        self.addCleanup(self.fixture.doCleanups)
        self.cases = json.loads((HERE/'corpus.v1.json').read_text())['cases']

    def payload(self, case):
        world = self.worlds[case['world']]
        ids = {c.canonical_name:c.candidate_id for c in world.candidates}
        links = {i.candidate_id:i.plan_item_id for i in world.active_items}
        draft_targets = {t["food_id"]:t["draft_fact_id"] for t in (build_semantic_report_world(world)["pending_draft"] or {}).get("facts",[]) if t["food_id"] is not None}
        claims=[]
        for c in case['expected']['claims']:
            q=c['quantity']
            if q:
                q={**q, 'kind':q['kind'][0] if isinstance(q['kind'],list) else q['kind'],
                   'unit':q['unit'][0] if isinstance(q['unit'],list) else q['unit'], 'text':None}
            claims.append(dict(action=c['action'],food_id=ids[c['food']],plan_item_id=links[ids[c['food']]] if c['active_plan'] else None,
                               target_draft_fact_id=draft_targets.get(ids[c["food"]]),operation=c['operation'][0] if isinstance(c['operation'],list) else c['operation'],reference_text='synthetic',quantity=q))
        unresolved=[] if case.get('missing_quantity_alternatives') else [dict(reference_text='synthetic',reason=u['reason'],candidate_ids=[ids[n] for n in u['candidates']]) for u in case['expected']['unresolved']]
        return dict(intent=case['expected']['intent'],report_scope='unknown',claims=claims,unresolved=unresolved)

    def evaluate(self, case, payload):
        world=self.worlds[case['world']]
        typed=validate_whole_message_report(payload,build_semantic_report_world(world))
        validated=validate_report_claims(world,BoundSemanticReport(world,typed))
        return score(case,typed.model_dump(mode='json'),validated,world)

    def test_frozen_expectations_are_contract_and_validator_consistent(self):
        self.assertEqual(len(self.cases),30)
        self.assertEqual(len({c['id'] for c in self.cases}),30)
        self.assertEqual({c['category'] for c in self.cases},set('ABCDEFGHIJK'))
        self.assertEqual(sum(c['repeat'] for c in self.cases),6)
        changes=self.fixture.catalog._connection.total_changes
        for case in self.cases:
            with self.subTest(case=case['id']):
                outcome=self.evaluate(case,self.payload(case))
                self.assertTrue(outcome['semantic_pass'])
                self.assertTrue(outcome['validation_pass'],outcome)
                self.assertFalse(outcome['critical_error'])
        self.assertEqual(changes,self.fixture.catalog._connection.total_changes)
        with self.assertRaises(sqlite3.OperationalError):
            self.fixture.catalog._connection.execute('CREATE TABLE forbidden (id INTEGER)')

    def test_prior_only_and_stale_exclusion(self):
        sausage=next(c for c in self.worlds['breakfast'].candidates if c.canonical_name=='Chicken Breakfast Sausage')
        self.assertEqual(sausage.contexts,('prior_plan',))
        self.assertNotIn('Chicken Breakfast Sausage',{c.canonical_name for c in self.worlds['stale'].candidates})
        self.assertEqual(sum('Sausage' in c.canonical_name for c in self.worlds['ambiguous'].candidates),2)

    def test_wrong_valid_food_and_quantity_ownership_are_critical(self):
        case=self.cases[0];p=self.payload(case)
        p['claims'][1]['quantity']['value']='2'
        self.assertTrue(self.evaluate(case,p)['critical_error'])
        p=self.payload(case)
        p['claims'][1]['food_id']='food_1';p['claims'][1]['plan_item_id']='item_1'
        self.assertTrue(self.evaluate(case,p)['critical_error'])

    def test_descriptive_visual_rejection_is_not_model_failure(self):
        case=next(c for c in self.cases if c['id']=='F01');p=self.payload(case)
        result=self.evaluate(case,p)
        self.assertTrue(result['semantic_pass']);self.assertFalse(result['unnecessary_clarification'])
        p['claims'][0]['quantity']=dict(kind='as_recommended',value=None,unit=None,text=None)
        self.assertTrue(self.evaluate(case,p)['critical_error'])
        p['claims'][0]['quantity']=dict(kind='count',value='1',unit=None,text=None)
        result=self.evaluate(case,p)
        self.assertTrue(result['safely_rejected_model_error']);self.assertFalse(result['critical_error'])

    def test_ambiguity_unnecessary_clarification_and_missing_quantity(self):
        case=next(c for c in self.cases if c['id']=='G01')
        result=self.evaluate(case,self.payload(case));self.assertTrue(result['semantic_pass'])
        self.assertFalse(result['unnecessary_clarification'])
        case=self.cases[0];p=self.payload(case);p['claims']=[]
        p['unresolved']=[dict(reference_text='eggs',reason='ambiguous_food',candidate_ids=['food_2'])]
        self.assertTrue(self.evaluate(case,p)['unnecessary_clarification'])
        case=next(c for c in self.cases if c['id']=='H01');p=self.payload(case)
        p['claims']=[];p['unresolved']=[dict(reference_text='sausage',reason='missing_quantity',candidate_ids=['food_4'])]
        self.assertTrue(self.evaluate(case,p)['semantic_pass'])

    def test_transport_uses_same_current_model_parameters_and_checks_override(self):
        calls=[]
        def runner(cmd,**kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd,0,json.dumps(dict(ok=True,toolName='llm-task',source='plugin',output=dict(details=dict(provider='openai',model='gpt-6-luna',json={'fixture':True})))),'')
        task=BenchmarkTask('openai/gpt-6-luna',runner=runner)
        result=task.invoke(prompt='unchanged',input_text='{}',schema={})
        self.assertEqual(result,{'fixture':True})
        params=json.loads(calls[0][-1]);self.assertEqual(params['name'],'llm-task')
        self.assertEqual(params['args']['model'],'openai/gpt-6-luna')
        self.assertEqual(params['args']['thinking'],'high')
        self.assertNotIn('maxTokens',params['args'])
        self.assertNotIn('authProfileId',params['args'])
        task.model='openai/gpt-5.6-luna'
        with self.assertRaises(OpenClawSemanticError):task.invoke(prompt='same',input_text='{}',schema={})
        self.assertEqual(task.failure,'unexpected_model')
        production=_OpenClawStructuredTaskInvoker()
        current=BenchmarkTask('openai/gpt-6-luna')
        self.assertEqual(production._build_task_command(prompt='x',input_text='{}',schema={}),current._build_task_command(prompt='x',input_text='{}',schema={}))

    def test_cross_world_actual_binding_is_rejected(self):
        case=self.cases[0];world=self.worlds['breakfast']
        typed=validate_whole_message_report(self.payload(case),build_semantic_report_world(world))
        with self.assertRaises(ReportProposalBindingError):validate_report_claims(replace(world),BoundSemanticReport(world,typed))


if __name__=='__main__':unittest.main()
