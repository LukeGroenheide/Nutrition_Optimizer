"""Offline structural parity and targeted-fact authority tests; no inference."""
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import unittest

from pydantic import ValidationError
from benchmarks.phase3b.fixtures import build_fixtures
from nutrition_optimizer.durable_state import DraftUnplannedItem
from nutrition_optimizer.meal_report_world import report_draft_facts
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_whole_message import (
    WHOLE_MESSAGE_REPORT_SCHEMA, WholeMessageReportResult, WholeMessageReportValidationError,
    validate_whole_message_report,
)
from nutrition_optimizer.meal_report_validation import BoundSemanticReport, ReportProposalBindingError, validate_report_claims
from nutrition_optimizer.meal_report_draft_adapter import prepare_existing_draft_facts
from tests.test_whole_message_report import claim, report

NODE = Path('/home/luke/.openclaw/tools/node/bin/node')
SCHEMA_ENGINE = Path('/home/luke/.openclaw/tools/node-v24.21.0/lib/node_modules/openclaw/dist/schema-validator-G8odGT6Q.mjs')


class Phase3CContractTests(unittest.TestCase):
    def setUp(self):
        self.fixture,self.worlds=build_fixtures()
        self.addCleanup(self.fixture.doCleanups)

    def proposal(self, world_key, name, kind=None, **kwargs):
        world=self.worlds[world_key]
        candidate=next(c for c in world.candidates if c.canonical_name==name)
        item=next((i for i in world.active_items if i.candidate_id==candidate.candidate_id),None)
        return report(claim(candidate.candidate_id,name,kind,
                            plan_item_id=item.plan_item_id if item else None,**kwargs))

    def resolve(self,key,payload):
        world=self.worlds[key]
        typed=validate_whole_message_report(payload,build_semantic_report_world(world))
        return validate_report_claims(world,BoundSemanticReport(world,typed))

    @unittest.skipUnless(NODE.is_file() and SCHEMA_ENGINE.is_file(),'requires installed local OpenClaw schema compiler only')
    def test_real_host_schema_and_python_agree_on_structural_invariants(self):
        good=self.proposal('breakfast','Biscuit','count',value='1')
        payloads=[good]
        for unit in ['Each','each','biscuit','pieces','', 'oz']:
            p=deepcopy(good);p['claims'][0]['quantity']['unit']=unit;payloads.append(p)
        for value in ['0','0.0','-1','01','half','1e2','1\n','0.0001','2.50']:
            p=deepcopy(good);p['claims'][0]['quantity']['value']=value;payloads.append(p)
        half=self.proposal('breakfast','Scrambled Eggs','fraction_of_recommended',value='0.5')
        payloads.append(half)
        for value in ['half','0','1.01','0.25','1.000']:
            p=deepcopy(half);p['claims'][0]['quantity']['value']=value;payloads.append(p)
        p=deepcopy(half);p['claims'][0]['plan_item_id']=None;payloads.append(p)
        visual=self.proposal('breakfast','Scrambled Eggs','visual',value='1',unit='baseball-sized portion')
        payloads.append(visual)
        for field in ['unit','value']:
            p=deepcopy(visual);p['claims'][0]['quantity'][field]=None;payloads.append(p)
        skip=self.proposal('breakfast','Cinnamon Rolls',action='skipped');payloads.append(skip)
        p=deepcopy(skip);p['claims'][0]['quantity']=good['claims'][0]['quantity'];payloads.append(p)
        payloads.append(dict(intent='unsupported',report_scope='unknown',claims=[],unresolved=[]))
        payloads.append(dict(intent='unsupported',report_scope='unknown',claims=[],unresolved=[dict(reference_text='x',reason='unrecognized_reference',candidate_ids=[])]))
        p=deepcopy(good);p['claims'][0]['target_draft_fact_id']='draft_fact_0';payloads.append(p)
        p=deepcopy(good);del p['claims'][0]['target_draft_fact_id'];payloads.append(p)
        python=[]
        for payload in payloads:
            try:WholeMessageReportResult.model_validate(payload);python.append(True)
            except ValidationError:python.append(False)
        result=subprocess.run([str(NODE),'benchmarks/phase3c/schema_probe.mjs',str(SCHEMA_ENGINE)],
                              input=json.dumps(dict(schema=WHOLE_MESSAGE_REPORT_SCHEMA,payloads=payloads)),
                              capture_output=True,text=True,check=True,timeout=15)
        self.assertEqual(json.loads(result.stdout),python)

    @unittest.skipUnless(NODE.is_file() and SCHEMA_ENGINE.is_file(),'requires installed local OpenClaw schema compiler only')
    def test_all_phase3b_typed_failures_are_now_rejected_by_visible_schema(self):
        payloads=[]
        for file in ['gpt-5.6-luna-high-live.json','gpt-6-luna-high-live.json']:
            evidence=json.loads((Path('benchmarks/phase3b/results')/file).read_text())
            for row in evidence['rows']:
                if row['runtime_failure']=='contract_failure':
                    p=deepcopy(row['actual'])
                    # Mechanical new-field insertion tests the *old* mismatch,
                    # without repairing any quantity, identity, action or ID.
                    for c in p['claims']:c['target_draft_fact_id']=None
                    payloads.append(p)
        self.assertEqual(len(payloads),49)
        result=subprocess.run([str(NODE),'benchmarks/phase3c/schema_probe.mjs',str(SCHEMA_ENGINE)],
                              input=json.dumps(dict(schema=WHOLE_MESSAGE_REPORT_SCHEMA,payloads=payloads)),
                              capture_output=True,text=True,check=True,timeout=15)
        self.assertEqual(json.loads(result.stdout),[False]*49)

    def test_fraction_count_visual_skip_and_plan_authority_unchanged(self):
        half=self.resolve('breakfast',self.proposal('breakfast','Scrambled Eggs','fraction_of_recommended',value='0.5'))
        self.assertEqual(half.accepted[0].official_servings,Decimal('1'))
        self.assertEqual(half.accepted[0].authority,'planned_fraction')
        baseball=self.resolve('breakfast',self.proposal('breakfast','Scrambled Eggs','visual',value='1',unit='baseball-sized portion'))
        self.assertFalse(baseball.accepted)
        self.assertEqual(baseball.unresolved[0].reason,'descriptive_visual_not_reversible')
        potato=self.resolve('visual',self.proposal('visual','Baked Sweet Potatoes-Master','visual',value='2',unit='sweet potato quarter pieces'))
        self.assertEqual((potato.accepted[0].official_servings,potato.accepted[0].authority),(Decimal('0.5'),'frozen_calibration'))
        skip=self.resolve('breakfast',self.proposal('breakfast','Cinnamon Rolls',action='skipped'))
        self.assertEqual(skip.accepted[0].authority,'skipped');self.assertIsNone(skip.accepted[0].official_servings)
        prior=self.resolve('breakfast',self.proposal('breakfast','Chicken Breakfast Sausage','count',value='2'))
        self.assertIsNone(prior.accepted[0].plan_item_id)
        measured=self.proposal('breakfast','Biscuit','measure',value='1',unit='cup')
        self.assertEqual(self.resolve('breakfast',measured).rejected[0].reason,'measure_authority_unsupported')

    def test_draft_ids_are_deterministic_nutrition_free_and_point_to_exact_facts(self):
        world=self.worlds['draft_biscuit'];view=build_semantic_report_world(world)
        self.assertEqual(view,build_semantic_report_world(world))
        target=report_draft_facts(world)[0]
        self.assertEqual(target.draft_fact_id,'draft_fact_1')
        self.assertIs(target.fact,world.draft.resolved_planned[0])
        facts=view['pending_draft']['facts'];self.assertEqual(facts[0]['fact_kind'],'planned')
        self.assertNotIn(world.draft.draft_id,json.dumps(view))
        self.assertNotIn('official_servings',json.dumps(view))
        unresolved=build_semantic_report_world(self.worlds['draft_identity'])['pending_draft']['facts'][0]
        self.assertEqual((unresolved['identity_status'],unresolved['fact_kind'],unresolved['food_id']),('unresolved','additional',None))

    def test_targeted_quantity_correction_and_bare_answer(self):
        for key,value,operation in [('draft_biscuit','1','correction'),('draft_number','2','state')]:
            with self.subTest(key=key):
                p=self.proposal(key,'Biscuit','count',value=value,operation=operation,target_draft_fact_id='draft_fact_1')
                result=self.resolve(key,p);self.assertFalse(result.rejected)
                self.assertEqual(result.accepted[0].official_servings,Decimal(value))
                self.assertIs(result.accepted[0].target_draft_fact.fact,report_draft_facts(self.worlds[key])[0].fact)
                prepared=prepare_existing_draft_facts(result,source_event_id='offline-target')
                self.assertEqual(prepared.planned[0].target_draft_fact_id,'draft_fact_1')

    def test_bare_sausage_answer_targets_one_fact_in_a_multi_fact_draft(self):
        original=self.worlds['draft_biscuit']
        candidate=next(c for c in original.candidates if c.canonical_name=='Chicken Breakfast Sausage')
        sausage=DraftUnplannedItem('Chicken Breakfast Sausage',None,candidate.primary_food,None,None,
                                  quantity_unresolved_reason='missing_quantity')
        draft=replace(original.draft,unresolved_unplanned=(sausage,),
                      last_question='How many sausages did you eat?')
        world=replace(original,draft=draft)
        view=build_semantic_report_world(world)
        facts=report_draft_facts(world)
        self.assertEqual([t.draft_fact_id for t in facts],['draft_fact_1','draft_fact_2'])
        self.assertIs(facts[0].fact,original.draft.resolved_planned[0])
        self.assertIs(facts[1].fact,sausage)
        payload=report(claim(candidate.candidate_id,'2','count',value='2',
                             target_draft_fact_id='draft_fact_2'))
        typed=validate_whole_message_report(payload,view)
        result=validate_report_claims(world,BoundSemanticReport(world,typed))
        self.assertFalse(result.rejected)
        self.assertEqual(result.accepted[0].official_servings,Decimal('2'))
        self.assertIs(result.accepted[0].target_draft_fact.fact,sausage)
        prepared=prepare_existing_draft_facts(result,source_event_id='offline-bare-sausage')
        self.assertEqual(prepared.unplanned[0].fact.fact_id,sausage.fact_id)
        # The same numeric answer cannot overwrite the planned Biscuit fact.
        payload['claims'][0]['target_draft_fact_id']='draft_fact_1'
        typed=validate_whole_message_report(payload,view)
        self.assertEqual(validate_report_claims(world,BoundSemanticReport(world,typed)).rejected[0].reason,
                         'draft_target_plan_mismatch')

    def test_unresolved_identity_correction_preserves_owned_fact_and_count_authority(self):
        p=self.proposal('draft_identity','Chicken Breakfast Sausage','count',value='2',operation='correction',target_draft_fact_id='draft_fact_1')
        result=self.resolve('draft_identity',p)
        self.assertEqual((result.accepted[0].official_servings,result.accepted[0].authority),(Decimal('2'),'count_each'))
        prepared=prepare_existing_draft_facts(result,source_event_id='offline-identity')
        old=report_draft_facts(self.worlds['draft_identity'])[0].fact
        self.assertEqual(prepared.unplanned[0].fact.fact_id,old.fact_id)
        self.assertEqual(old.identity_status,'unresolved')
        p['claims'][0]['quantity']=dict(kind='same_as_draft',value=None,unit=None,text='same')
        result=self.resolve('draft_identity',p)
        self.assertFalse(result.accepted);self.assertEqual(result.unresolved[0].reason,'draft_quantity_unavailable')
        p=self.proposal('draft_identity','Chicken Breakfast Sausage','measure',value='1',unit='cup',operation='correction',target_draft_fact_id='draft_fact_1')
        self.assertEqual(self.resolve('draft_identity',p).rejected[0].reason,'measure_authority_unsupported')

    def test_wrong_target_unknown_target_and_cross_world_are_blocked(self):
        p=self.proposal('draft_biscuit','Scrambled Eggs','measure',value='4',unit='oz',operation='correction',target_draft_fact_id='draft_fact_1')
        self.assertEqual(self.resolve('draft_biscuit',p).rejected[0].reason,'draft_target_plan_mismatch')
        p=self.proposal('draft_biscuit','Biscuit','count',value='1',operation='correction',target_draft_fact_id='draft_fact_99')
        with self.assertRaises(WholeMessageReportValidationError):self.resolve('draft_biscuit',p)
        world=self.worlds['draft_biscuit'];typed=WholeMessageReportResult.model_validate(p)
        self.assertEqual(validate_report_claims(world,BoundSemanticReport(world,typed)).rejected[0].reason,'unknown_draft_fact_id')
        p['claims'][0]['target_draft_fact_id']='draft_fact_1';typed=validate_whole_message_report(p,build_semantic_report_world(world))
        with self.assertRaises(ReportProposalBindingError):validate_report_claims(self.worlds['draft_number'],BoundSemanticReport(world,typed))
        with self.assertRaises(ReportProposalBindingError):validate_report_claims(replace(world),BoundSemanticReport(world,typed))

    def test_missing_target_cannot_silently_match_draft_by_food(self):
        p=self.proposal('draft_biscuit','Biscuit','count',value='1',operation='correction')
        self.assertEqual(self.resolve('draft_biscuit',p).rejected[0].reason,'correction_target_missing')


if __name__=='__main__':unittest.main()
