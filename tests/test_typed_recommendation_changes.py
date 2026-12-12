"""Single-pass semantic rejections use the real optimizer and delivery pipeline."""
import json
import subprocess
import unittest
from unittest.mock import patch

from pydantic import ValidationError
from nutrition_optimizer.continuation_contract import ContinuationDecision
from nutrition_optimizer.meal_report import MealReportReconciler
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from tests import test_field_lab as field_lab
from tests.test_semantic_continuation import turn
from tests.test_food_resolution import mapped, menu_day
from tests.test_menu_cache_maintenance import component
from tests.test_meal_report_world import DAY, T0


class TypedRecommendationChangeTests(unittest.TestCase):
    def setUp(self):
        self.f=field_lab.FieldLabTests('test_offline_fixture_uses_only_its_disposable_executable')
        self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.build_decision=None
        original=self.f.infer
        def infer(command, **kwargs):
            args=json.loads(command[-1])['args'];data=json.loads(args['input'])
            if self.build_decision is None or 'conversation_world' not in data:
                return original(command,**kwargs)
            result=self.build_decision(data['conversation_world'])
            return subprocess.CompletedProcess(command,0,json.dumps(dict(ok=True,toolName='llm-task',source='plugin',
                output={'details':{'json':result,'provider':'openai','model':'gpt-6-luna'}})))
        self.f.process.side_effect=infer
        # The authority fixture's ordinary foods have zero nutrients; provide
        # several real catalog candidates so replacement optimization is possible.
        with OfficialNutritionCatalog(self.f.subject.db) as catalog:
            foods=tuple((component(950+i,'Synthetic entree '+str(i)),'Test kitchen') for i in range(4))
            catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',foods)),
                requested_start=DAY,requested_end=DAY,observed_at=T0)
        self.f.tick()

    def request(self,world):
        context=world['contexts'][0]
        payload=turn('replacement_request',context)
        payload.update(replacement_mode='targeted',
            replacement_plan_item_ids=[context['active_recommendation'][0]['plan_item_id']])
        return payload

    def test_rejection_optimizes_once_without_second_intent_classification(self):
        before=self.f.subject.snapshot()['business']
        old_plan=before['meal_plans'][0]['plan_id']
        rejected=before['meal_plan_items'][0]
        self.build_decision=self.request
        with patch.object(MealReportReconciler,'interpret_semantic',side_effect=AssertionError('second intent classifier reached')):
            self.f.send('Please replace that food','typed-change')
        trace=self.f.trace();after=trace['after']['business']
        self.assertIn('Updated recommendation',trace['outgoing'][-1]['text'])
        active=next(p for p in after['meal_plans'] if p['status']=='active')
        self.assertNotEqual(active['plan_id'],old_plan)
        selected=[i for i in after['meal_plan_items'] if i['plan_id']==active['plan_id']]
        self.assertNotIn((rejected['source_kind'],rejected['source_value']),
            [(i['source_kind'],i['source_value']) for i in selected])
        for table in ['accepted_intake_entries','meal_report_drafts','meal_report_proposals']:
            self.assertEqual(after[table],before[table])
        self.assertEqual(after['meal_recommendation_replacements'][0]['status'],'delivered')
        self.f.send('Please replace that food','typed-change')
        self.assertEqual(self.f.trace()['model_calls'],0)
        self.assertEqual(self.f.trace()['after']['business']['meal_plans'],after['meal_plans'])

    def test_unknown_and_duplicate_item_targets_cannot_change_state(self):
        for ids in [['missing_item'],['item_1','item_1'],[]]:
            with self.subTest(ids=ids):
                def output(world):
                    payload=self.request(world);payload['replacement_plan_item_ids']=ids;return payload
                self.build_decision=output
                self.f.send('Replace those foods','invalid-'+str(len(ids)))
                trace=self.f.trace()
                for table in ['meal_plans','meal_recommendation_replacements','accepted_intake_entries',
                              'meal_report_drafts','meal_report_proposals']:
                    self.assertEqual(trace['before']['business'][table],trace['after']['business'][table])

    def test_whole_meal_change_uses_real_optimizer_without_consumption(self):
        def output(world):
            payload=self.request(world)
            payload.update(replacement_mode='whole_meal',replacement_plan_item_ids=[])
            return payload
        self.build_decision=output
        self.f.send('Give me a different recommendation','whole-change')
        trace=self.f.trace()
        self.assertIn('Updated recommendation',trace['outgoing'][-1]['text'])
        dispatch=trace['after']['business']['meal_recommendation_replacements'][0]
        self.assertEqual(dispatch['whole_meal'],1)
        self.assertFalse(trace['after']['business']['accepted_intake_entries'])

    def test_replacement_cannot_change_pending_confirmation(self):
        self.f.send('I ate the recommendation','report-before-change')
        before=self.f.trace()['after']['business']
        self.assertTrue(before['meal_report_proposals'])
        self.build_decision=self.request
        with patch.object(MealReportReconciler,'interpret_semantic',side_effect=AssertionError('second intent classifier reached')):
            self.f.send('Change that recommendation','pending-change')
        trace=self.f.trace()
        self.assertIn('Finish or cancel',trace['outgoing'][-1]['text'])
        for table in ['meal_plans','meal_report_proposals','accepted_intake_entries']:
            self.assertEqual(before[table],trace['after']['business'][table])

    def test_contract_keeps_replacements_separate_from_reports_and_other_actions(self):
        base=turn('replacement_request',{'context_id':'context_1'})
        base.update(replacement_mode='whole_meal',replacement_plan_item_ids=[])
        self.assertEqual(ContinuationDecision.model_validate(base).replacement_mode,'whole_meal')
        for update in [dict(context_id=None),dict(replacement_mode=None),dict(completion_state='complete'),
                       dict(proposal_id='proposal_1'),dict(shake_id='shake_1'),
                       dict(replacement_plan_item_ids=['item_1']),dict(intent='legacy_request')]:
            with self.subTest(update=update),self.assertRaises(ValidationError):
                ContinuationDecision.model_validate(dict(base,**update))
