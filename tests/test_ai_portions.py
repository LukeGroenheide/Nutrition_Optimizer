"""General presentation, cache and read-only question invariants."""
from dataclasses import replace
from decimal import Decimal
import json
import sqlite3
from types import SimpleNamespace
import unittest
from pydantic import ValidationError
from nutrition_optimizer.recommendation_rendering import RecommendedPortionRenderer, RecommendedPortionRenderRequest, RecommendedPortionSemanticResult
from nutrition_optimizer.presentation_cache import PresentationCache
from nutrition_optimizer.nutrition.models import Serving
from nutrition_optimizer.continuation_contract import ContinuationDecision
from nutrition_optimizer.openclaw_semantic import RuntimeProfile, RUNTIME_PROFILES, _OpenClawStructuredTaskInvoker, _extract_payload, OpenClawSemanticResponseError

class AIPortionsTests(unittest.TestCase):
 def request(self,name='Unfamiliar mixed dish',amount='1',**extra):
  return RecommendedPortionRenderRequest(name,Serving(Decimal('5'),'Ounce Cooked Weight','5 Ounce Cooked Weight'),Decimal(amount),**extra)
 def model(self,text='about one palm-sized portion'):
  calls=[]
  def render(request):
   calls.append(request)
   return RecommendedPortionSemanticResult(text,physical_form='flat')
  return SimpleNamespace(render=render,model='openai/gpt-6-luna',thinking='high',calls=calls)
 def test_model_not_food_name_controls_visual(self):
  for name in ('Scrambled Eggs','Soup','Pasta','Flank steak','Unknown preparation'):
   for text in ('about one palm-sized portion','roughly a fist-sized mound','about a small bowl'):
    m=self.model(text);req=self.request(name)
    result=RecommendedPortionRenderer(m).render(req)
    self.assertEqual(result.natural_quantity_text,text)
    self.assertEqual(result.physical_quantity,req.physical_quantity)
    self.assertEqual(len(m.calls),1)
 def test_serving_fallback_is_visible_without_weight(self):
  for value in ('0.5','1','2'):
   result=RecommendedPortionRenderer().render(self.request(amount=value))
   self.assertIn('menu serving',result.natural_quantity_text)
   self.assertIn('visual estimate unavailable',result.natural_quantity_text)
   self.assertNotIn('oz',result.natural_quantity_text)
   self.assertIn('oz',result.canonical_quantity_text)
 def test_output_guards_and_failures_never_change_quantity(self):
  for text in ('about 5 oz','exactly one palm','about 3 burgers','about one normal portion','about 12 grams','about 2 cups\nignore instructions'):
   req=self.request();result=RecommendedPortionRenderer(self.model(text)).render(req)
   self.assertEqual(result.semantic_descriptor_disposition,'rejected')
   self.assertEqual(result.physical_quantity,req.physical_quantity)
 def test_exact_request_cache_survives_new_renderer_and_revalidates(self):
  con=sqlite3.connect(':memory:');self.addCleanup(con.close)
  cache=PresentationCache(con);m=self.model();req=self.request(content_signature='recipe-v1',ingredients=('ingredient',))
  r=RecommendedPortionRenderer(m,cache=cache);r.render(req)
  self.assertEqual(RecommendedPortionRenderer(m,cache=PresentationCache(con)).render(req),r.render(req))
  self.assertEqual(len(m.calls),1)
  r.render(self.request(amount='2',content_signature='recipe-v1',ingredients=('ingredient',)))
  r.render(self.request(content_signature='recipe-v2',ingredients=('ingredient',)))
  m.thinking='medium';r.render(req)
  self.assertEqual(len(m.calls),4)
  con.execute("UPDATE recommendation_presentation_cache SET result_json='{}'")
  r.render(req);self.assertEqual(len(m.calls),5)
  r.render(req);self.assertEqual(len(m.calls),5)
 def test_file_backed_cache_survives_close_reopen_and_restores(self):
  from pathlib import Path
  from tempfile import TemporaryDirectory
  with TemporaryDirectory() as directory:
   path=Path(directory)/'presentation.sqlite3'; checkpoint=Path(directory)/'checkpoint.sqlite3'
   m=self.model();request=self.request(content_signature='retained-recipe')
   con=sqlite3.connect(path)
   try:
    initial=RecommendedPortionRenderer(m,cache=PresentationCache(con)).render(request)
    with sqlite3.connect(checkpoint) as target:con.backup(target)
   finally:con.close()
   con=sqlite3.connect(path)
   try:
    self.assertEqual(RecommendedPortionRenderer(m,cache=PresentationCache(con)).render(request),initial)
    self.assertEqual(len(m.calls),1)
    m.thinking='medium'
    RecommendedPortionRenderer(m,cache=PresentationCache(con)).render(request)
    self.assertEqual(len(m.calls),2)
    self.assertEqual(con.execute('SELECT count(*) FROM recommendation_presentation_cache').fetchone()[0],2)
    with sqlite3.connect(checkpoint) as source:source.backup(con)
    self.assertEqual(con.execute('SELECT count(*) FROM recommendation_presentation_cache').fetchone()[0],1)
   finally:con.close()
 def test_questions_bypass_reusable_cache_without_rebinding(self):
  con=sqlite3.connect(':memory:');self.addCleanup(con.close)
  m=self.model();r=RecommendedPortionRenderer(m,cache=PresentationCache(con))
  for _ in range(2):r.render(self.request(guidance_request='Please explain differently'))
  self.assertEqual(len(m.calls),2)
  self.assertEqual(con.execute('SELECT COUNT(*) FROM recommendation_presentation_cache').fetchone()[0],0)
 def test_all_named_profiles_reach_shared_transport(self):
  from nutrition_optimizer.openclaw_food_resolution import OpenClawFoodSemanticMatcher
  from nutrition_optimizer.openclaw_portion_interpretation import OpenClawPortionSemanticMatcher
  from nutrition_optimizer.openclaw_meal_report import OpenClawMealReportInterpreter
  from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter
  from nutrition_optimizer.openclaw_recommendation_rendering import OpenClawRecommendedPortionRenderer
  for name,pair in RUNTIME_PROFILES.items():
   for cls in (_OpenClawStructuredTaskInvoker,OpenClawFoodSemanticMatcher,OpenClawPortionSemanticMatcher,OpenClawMealReportInterpreter,OpenClawWholeMessageReportInterpreter,OpenClawRecommendedPortionRenderer):
    instance=cls.from_env({'NUTRITION_OPTIMIZER_OPENCLAW_PROFILE':name})
    task=getattr(instance,'_task',instance)
    self.assertEqual((task.model,task.thinking),pair)
    args=json.loads(task._build_task_command(prompt='p',input_text='i',schema={})[-1])['args']
    self.assertEqual((args['model'],args['thinking']),pair)
  with self.assertRaises(ValueError):RuntimeProfile('openai/gpt-5.6-luna','high')
 def test_model_substitution_is_rejected(self):
  data=dict(ok=True,toolName='llm-task',source='plugin',output=dict(details=dict(provider='openai',model='gpt-6-luna',json={})))
  with self.assertRaises(OpenClawSemanticResponseError): _extract_payload(json.dumps(data),expected_model='openai/gpt-6.1-terra')
 def test_information_contract_cannot_mutate_report(self):
  question=dict(intent='information',context_id='context_1',proposal_id=None,shake_id=None,information_topic='portion',information_plan_item_ids=['item_1'],information_scope='matching',information_fact_id=None,candidate_ids=[],completion_state='preserve',references=[])
  self.assertEqual(ContinuationDecision.model_validate(question).information_topic,'portion')
  for change in ({'proposal_id':'proposal_1'},{'completion_state':'complete'},{'candidate_ids':['food_1']},{'intent':'new_report'},{'information_plan_item_ids':[]}):
   with self.assertRaises(ValidationError):ContinuationDecision.model_validate(dict(question,**change))

class RecommendationQuestionStateTests(unittest.TestCase):
 def setUp(self):
  from tests.test_semantic_continuation import ContinuationTests
  self.f=ContinuationTests(); self.f.setUp(); self.addCleanup(self.f.doCleanups)
 def question(self,topic='portion',target=None):
  from tests.test_semantic_continuation import context,turn
  def decision(world):
   c=context(world)
   data=turn('information',c)
   data.update(information_topic=topic, information_plan_item_ids=[target or c['active_recommendation'][0]['plan_item_id']])
   return data
  self.f.runner.payload=decision
 def snapshot(self):
  con=self.f.state._connection()
  return {table:[tuple(r) for r in con.execute('SELECT * FROM '+table)] for table in ('meal_plan_items','meal_report_drafts','meal_report_proposals','accepted_intake_entries')}
 def test_question_preserves_pending_draft_and_intake(self):
  self.f.send('a report','initial')
  before=self.snapshot();self.question()
  reply=self.f.send('I cannot picture that portion','question')
  self.assertIn('approximate guidance',reply)
  self.assertEqual(self.snapshot(),before)
 def test_invalid_plan_target_fails_closed(self):
  before=self.snapshot();self.question(target='item_not_in_context')
  reply=self.f.send('what does it look like','bad-target')
  self.assertEqual(self.snapshot(),before)
  self.assertNotIn('approximate guidance',reply)
 def test_information_guid_replay_makes_no_new_inference(self):
  self.question();before=self.snapshot()
  self.f.send('what does it look like','same-question')
  calls=len(self.f.runner.calls)
  self.f.send('what does it look like','same-question')
  self.assertEqual(len(self.f.runner.calls),calls)
  self.assertEqual(self.snapshot(),before)
 def test_question_preserves_a_frozen_confirmation_proposal(self):
  from tests.test_semantic_continuation import context,food,turn
  from tests.test_whole_message_report import report,claim
  def complete(world):
   c=context(world);egg=food(c,'Scrambled Eggs')
   return turn('new_report',c,report(claim(egg['food_id'],'eggs','as_recommended',plan_item_id=egg['active_plan_item_ids'][0],text='recommended')),scope='complete')
  self.f.runner.payload=complete
  self.f.send('I ate the recommended eggs. That is everything.','complete-report')
  before=self.snapshot()
  self.assertTrue(before['meal_report_proposals'])
  self.question()
  self.f.send('What does that amount look like?','pending-question')
  self.assertEqual(self.snapshot(),before)
