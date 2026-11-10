"""Generic historical authority matrix: model meaning, Python membership/amounts."""
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
import json,subprocess,unittest
from unittest.mock import patch
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore,ReportConfirmationConfig
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter,PILOT_MODEL_REF
from nutrition_optimizer.semantic_continuation import SemanticContinuationConfig
from tests import test_semantic_report_pilot as pilot
from tests.test_semantic_continuity import decision,reference,quantity,stable
from tests.test_semantic_continuation import context,food
from tests.test_meal_report_world import CHAT,DAY,T0,menu_food
from tests.test_food_resolution import mapped,menu_day

CATEGORIES={
 'vegetables':('carrots','Steamed Carrots','Roasted Carrots'),
 'soup':('soup','Tomato Soup','Lentil Soup'),
 'bakery':('bread','Plain Bread Roll','Seeded Bread Roll'),
 'potatoes':('potatoes','Roasted Potatoes','Mashed Potatoes'),
 'meat':('chicken','Grilled Chicken','Roasted Chicken'),
 'breakfast':('pancakes','Plain Pancakes','Chocolate Pancakes'),
 'beverages':('juice','Apple Juice','Orange Juice'),
}
class HistoricalRunner:
 def __init__(self,owner):self.owner=owner;self.calls=[];self.after=None
 def __call__(self,command,**kwargs):
  params=json.loads(command[-1])['args'];self.calls.append(params);inputs=json.loads(params['input'])
  result=self.owner.historical(inputs['historical_world']) if 'historical_world' in inputs else self.owner.output(inputs['conversation_world'])
  if self.after:self.after(inputs)
  return subprocess.CompletedProcess(command,0,json.dumps({'ok':True,'toolName':'llm-task','source':'plugin','output':{'details':{'json':result,'provider':'openai','model':'gpt-6-luna'}}}), '')

class HistoricalFixture(unittest.TestCase):
 def setUp(self):
  self.f=pilot.SemanticReportPilotTests('test_recommended_eggs_use_exact_frozen_amount_without_ounces');self.f.setUp();self.addCleanup(self.f.doCleanups)
  self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',((menu_food(102,'Scrambled Eggs',quantity='4',unit='Ounce'),'Grill'),))),requested_start=DAY,requested_end=DAY,observed_at=T0)
  self.f.save(self.f.eggs());self.state=self.f.state;self.store=MealReportProposalStore(self.state)
  past=DAY-timedelta(days=3);foods=[]
  for i,(_,first,second) in enumerate(CATEGORIES.values()):
   foods.extend([(menu_food(20000+i*2,first),'Past'),(menu_food(20001+i*2,second,quantity='3',unit='Ounce'),'Past')])
  self.f.catalog.synchronize_fd_refresh(mapped(menu_day(past,2,'Lunch',tuple(foods))),requested_start=past,requested_end=past,observed_at=T0-timedelta(days=3))
  self.past=past;self.runner=HistoricalRunner(self);self.interpreter=OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=self.runner,model_ref=PILOT_MODEL_REF)
  self.output=lambda w:decision(context(w));self.historical=lambda w:dict(retrieval_fingerprint=w['retrieval_fingerprint'],matches=[])
 def send(self,text,guid):
  handler=MessageScopedMealReportMessageHandler(self.f.sender,ApplicationMessagingConfig(expected_chat_guid=CHAT),self.f.legacy,catalog_path=self.f.catalog.path,clock=self.f.clock,pilot_config=self.f.config,pilot_interpreter=self.interpreter,confirmation_config=ReportConfirmationConfig(True,CHAT),continuation_config=SemanticContinuationConfig(True,CHAT))
  with patch.object(self.f.legacy,'interpret_report_routing',side_effect=AssertionError('legacy routing')):
   handler.handle(IncomingMessage(guid,text,None,CHAT,False))
  return self.f.sender.calls[-1][1]
 def draft(self):return self.state.list_active_meal_report_drafts(CHAT)[0]
 def seed(self,label,case='multiple'):
  term,first,second=CATEGORIES[label]
  ref='unlisted mystery item' if case=='zero' else term
  chosen=second if case=='quantity' else first
  def output(w):
   c=context(w);return decision(c,[reference(c,['Scrambled Eggs'],planned='item_1',wording='eggs',q=quantity('as_recommended',None,text='recommended amount')),reference(c,[],wording=ref,q=quantity(text='2 portions'))],scope='complete')
  self.output=output
  def matching(w):
   selections=[]
   for request in w['retrievals']:
    candidates=[c for c in request['candidates'] if c['name'] in ({chosen} if case in {'unique','quantity'} else {first,second})]
    selections.append(dict(fact_id=request['fact_id'],matching_candidate_ids=[c['candidate_id'] for c in candidates],selected_candidate_id=candidates[0]['candidate_id'] if len(candidates)==1 else None,explicit_identity=len(candidates)==1))
   return dict(retrieval_fingerprint=w['retrieval_fingerprint'],matches=selections)
  self.historical=matching
  return self.send(f'I had recommended eggs and 2 {ref}','seed')

class HistoricalMatrixTests(HistoricalFixture):
 def scenario(self,label,case):
  term,first,second=CATEGORIES[label]
  reply=self.seed(label,case)
  self.assertFalse(self.f.intake())
  if case=='unique':
   p=self.store.pending(CHAT)[0];self.assertEqual(p.payload['local_date'],DAY.isoformat())
   self.assertEqual(p.payload['additional'][0]['food']['historical_date'],self.past.isoformat())
   self.assertIsNotNone(p.payload['additional'][0]['historical_offer'])
   before=len(self.runner.calls);self.send('yes','yes');self.send('yes','yes')
   self.assertEqual(len(self.runner.calls),before);self.assertEqual(len(self.f.intake()),2)
   item=next(i for i in self.f.intake() if i.record.name==first)
   self.assertEqual(item.service_date,DAY);self.assertEqual(item.occurrence.service_date,self.past)
   self.assertEqual(item.meal,'breakfast');self.assertEqual(item.occurrence.meal_period_name,'Lunch')
   self.assertEqual(item.official_servings,Decimal(2))
  else:
   d=self.draft();f=d.unplanned_items[0];self.assertEqual(f.quantity_text,'2 portions')
   self.assertFalse(self.store.pending(CHAT));self.assertEqual(len(d.clarifications),1)
   self.assertNotIn('Anything else',reply)
   if case=='zero':self.assertEqual(len(f.historical_offer.choices),0);self.assertIn('No verified matching historical',reply)
   elif case=='multiple':
    self.assertEqual(f.identity_status,'unresolved');self.assertEqual({c.name for c in f.historical_offer.choices},{first,second})
    self.assertIn(first,reply);self.assertIn(second,reply)
   else:
    self.assertEqual(f.identity_status,'resolved');self.assertEqual(f.quantity_status,'unresolved')
    self.assertEqual(d.clarifications[0].dimension,'quantity');self.assertNotIn('Which available food',reply)

def matrix_case(label,case):
 def test(self):self.scenario(label,case)
 return test
for label in CATEGORIES:
 for case in ['zero','unique','multiple','quantity']:
  setattr(HistoricalMatrixTests,f'test_{label}_{case}',matrix_case(label,case))

class HistoricalControlTests(HistoricalFixture):
 def test_restart_explicit_selection_proposal_and_exact_confirmation(self):
  self.seed('soup');before=self.draft();fid=before.unplanned_items[0].fact_id
  self.f.catalog.close();self.f.catalog=OfficialNutritionCatalog(self.f.fixture.catalog.path);self.addCleanup(self.f.catalog.close)
  self.state=self.f.state=DurableMealState(self.f.catalog);self.store=MealReportProposalStore(self.state)
  def selection(w):
   c=context(w);ref=reference(c,['Tomato Soup'],existing=stable(c,'soup'),wording='soup',q=quantity(text='2 portions'))
   ref['historical_recipe_selected']=True;return decision(c,[ref],intent='clarification',scope='preserve')
  self.output=selection;self.send('the Tomato Soup','select')
  p=self.store.pending(CHAT)[0];self.assertEqual(p.payload['additional'][0]['fact_id'],fid)
  self.assertEqual(json.loads(p.payload['additional'][0]['historical_offer'])['selection_event_id'],'select')
  before=len(self.runner.calls);self.send('yes','yes');self.assertEqual(len(self.runner.calls),before);self.assertEqual(len(self.f.intake()),2)
 def test_restatement_retains_stable_fact_and_remove_freezes_only_remaining_eggs(self):
  self.seed('vegetables');f=self.draft().unplanned_items[0]
  def restate(w):
   c=context(w);r=reference(c,[],existing=stable(c,'carrots'),wording='carrots',q=quantity(text='2 portions'),identity='preserve')
   return decision(c,[r],intent='new_report')
  self.output=restate;self.send('I had eggs and 2 carrots','repeat')
  self.assertEqual(self.draft().unplanned_items[0].fact_id,f.fact_id);self.assertEqual(len(self.draft().clarifications),1)
  self.output=lambda w:decision(context(w),[reference(context(w),[],existing=stable(context(w),'carrots'),wording='carrots',identity='preserve',disposition='REMOVE_EXISTING_FACT')],intent='correction')
  self.send('no carrots','remove');self.assertEqual(self.store.pending(CHAT)[0].payload['additional'],[])
 def test_historical_correction_can_retrieve_a_different_food(self):
  self.seed('vegetables');f=self.draft().unplanned_items[0]
  def correction(w):
   c=context(w);return decision(c,[reference(c,[],existing=stable(c,'carrots'),wording='soup',q=quantity(text='2 portions'),operation='correction')],intent='correction')
  self.output=correction
  self.historical=lambda w:dict(retrieval_fingerprint=w['retrieval_fingerprint'],matches=[dict(fact_id=q['fact_id'],matching_candidate_ids=[c['candidate_id'] for c in q['candidates'] if c['name']=='Tomato Soup'],selected_candidate_id=next(c['candidate_id'] for c in q['candidates'] if c['name']=='Tomato Soup'),explicit_identity=True) for q in w['retrievals']])
  self.send('Actually soup','correct');p=self.store.pending(CHAT)[0];self.assertEqual(p.payload['additional'][0]['fact_id'],f.fact_id)
  self.assertEqual(p.payload['additional'][0]['food_text'],'soup')
 def test_invalid_id_and_stale_retrieval_do_not_persist_report_facts(self):
  # Independent runs of the same initial message must leave the saved state absent.
  for mode in ['id','fingerprint']:
   self.output=lambda w:decision(context(w),[reference(context(w),[],wording='soup',q=quantity(text='2 portions'))],scope='complete')
   self.historical=lambda w:dict(retrieval_fingerprint='stale' if mode=='fingerprint' else w['retrieval_fingerprint'],matches=[dict(fact_id=q['fact_id'],matching_candidate_ids=['outside'],selected_candidate_id=None,explicit_identity=False) for q in w['retrievals']])
   reply=self.send('I had soup',mode)
   self.assertIn('unchanged',reply);self.assertFalse(self.state.list_active_meal_report_drafts(CHAT));self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())
   diag=self.f.catalog._connection.execute('select category from meal_report_continuation_diagnostics where source_event_id=?',(mode,)).fetchone()
   self.assertEqual(diag[0],'target_validation_rejection')
 def test_oct16_coffee_cake_zero_authority_is_not_fabricated(self):
  self.output=lambda w:decision(context(w),[reference(context(w),['Scrambled Eggs'],planned='item_1',wording='eggs',q=quantity('as_recommended',None)),reference(context(w),[],wording='coffee cake',q=quantity('count','1',text='1 piece'))],scope='complete')
  reply=self.send('recommended eggs and 1 piece of coffee cake','coffee')
  f=self.draft().unplanned_items[0];self.assertEqual((f.food_text,f.quantity_text),('coffee cake','1 piece'))
  self.assertEqual(f.historical_offer.choices,());self.assertIsNone(f.food);self.assertIsNone(f.official_servings)
  self.assertIn('No verified matching historical',reply);self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())
 def test_retrieved_similarities_rejected_by_ai_remain_unresolved(self):
  self.output=lambda w:decision(context(w),[reference(context(w),[],wording='chicken soup',q=quantity(text='2 portions'))],scope='complete')
  self.historical=lambda w:dict(retrieval_fingerprint=w['retrieval_fingerprint'],matches=[dict(fact_id=q['fact_id'],matching_candidate_ids=[],selected_candidate_id=None,explicit_identity=False) for q in w['retrievals']])
  self.send('I had chicken soup','not-a-match');f=self.draft().unplanned_items[0]
  self.assertEqual(f.historical_offer.choices,());self.assertIsNone(f.food)
  self.assertEqual(len(self.runner.calls),2);self.assertFalse(self.f.intake())
 def test_concurrent_draft_change_during_retrieval_is_not_overwritten(self):
  self.seed('vegetables');saved=self.draft()
  self.output=lambda w:decision(context(w),[reference(context(w),[],existing=stable(context(w),'carrots'),wording='soup',q=quantity(text='2 portions'),operation='correction')],intent='correction')
  def change(inputs):
   if 'historical_world' in inputs:
    with self.f.catalog._connection:self.f.catalog._connection.execute("update meal_report_drafts set revision=revision+1,last_prompt='concurrent edit' where draft_id=?",(saved.draft_id,))
  self.runner.after=change
  self.historical=lambda w:dict(retrieval_fingerprint=w['retrieval_fingerprint'],matches=[dict(fact_id=q['fact_id'],matching_candidate_ids=[],selected_candidate_id=None,explicit_identity=False) for q in w['retrievals']])
  reply=self.send('Actually soup','stale');self.assertIn('unchanged',reply)
  self.assertEqual(self.draft().last_prompt,'concurrent edit');self.assertEqual(self.draft().unplanned_items,saved.unplanned_items)
  self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())
 def test_future_and_after_asof_records_do_not_enter_retrieval(self):
  from nutrition_optimizer.historical_retrieval import retrieve
  with self.f.catalog._connection:
   self.f.catalog._connection.execute("update fd_menu_occurrences set service_date=? where nutrition_snapshot_id in (select snapshot_id from nutrition_snapshots where json_extract(snapshot_json,'$.name')='Tomato Soup')",((DAY+timedelta(days=1)).isoformat(),))
   self.f.catalog._connection.execute("update fd_menu_occurrences set first_observed_at=? where nutrition_snapshot_id in (select snapshot_id from nutrition_snapshots where json_extract(snapshot_json,'$.name')='Lentil Soup')",((T0+timedelta(days=1)).isoformat(),))
  self.assertEqual(retrieve(self.f.catalog,'soup',DAY,self.f.clock.now()),())
 def test_historical_invalid_json_and_upstream_failure_leave_saved_facts_unchanged(self):
  base=self.runner
  self.output=lambda w:decision(context(w),[reference(context(w),[],wording='soup',q=quantity(text='2 portions'))],scope='complete')
  for label,completion,category in [('json',subprocess.CompletedProcess([],0,'{broken',''),'invalid_json'),('runtime',subprocess.CompletedProcess([],1,'','unavailable'),'model_not_completed')]:
   def runner(command,**kw):
    inputs=json.loads(json.loads(command[-1])['args']['input'])
    return completion if 'historical_world' in inputs else base(command,**kw)
   self.interpreter._task._runner=runner
   reply=self.send('I had soup',label);self.assertIn("couldn't process",reply)
   self.assertFalse(self.state.list_active_meal_report_drafts(CHAT));self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())
   diag=self.f.catalog._connection.execute('select category from meal_report_continuation_diagnostics where source_event_id=?',(label,)).fetchone();self.assertEqual(diag[0],category)
 def test_candidate_handle_collision_fails_closed_before_selection(self):
  self.output=lambda w:decision(context(w),[reference(context(w),[],wording='soup',q=quantity(text='2 portions'))],scope='complete')
  with patch('nutrition_optimizer.historical_retrieval.retrieval_id',return_value='collision'):
   reply=self.send('I had soup','collision')
  self.assertIn('unchanged',reply);self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
  code=self.f.catalog._connection.execute('select error_code from meal_report_continuation_diagnostics where source_event_id=?',('collision',)).fetchone()[0]
  self.assertEqual(code,'historical_candidate_handle_collision')

 def test_coordinator_publishes_count_unit_null_to_the_model(self):
  from nutrition_optimizer.meal_report_whole_message import SemanticQuantity
  from pydantic import ValidationError
  self.seed('soup','unique')
  request=json.loads(self.runner.calls[0]['input'])
  self.assertIn('conversation_world',request)
  alternatives=self.runner.calls[0]['schema']['$defs']['SemanticQuantity']['oneOf']
  count=next(s for s in alternatives if s['properties']['kind']['const']=='count')
  self.assertEqual(count['properties']['unit'],{'type':'null'})
  with self.assertRaises(ValidationError):SemanticQuantity(kind='count',value='1',unit='piece',text='1 piece')
  SemanticQuantity(kind='count',value='1',unit=None,text='1 piece')
  from tests.test_phase3c_contract import NODE,SCHEMA_ENGINE
  if NODE.is_file() and SCHEMA_ENGINE.is_file():
   from copy import deepcopy
   good=self.output(request['conversation_world']);bad=deepcopy(good)
   bad['references'][-1]['quantity']['unit']='piece'
   compiled=subprocess.run([str(NODE),'benchmarks/phase3c/schema_probe.mjs',str(SCHEMA_ENGINE)],
       input=json.dumps(dict(schema=self.runner.calls[0]['schema'],payloads=[good,bad])),
       capture_output=True,text=True,check=True,timeout=15)
   self.assertEqual(json.loads(compiled.stdout),[True,False])
