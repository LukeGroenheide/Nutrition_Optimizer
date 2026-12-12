"""System-wide semantic continuation, real SQLite and transport boundaries."""

from tests.catalog_plan_fixture import pin_fixture_plan
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
import json
import sqlite3
import subprocess
import unittest
from unittest.mock import patch

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore, ReportConfirmationConfig
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, PILOT_MODEL_REF
from nutrition_optimizer.semantic_continuation import SemanticContinuationConfig, build_conversation_world
from tests import test_semantic_report_pilot as pilot
from tests.test_whole_message_report import claim, report
from tests.test_meal_report_world import CHAT, DAY, T0, menu_food
from tests.test_food_resolution import mapped, menu_day


def turn(intent, context=None, facts=None, target=None, candidates=(), scope='preserve', proposal=None, shake=None, information_scope='matching'):
    # Older authority fixtures express claims; translate only in tests into the
    # new explicit model contract. Production accepts no implicit disposition.
    existing=(context or {}).get('pending_draft') or {}
    targets={f['draft_fact_id']:f['stable_fact_key'] for f in existing.get('facts',[])}
    references=[]
    if facts:
        for claim in facts.get('claims',[]):
            local=claim.get('target_draft_fact_id')
            if local is None and claim.get('plan_item_id') is not None:
                local=next((f['draft_fact_id'] for f in existing.get('facts',[]) if f['plan_item_id']==claim['plan_item_id']),None)
            references.append(dict(disposition='TARGET_EXISTING_FACT' if local else 'CREATE_NEW_FACT',
                target_fact_id=targets.get(local,local),identity_disposition='match',candidate_ids=[claim['food_id']],plan_item_id=claim.get('plan_item_id'),
                reference_text=claim['reference_text'],action=claim['action'],operation=claim['operation'],
                quantity=claim['quantity'],historical_recipe_selected=claim.get('historical_recipe_selected',False)))
        for entry in facts.get('unresolved',[]):
            local=entry.get('target_draft_fact_id')
            references.append(dict(disposition='TARGET_EXISTING_FACT' if local else 'CREATE_NEW_FACT',
                target_fact_id=targets.get(local,local),identity_disposition='match',candidate_ids=entry['candidate_ids'],plan_item_id=None,
                reference_text=entry['reference_text'],action='eaten',operation=entry.get('operation','state'),
                quantity=entry.get('quantity'),historical_recipe_selected=False))
    return dict(intent=intent,context_id=context['context_id'] if context else None,
        proposal_id=proposal,shake_id=shake,information_scope=information_scope if intent=='information' else None,
        information_fact_id=targets.get(target,target) if intent=='information' else None,
        candidate_ids=list(candidates),completion_state=scope,references=references)


def context(world, slot='breakfast'):
    return next(c for c in world['contexts'] if c['meal_slot']==slot)


def food(c, name):
    return next(f for f in c['candidates'] if f['name']==name)


def target(c, name):
    return next(f['draft_fact_id'] for f in c['pending_draft']['facts'] if f['name']==name)


def initial(world, *, scope='complete'):
    c=context(world)
    egg=food(c,'Scrambled Eggs')
    unresolved=dict(reference_text='sausages',reason='ambiguous_food',candidate_ids=[food(c,n)['food_id'] for n in ('Chicken Breakfast Sausage','Vegan Sausage Patties')],
        quantity=dict(kind='count',value='2',unit=None,text='2 sausages'),
        target_draft_fact_id=next((f['draft_fact_id'] for f in (c.get('pending_draft') or {}).get('facts',[]) if f['name']=='sausages'),None))
    facts=report(claim(egg['food_id'],'eggs','as_recommended',plan_item_id=egg['active_plan_item_ids'][0],text='recommended amount'))
    facts['unresolved']=[unresolved]
    return turn('new_report',c,facts,scope=scope)


class Runner:
    def __init__(self, payload):
        self.payload=payload
        self.calls=[]
        self.after=None
    def __call__(self, command, **kwargs):
        params=json.loads(command[-1])['args'];self.calls.append(params)
        data=json.loads(params['input']);w=data['conversation_world']
        output=self.payload(w) if callable(self.payload) else self.payload
        if self.after:self.after()
        return subprocess.CompletedProcess(command,0,json.dumps({'ok':True,'toolName':'llm-task','source':'plugin','output':{'details':{'json':output,'model':'gpt-6-luna','provider':'openai'}}}))


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.f=pilot.SemanticReportPilotTests('test_recommended_eggs_use_exact_frozen_amount_without_ounces');self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.f.save(self.f.eggs());self.state=self.f.state
        self.runner=Runner(initial)
        self.interpreter=OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=self.runner,model_ref=PILOT_MODEL_REF)
        self.store=MealReportProposalStore(self.state)
    def handler(self):
        return MessageScopedMealReportMessageHandler(self.f.sender,ApplicationMessagingConfig(expected_chat_guid=CHAT),self.f.legacy,
            catalog_path=self.f.catalog.path,clock=self.f.clock,pilot_config=self.f.config,pilot_interpreter=self.interpreter,
            confirmation_config=ReportConfirmationConfig(True,CHAT),continuation_config=SemanticContinuationConfig(True,CHAT))
    def send(self,text,guid):
        now=self.f.clock.now()+timedelta(seconds=1)
        self.f.clock=NutritionApplicationClock(lambda:now)
        with patch.object(self.f.legacy,'interpret_report_routing',side_effect=AssertionError('narrow router reached')):
            self.handler().handle(IncomingMessage(guid,text,None,CHAT,False,sent_at=self.f.clock.now()))
        return self.f.sender.calls[-1][1]
    def draft(self):return self.state.list_active_meal_report_drafts(CHAT)[0]
    def test_unbound_recommendation_request_does_not_deny_existing_plan(self):
        self.runner.payload=lambda w:turn('legacy_request')
        reply=self.send('Change that recommendation','unbound-request')
        self.assertNotIn("don't have an active meal plan",reply)
        self.assertIn('breakfast',reply)
        self.assertEqual(self.state.load_meal_report_message_event('unbound-request').outcome_type,'routing_failure')
        self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())
        self.assertEqual(self.state.load_meal_plan(self.f.active.plan_id).status,'active')
        calls=len(self.runner.calls)
        self.assertEqual(self.send('Change that recommendation','unbound-request'),reply)
        self.assertEqual(len(self.runner.calls),calls)

    def test_unbound_request_with_multiple_meals_preserves_both_contexts(self):
        lunch=self.state.save_meal_plan(pin_fixture_plan(self.state,MealPlan(DAY,2,(
            PlannedMealItem(self.f.fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),
        ))),created_at=T0+timedelta(hours=1))
        self.runner.payload=lambda w:turn('legacy_request')
        reply=self.send('Change that recommendation','unbound-multiple')
        self.assertNotIn("don't have an active meal plan",reply)
        self.assertIn('breakfast',reply);self.assertIn('lunch',reply)
        self.assertEqual(self.state.load_meal_report_message_event('unbound-multiple').outcome_type,'ambiguous_meal_context')
        self.assertEqual(self.state.load_meal_plan(lunch.plan_id).status,'active')
        self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())

    def test_unbound_request_without_active_meals_retains_no_plan_response(self):
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("UPDATE meal_plans SET status='superseded'")
        self.runner.payload=lambda w:turn('legacy_request')
        reply=self.send('Change that recommendation','unbound-no-plan')
        self.assertIn("don't have an active meal plan",reply)
        self.assertFalse(self.f.intake())

    def test_legacy_nonintake_reclassification_failure_is_diagnosed(self):
        self.runner.payload=lambda w:turn('legacy_request',context(w))
        self.send('Change that recommendation','legacy-mismatch')
        diagnostic=self.f.catalog._connection.execute(
            'SELECT stage,error_code FROM meal_report_continuation_diagnostics WHERE source_event_id=?',
            ('legacy-mismatch',)).fetchone()
        self.assertIsNotNone(diagnostic)
        self.assertEqual(tuple(diagnostic),('legacy_interpretation','legacy_request_intent_mismatch'))
        self.assertFalse(self.state.list_active_meal_report_drafts(CHAT))
        self.assertFalse(self.f.intake())

    def test_typed_replacement_cannot_retarget_after_plan_changes_during_inference(self):
        def output(w):
            payload=turn('replacement_request',context(w))
            payload.update(replacement_mode='targeted',replacement_plan_item_ids=['item_1'])
            return payload
        self.runner.payload=output
        self.runner.after=lambda:self.state.save_meal_plan(pin_fixture_plan(self.state,self.f.active.plan),
            created_at=T0+timedelta(hours=2))
        self.send('Replace that recommended food','stale-replacement')
        self.assertNotEqual(self.state.load_active_meal_plan(DAY,1).plan_id,self.f.active.plan_id)
        self.assertIsNone(self.state.load_meal_recommendation_replacement_dispatch('stale-replacement'))
        self.assertFalse(self.f.intake());self.assertFalse(self.store.pending(CHAT))

    def test_failed_nonintake_request_does_not_hold_another_meals_confirmation(self):
        def breakfast(w):
            c=context(w);egg=food(c,'Scrambled Eggs')
            return turn('new_report',c,report(claim(egg['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.runner.payload=breakfast;self.send('I ate the eggs','breakfast-proposal')
        original=self.store.pending(CHAT)[0]
        self.state.save_meal_plan(pin_fixture_plan(self.state,MealPlan(DAY,2,(
            PlannedMealItem(self.f.fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),
        ))),created_at=T0+timedelta(hours=1))
        self.runner.payload=lambda w:turn('legacy_request',context(w,'lunch'))
        self.send('Change the lunch recommendation','lunch-mismatch')
        row=self.f.catalog._connection.execute(
            'SELECT proposal_ids_json FROM meal_report_continuation_diagnostics WHERE source_event_id=?',
            ('lunch-mismatch',)).fetchone()
        self.assertEqual(json.loads(row[0]),[])
        self.assertEqual(self.store.load(original.proposal_revision_id).payload_json,original.payload_json)
        self.assertEqual(self.store.load(original.proposal_revision_id).status,'awaiting_confirmation')
        self.assertFalse(self.f.intake())

    def test_exact_october15_sequence_no_duplicate_or_completion_question(self):
        self.send('I had the recommended amount of eggs and 2 sausages','initial')
        d=self.draft();fid=d.unplanned_items[0].fact_id
        self.assertEqual(d.report_scope,'complete');self.assertEqual(d.planned_items[0].official_servings,Decimal('2'))
        self.runner.payload=lambda w:turn('information',context(w),target=target(context(w),'sausages'),candidates=[food(context(w),n)['food_id'] for n in ('Chicken Breakfast Sausage','Vegan Sausage Patties')])
        reply=self.send('what is availability','options')
        self.assertIn('Chicken Breakfast Sausage',reply);self.assertIn('Vegan Sausage Patties',reply);self.assertEqual(self.draft(),d)
        def turkey(w):
            c=context(w);r=report();r['unresolved']=[dict(reference_text='turkey sausage',reason='unrecognized_reference',candidate_ids=[],quantity=None,target_draft_fact_id=target(c,'sausages'))]
            return turn('clarification',c,r)
        self.runner.payload=turkey
        reply=self.send('it was turkey sausage I think','turkey')
        d=self.draft();self.assertEqual(d.unplanned_items[0].fact_id,fid);self.assertEqual(d.unplanned_items[0].food_text,'turkey sausage')
        self.assertEqual(d.unplanned_items[0].quantity_text,'2 sausages');self.assertEqual(d.report_scope,'complete')
        self.assertEqual(len(d.clarifications),1);self.assertIn('turkey sausage',reply);self.assertNotIn('Anything else',reply)
        self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())
        self.assertEqual(len(self.runner.calls),3);self.assertFalse(self.f.legacy.calls)
        self.assertEqual(self.f.catalog._connection.execute('select count(*) from meal_report_continuation_events').fetchone()[0],3)
    def test_short_answer_resolves_retained_fact_and_freezes_then_yes_has_no_model(self):
        self.send('initial report','initial')
        def answer(w):
            c=context(w);r=report(claim(food(c,'Vegan Sausage Patties')['food_id'],'vegan patties','count',value='2',text='2 sausages',target_draft_fact_id=target(c,'sausages')))
            return turn('clarification',c,r)
        self.runner.payload=answer;self.send('the vegan ones','answer')
        p=self.store.pending(CHAT)[0];self.assertIn('Vegan Sausage Patties',p.confirmation_text);self.assertFalse(self.f.intake())
        calls=len(self.runner.calls);self.send('yes','approval');self.assertEqual(len(self.runner.calls),calls)
        self.assertEqual({i.record.name:i.official_servings for i in self.f.intake()},{'Scrambled Eggs':Decimal('2'),'Vegan Sausage Patties':Decimal('2')})
    def test_breakfast_after_lunch_and_two_drafts_require_semantic_context(self):
        self.send('breakfast initial','breakfast')
        lunch=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(PlannedMealItem(self.f.fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),))),created_at=T0+timedelta(hours=1))
        def lunch_report(w):
            c=context(w,'lunch');f=food(c,'Lunch Rice');return turn('new_report',c,report(claim(f['food_id'],'rice','unspecified',plan_item_id='item_1')),scope='partial')
        self.runner.payload=lunch_report;self.send('some rice at lunch','lunch')
        self.assertEqual(len(self.state.list_active_meal_report_drafts(CHAT)),2)
        self.runner.payload=lambda w:turn('information',context(w),target=target(context(w),'sausages'),candidates=[food(context(w),'Vegan Sausage Patties')['food_id']])
        self.send('which sausage options','breakfast-options')
        self.assertEqual(len(self.runner.calls[-1]['input'])>0,True)
        self.assertEqual(self.state.load_meal_plan(lunch.plan_id).status,'active')
    def test_full_availability_survives_refresh_and_restart_and_nonplanned_food_report(self):
        before=build_conversation_world(self.state,CHAT,self.f.clock,None)
        names={f['name'] for f in context(before.semantic)['candidates']}
        self.assertIn('Vegan Sausage Patties',names)
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',((menu_food(999,'New Menu Only'),'New'),))),requested_start=DAY,requested_end=DAY,observed_at=T0+timedelta(hours=2))
        after=build_conversation_world(self.state,CHAT,self.f.clock,None)
        self.assertEqual({f['name'] for f in context(after.semantic)['candidates']},names)
        self.assertNotIn('New Menu Only',names)
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Vegan Sausage Patties')['food_id'],'vegan sausage','count',value='2')),scope='complete')
        self.send('I had two vegan patties','unplanned');self.assertTrue(self.store.pending(CHAT));self.assertFalse(self.f.intake())
    def test_recommended_eggs_and_nonrecommended_biscuit_are_reportable(self):
        def output(w):
            c=context(w)
            return turn('new_report',c,report(
                claim(food(c,'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1'),
                claim(food(c,'Biscuit')['food_id'],'biscuit','count',value='1',text='1 biscuit')),scope='complete')
        self.runner.payload=output
        self.send('I had the recommended amount of eggs and 1 biscuit','eggs-biscuit')
        p=self.store.pending(CHAT)[0]
        self.assertIn('Biscuit',p.confirmation_text);self.assertFalse(self.f.intake())
        calls=len(self.runner.calls);self.send('yes','biscuit-yes')
        self.assertEqual(len(self.runner.calls),calls)
        self.assertEqual({i.record.name:i.official_servings for i in self.f.intake()},{'Scrambled Eggs':Decimal('2'),'Biscuit':Decimal('1')})
    def test_choice_identity_survives_approved_catalog_materialization(self):
        def output(w):
            c=context(w);facts=report(claim(food(c,'Biscuit')['food_id'],'one biscuit','count',value='1'))
            facts['unresolved']=[dict(reference_text='bread',reason='ambiguous_food',candidate_ids=[food(c,n)['food_id'] for n in ('Biscuit','Cinnamon Rolls')],
                quantity=dict(kind='count',value='2',unit=None,text='2 breads'),target_draft_fact_id=None)]
            return turn('new_report',c,facts,scope='partial')
        self.runner.payload=output;self.send('two breads and also one biscuit','materialize')
        d=self.draft();ambiguous=next(f for f in d.unplanned_items if f.food_text=='bread')
        w=build_conversation_world(self.state,CHAT,self.f.clock,None).semantic
        self.assertEqual(len(context(w)['pending_draft']['clarifications'][0]['candidate_ids']),2)
        def amount(w):
            from tests.test_semantic_continuity import decision,reference,stable,quantity
            c=context(w)
            return decision(c,[reference(c,[],existing=stable(c,'bread'),wording='bread',q=quantity(value='3',text='3 breads'),identity='preserve')],intent='clarification')
        self.runner.payload=amount;reply=self.send('make that three breads; same unresolved choices','amount')
        after=next(f for f in self.draft().unplanned_items if f.fact_id==ambiguous.fact_id)
        self.assertEqual(after.identity_status,'unresolved');self.assertEqual(after.quantity_text,'3 breads')
        self.assertEqual(len(self.draft().clarifications[0].candidate_keys),2)
        self.assertIn('Biscuit',reply);self.assertIn('Cinnamon Rolls',reply);self.assertFalse(self.f.intake())
    def test_invalid_json_or_unknown_context_preserves_draft(self):
        self.send('initial','initial');before=self.draft()
        for i,payload in enumerate(({'invalid':True},turn('information',{'context_id':'context_999'}))):
            self.runner.payload=payload;self.send('follow up',f'bad-{i}');self.assertEqual(self.draft(),before)
        self.assertFalse(self.f.intake())
    def test_stale_draft_during_model_does_not_rebase(self):
        self.send('initial','initial');before=self.draft()
        self.runner.payload=lambda w:turn('information',context(w),candidates=[])
        def stale():
            self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=before.persisted_plan,current_draft=before,
                planned_items=before.planned_items,unplanned_items=before.unplanned_items,clarifications=before.clarifications,
                last_prompt='concurrent turn',source_event_id='concurrent',intent='meal_report',report_scope='partial')
        self.runner.after=stale;reply=self.send('options','stale')
        self.assertIn('unchanged',reply);self.assertEqual(self.draft().last_prompt,'concurrent turn');self.assertFalse(self.f.intake())
    def test_pending_shake_does_not_consume_meal_clarification(self):
        self.send('initial','initial')
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("INSERT INTO shake_intake(local_date,shake_slot,chat_guid,reminder_claimed_at,status) VALUES (?,'breakfast_shake',?,?,'pending')",(DAY.isoformat(),CHAT,T0.isoformat()))
        self.runner.payload=lambda w:turn('information',context(w),target=target(context(w),'sausages'),candidates=[food(context(w),'Vegan Sausage Patties')['food_id']])
        self.send('which ones are there','options')
        self.assertEqual(self.state.pending_shakes(DAY,CHAT),('breakfast_shake',))
        self.assertEqual(len(json.loads(self.runner.calls[-1]['input'])['conversation_world']['pending_shakes']),1)
    def test_pending_proposal_does_not_intercept_other_context(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('breakfast eggs','breakfast');p=self.store.pending(CHAT)[0]
        self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(PlannedMealItem(self.f.fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),))),created_at=T0+timedelta(hours=1))
        self.runner.payload=lambda w:turn('new_report',context(w,'lunch'),report(claim(food(context(w,'lunch'),'Lunch Rice')['food_id'],'rice','unspecified',plan_item_id='item_1')),scope='partial')
        self.send('some lunch rice','lunch')
        self.assertEqual(self.store.load(p.proposal_revision_id),p)
        self.send('yes','ambiguous-yes');self.assertFalse(self.f.intake())
    def test_complete_other_meal_plus_addition_preserves_pending_proposal(self):
        # Deterministic downstream regression: semantic selection is supplied here;
        # fresh live inference is retained separately in the field-lab evidence.
        self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(
            PlannedMealItem(self.f.fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),
        ))),created_at=T0)
        self.runner.payload=lambda w:turn('new_report',context(w,'lunch'),report(
            claim(food(context(w,'lunch'),'Lunch Rice')['food_id'],'rice','count',value='1',text='1 rice',plan_item_id='item_1')),
            scope='complete')
        self.send('I had one lunch rice','pending-lunch')
        previous=self.store.pending(CHAT)[0]
        self.runner.payload=lambda w:turn('new_report',context(w),report(
            claim(food(context(w),'Scrambled Eggs')['food_id'],'everything','as_recommended',plan_item_id='item_1'),
            claim(food(context(w),'Biscuit')['food_id'],'biscuit','count',value='1',text='1 biscuit')),
            scope='complete')
        reply=self.send('I had everything and one biscuit','other-meal-plus-addition')
        self.assertIn('breakfast',reply)
        self.assertIn('Scrambled Eggs',reply)
        self.assertIn('1 × Biscuit',reply)
        self.assertEqual(self.store.load(previous.proposal_revision_id),previous)
        self.assertEqual(len(self.store.pending(CHAT)),2)
        self.assertFalse(self.f.intake())

    def test_semantically_selected_review_allows_yes_with_another_meal_pending(self):
        from nutrition_optimizer.confirmation_binding import latest_presentation, admit_confirmation
        # Distinct complete proposals; model selection alone may not commit.
        self.runner.payload=lambda w:turn('new_report',context(w),report(
            claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('breakfast eggs','review-breakfast')
        breakfast=self.store.pending(CHAT)[0]
        self.state.save_meal_plan(pin_fixture_plan(self.state,MealPlan(DAY,2,(
            PlannedMealItem(self.f.fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),
        ))),created_at=T0)
        self.runner.payload=lambda w:turn('new_report',context(w,'lunch'),report(
            claim(food(context(w,'lunch'),'Lunch Rice')['food_id'],'rice','count',value='1',text='one rice',plan_item_id='item_1')),scope='complete')
        self.send('one lunch rice','review-lunch')
        lunch=next(p for p in self.store.pending(CHAT) if p.plan_id!=breakfast.plan_id)
        self.send('yes','ambiguous-review-yes')
        self.assertFalse(self.f.intake())
        self.runner.payload=lambda w:turn('confirmation',context(w),proposal=context(w)['proposal_id'])
        sent_before_review=self.f.clock.now()
        self.send('confirm breakfast','explicit-breakfast-selection')
        self.assertFalse(self.f.intake())
        presentation=latest_presentation(self.store.connection,CHAT)
        self.assertEqual(presentation['receipt_source'],'explicit_review')
        self.assertEqual(presentation['proposal_revision_id'],breakfast.proposal_revision_id)
        # Restart retains the exact target proof, without matching any wording.
        with OfficialNutritionCatalog(self.f.catalog.path) as catalog:
            restarted=MealReportProposalStore(DurableMealState(catalog))
            self.assertTrue(restarted.explicit_review_requested('explicit-breakfast-selection',CHAT,breakfast))
            self.assertFalse(restarted.explicit_review_requested('explicit-breakfast-selection',CHAT,lunch))
        # A delayed or timestamp-free yes cannot borrow this newer review.
        for guid,sent in [('delayed-review',sent_before_review),('missing-review-time',None)]:
            message=IncomingMessage(guid,'yes',None,CHAT,False,sent_at=sent)
            admit_confirmation(self.store.connection,message,self.f.clock.now())
            self.store.respond(chat_guid=CHAT,user_text='yes',source_event_id=guid,clock=self.f.clock,calendar=None)
            self.assertFalse(self.f.intake())
        self.send('yes','selected-reviewed-yes')
        self.assertEqual(self.store.load(breakfast.proposal_revision_id).status,'committed')
        self.assertEqual(self.store.load(lunch.proposal_revision_id),lunch)
        self.assertEqual(len(self.f.intake()),1)
        # A process restart/redelivery of the committed GUID stays idempotent.
        self.send('yes','selected-reviewed-yes')
        self.assertEqual(len(self.f.intake()),1)

    def test_ambiguous_context_is_not_guessed(self):
        self.send('initial','initial');before=self.draft()
        self.runner.payload=turn('unresolved');self.send('that one','ambiguous');self.assertEqual(self.draft(),before)
    def test_correction_revises_existing_fact_in_frozen_proposal(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('recommended eggs','initial');p=self.store.pending(CHAT)[0]
        def correction(w):
            c=context(w);return turn('proposal_revision',c,report(claim(food(c,'Scrambled Eggs')['food_id'],'eggs','measure',value='4',unit='oz',plan_item_id='item_1',operation='correction',target_draft_fact_id=target(c,'Scrambled Eggs'))),proposal=c['proposal_id'])
        self.runner.payload=correction;self.send('actually four ounces of eggs','correction')
        revised=self.store.pending(CHAT)[0];self.assertEqual(revised.revision,1);self.assertEqual(revised.previous_revision_id,p.proposal_revision_id)
        self.assertIn('4 oz Scrambled Eggs',revised.confirmation_text);self.assertFalse(self.f.intake())
        self.send('yes','approval');self.assertEqual(self.f.intake()[0].official_servings,Decimal('1'))
    def test_admission_blocks_racing_yes(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('eggs','initial')
        self.runner.payload=lambda w:turn('information',context(w),candidates=[food(context(w),'Scrambled Eggs')['food_id']])
        self.runner.after=lambda:self.send('yes','racing-yes')
        self.send('what did you mean','information');self.assertFalse(self.f.intake())
    def test_gate_requires_confirmation_and_exact_chat(self):
        for env in ({},{'NUTRITION_OPTIMIZER_SEMANTIC_CONTINUATION_ENABLED':'true'},
            {'NUTRITION_OPTIMIZER_SEMANTIC_CONTINUATION_ENABLED':'true','NUTRITION_OPTIMIZER_SEMANTIC_CONTINUATION_CHAT_GUID':'*'}):
            self.assertFalse(SemanticContinuationConfig.from_env(env).accepts(CHAT))

    def test_unresolved_proposal_revision_returns_to_draft_atomically(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('eggs','initial');p=self.store.pending(CHAT)[0]
        def uncertain(w):
            c=context(w);return turn('proposal_revision',c,report(claim(food(c,'Scrambled Eggs')['food_id'],'eggs','unspecified',plan_item_id='item_1',operation='correction',target_draft_fact_id=target(c,'Scrambled Eggs'))),proposal=c['proposal_id'])
        self.runner.payload=uncertain;reply=self.send('actually I am not sure how much eggs','revision')
        self.assertEqual(self.store.load(p.proposal_revision_id).status,'superseded');self.assertFalse(self.store.pending(CHAT))
        self.assertEqual(len(self.draft().clarifications),1);self.assertNotIn('Anything else',reply);self.assertFalse(self.f.intake())
    def test_explicit_identity_correction_revalidates_new_additional_food(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Vegan Sausage Patties')['food_id'],'vegan patties','count',value='2')),scope='complete')
        self.send('two vegan patties','initial');p=self.store.pending(CHAT)[0]
        def correction(w):
            c=context(w);return turn('proposal_revision',c,report(claim(food(c,'Breakfast Potatoes')['food_id'],'potatoes','measure',value='4',unit='oz',operation='correction',target_draft_fact_id=target(c,'vegan patties'))),proposal=c['proposal_id'])
        self.runner.payload=correction;self.send('correction: it was four ounces of potatoes','correction')
        revised=self.store.pending(CHAT)[0];self.assertEqual(revised.revision,1);self.assertIn('Breakfast Potatoes',revised.confirmation_text)
        self.assertNotIn('Vegan Sausage Patties',revised.confirmation_text);self.assertFalse(self.f.intake())
    def test_missing_clarification_target_does_not_append_a_second_fact(self):
        self.send('initial','initial');before=self.draft()
        self.runner.payload=lambda w:turn('clarification',context(w),report(unresolved=[dict(reference_text='unknown food',reason='unrecognized_reference',candidate_ids=[],quantity=None,target_draft_fact_id=None)]))
        self.send('a short answer','missing-target');self.assertEqual(self.draft(),before)
    def test_replay_after_restart_uses_stored_outcome_without_model(self):
        self.send('initial','initial');before=self.draft();calls=len(self.runner.calls)
        with patch.object(self.interpreter,'interpret_continuation',side_effect=AssertionError('replay called model')):
            self.send('initial','initial')
        self.assertEqual(len(self.runner.calls),calls);self.assertEqual(self.draft(),before)
    def test_information_rejects_candidate_from_another_context(self):
        self.send('initial','initial');before=self.draft()
        self.runner.payload=lambda w:turn('information',context(w),candidates=['food_9999'])
        self.send('options','invalid-candidate');self.assertEqual(self.draft(),before);self.assertFalse(self.f.intake())
    def test_changed_context_during_model_cannot_apply_or_freeze(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.runner.after=lambda:self.state.save_meal_plan(pin_fixture_plan(self.state, self.f.active.plan),created_at=T0+timedelta(hours=1))
        self.send('eggs','stale-context');self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())
    def test_schema_snapshot_is_immutable(self):
        with self.assertRaises(sqlite3.IntegrityError):
            with self.f.catalog._connection:
                self.f.catalog._connection.execute("UPDATE meal_plan_availability SET occurrence_ids_json='[]'")
    def test_same_guid_in_flight_does_not_overwrite_the_original_turn(self):
        self.runner.after=lambda:self.send('initial','initial')
        self.send('initial','initial');self.assertEqual(len(self.runner.calls),1);self.assertEqual(len(self.draft().unplanned_items),1)
    def delivered_breakfast_shake(self):
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("UPDATE meal_plans SET status='applied' WHERE plan_id=?",(self.f.active.plan_id,))
        self.assertTrue(self.state.claim_shake_reminder(self.f.active.plan_id,CHAT,claimed_at=T0))
        self.state.mark_shake_reminder_delivered(self.f.active.plan_id,CHAT,delivered_at=T0)

    def test_done_after_delivered_shake_reminder_logs_once_without_a_proposal(self):
        self.delivered_breakfast_shake()
        self.assertEqual(self.send('Done!','reminder-completion'),'Logged your breakfast shake.')
        shake=self.state.load_shake(DAY,'breakfast_shake')
        self.assertEqual((shake['status'],shake['resolution_source_event_id']),('confirmed','reminder-completion'))
        self.assertEqual(tuple(shake[x] for x in ('calories_kcal','protein_g','carbohydrates_g','fat_g')),('580','23','116','3'))
        self.assertEqual(self.state.load_meal_report_message_event('reminder-completion').outcome_type,'final_application')
        self.assertFalse(self.store.pending(CHAT))
        self.assertFalse(self.f.intake())
        self.assertEqual(self.send('Done!','reminder-completion'),'Logged your breakfast shake.')
        self.assertFalse(self.runner.calls)
        self.assertEqual(self.state.load_actual_daily_nutrients(DAY).calories_kcal,580)

    def test_done_sent_before_reminder_does_not_log_shake(self):
        self.delivered_breakfast_shake()
        self.runner.payload=lambda w:turn('unresolved')
        self.handler().handle(IncomingMessage('delayed-done','done',None,CHAT,False,sent_at=T0-timedelta(seconds=1)))
        self.assertEqual(self.state.load_shake(DAY,'breakfast_shake')['status'],'pending')
        self.assertFalse(self.store.pending(CHAT))

    def test_done_with_a_competing_meal_routes_normally(self):
        self.delivered_breakfast_shake()
        self.state.save_meal_plan(pin_fixture_plan(self.state,MealPlan(DAY,2,(
            PlannedMealItem(self.f.fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),
        ))),created_at=T0)
        self.runner.payload=lambda w:turn('unresolved')
        self.send('done','competing-done')
        self.assertEqual(len(self.runner.calls),1)
        self.assertEqual(self.state.load_shake(DAY,'breakfast_shake')['status'],'pending')
        self.assertFalse(self.store.pending(CHAT))

    def test_claimed_only_reminder_is_not_presented_as_delivered(self):
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("INSERT INTO shake_intake(local_date,shake_slot,chat_guid,reminder_claimed_at,status) VALUES (?,'breakfast_shake',?,?,'pending')",(DAY.isoformat(),CHAT,T0.isoformat()))
        def answer(world):
            shake=world['pending_shakes'][0]
            self.assertIsNone(shake['reminder_text'])
            self.assertIsNone(shake['reminder_delivered_at'])
            self.assertTrue(world['contexts'])
            return turn('unresolved')
        self.runner.payload=answer
        self.send('done','undelivered-reminder')
        self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())

    def test_synthetic_shake_target_is_resolved_without_meal_intake(self):
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("INSERT INTO shake_intake(local_date,shake_slot,chat_guid,reminder_claimed_at,status) VALUES (?,'breakfast_shake',?,?,'pending')",(DAY.isoformat(),CHAT,T0.isoformat()))
        # Synthetic origin of an all-skipped meal: no meal intake exists.
        with self.f.catalog._connection:self.f.catalog._connection.execute("UPDATE meal_plans SET status='applied' WHERE plan_id=?",(self.f.active.plan_id,))
        self.runner.payload=lambda w:turn('shake_confirmation',shake=w['pending_shakes'][0]['shake_id'])
        self.send('I drank the breakfast shake','shake');self.assertTrue(self.state.pending_shakes(DAY,CHAT));self.assertFalse(self.f.intake())
        calls=len(self.runner.calls);self.send('yes','approve-shake')
        self.assertEqual(len(self.runner.calls),calls);self.assertFalse(self.state.pending_shakes(DAY,CHAT));self.assertFalse(self.f.intake())
    def test_v16_pending_proposal_survives_migration_and_disabled_creation(self):
        self.send('initial','initial')
        def answer(w):
            c=context(w);return turn('clarification',c,report(claim(food(c,'Vegan Sausage Patties')['food_id'],'vegan','count',value='2',target_draft_fact_id=target(c,'sausages'))))
        self.runner.payload=answer;self.send('vegan ones','answer');p=self.store.pending(CHAT)[0]
        self.f.catalog.close()
        with sqlite3.connect(self.f.catalog.path) as con:
            for name in ('meal_report_continuation_events','meal_report_continuation_admissions','meal_plan_availability'):
                con.execute('DROP TABLE '+name)
            con.execute('ALTER TABLE meal_report_drafts DROP COLUMN report_scope');con.execute('PRAGMA user_version=16')
        self.f.catalog=OfficialNutritionCatalog(self.f.catalog.path);self.addCleanup(self.f.catalog.close)
        self.state=self.f.state=DurableMealState(self.f.catalog);self.store=MealReportProposalStore(self.state)
        turn_result=self.store.respond(chat_guid=CHAT,user_text='yes',source_event_id='after-migration',clock=self.f.clock,calendar=None)
        self.assertIsNotNone(turn_result.application);self.assertEqual(self.store.load(p.proposal_revision_id).payload_json,p.payload_json)

    def test_old_committed_proposal_does_not_steal_pending_shake_yes(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('eggs','initial');self.send('yes','meal-yes')
        self.assertTrue(self.state.pending_shakes(DAY,CHAT))
        calls=len(self.runner.calls)
        self.runner.payload=lambda w:turn('shake_confirmation',shake=w['pending_shakes'][0]['shake_id'])
        self.send('I had the shake','shake-report');self.assertEqual(len(self.runner.calls),calls+1)
        self.assertTrue(self.state.pending_shakes(DAY,CHAT))
        self.send('show report','shake-review')
        self.send('yes','shake-yes');self.assertEqual(len(self.runner.calls),calls+1);self.assertFalse(self.state.pending_shakes(DAY,CHAT))

    def test_known_food_without_count_authority_keeps_identity_and_asks_for_measure(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Breakfast Potatoes')['food_id'],'potatoes','count',value='2',text='two potatoes')),scope='complete')
        reply=self.send('two potatoes','count')
        d=self.draft();self.assertEqual(d.unplanned_items[0].identity_status,'resolved');self.assertEqual(d.unplanned_items[0].quantity_status,'unresolved')
        self.assertIn('menu serving is 4 Ounce',reply)
        self.assertIn('amount in that listed unit',reply)
        self.assertNotIn('two potatoes =',reply)
        self.assertNotIn('Anything else',reply);self.assertFalse(self.store.pending(CHAT))
        self.runner.payload=lambda w:turn('clarification',context(w),report(claim(food(context(w),'Breakfast Potatoes')['food_id'],'potatoes','measure',value='4',unit='oz',target_draft_fact_id=target(context(w),'potatoes'))))
        self.send('four ounces','measure');self.assertTrue(self.store.pending(CHAT));self.assertFalse(self.f.intake())
    def test_frozen_historical_offer_still_requires_explicit_recipe_selection(self):
        from tests import test_missing_catalog_green_beans as history
        f=history.MissingCatalogTests();f.setUp();self.addCleanup(f.doCleanups);f.send()
        runner=Runner(lambda w:turn('information',context(w,'lunch'),target=target(context(w,'lunch'),'green beans'),
            candidates=[x['food_id'] for x in next(x for x in context(w,'lunch')['pending_draft']['facts'] if x.get('historical_recipe_offer'))['historical_recipe_offer']['choices']]))
        interpreter=OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=runner,model_ref=PILOT_MODEL_REF)
        def send(text,guid):
            h=MessageScopedMealReportMessageHandler(f.sender,ApplicationMessagingConfig(expected_chat_guid=history.CHAT),f.router,
                catalog_path=f.path,clock=f.clock,pilot_config=pilot.SemanticReportPilotConfig(True,history.CHAT),pilot_interpreter=interpreter,
                confirmation_config=ReportConfirmationConfig(True,history.CHAT),continuation_config=SemanticContinuationConfig(True,history.CHAT))
            h.handle(IncomingMessage(guid,text,None,history.CHAT,False))
        send('which preparations','history-options');self.assertIn('Historical nutrition reference',f.sender.calls[-1][1])
        old=f.draft();runner.payload=lambda w:turn('clarification',context(w,'lunch'),f.selection(context(w,'lunch'),selected=False))
        send('maybe similar','history-invalid');self.assertEqual(f.draft(),old);self.assertFalse(f.state.get_daily_intake(history.DAY))
        runner.payload=lambda w:turn('clarification',context(w,'lunch'),f.selection(context(w,'lunch'),selected=True))
        send('steamed','history-selected');self.assertTrue(MealReportProposalStore(f.state).pending(history.CHAT));self.assertFalse(f.state.get_daily_intake(history.DAY))

    def test_quantity_conflict_survives_completion_until_explicitly_resolved(self):
        from nutrition_optimizer.durable_state import DraftUnplannedItem,DraftClarification
        fact=DraftUnplannedItem('vegan patties','2 patties',self.f.fixture.resolved('Vegan Sausage Patties'),Decimal('2'),'explicit_deterministic')
        self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=self.f.active,current_draft=None,planned_items=(),unplanned_items=(fact,),
            clarifications=(DraftClarification('completion_required'),),last_prompt='Anything else?',source_event_id='partial',intent='meal_report',report_scope='partial')
        self.runner.payload=lambda w:turn('clarification',context(w),report(claim(food(context(w),'Vegan Sausage Patties')['food_id'],'vegan patties','count',value='3',target_draft_fact_id=target(context(w),'vegan patties'))))
        self.send('three','conflict');self.assertEqual(self.draft().unplanned_items[0].quantity_status,'unresolved')
        self.runner.payload=lambda w:turn('completion',context(w),report(),scope='complete')
        reply=self.send("that's all",'complete');self.assertFalse(self.store.pending(CHAT));self.assertEqual(len(self.draft().clarifications),1)
        self.assertNotIn('Anything else',reply);self.assertFalse(self.f.intake())
        self.runner.payload=lambda w:turn('correction',context(w),report(claim(food(context(w),'Vegan Sausage Patties')['food_id'],'vegan patties','count',value='3',operation='correction',target_draft_fact_id=target(context(w),'vegan patties'))))
        self.send('make that three','resolved');self.assertTrue(self.store.pending(CHAT))
    def test_legacy_report_question_requires_exact_typed_answer_not_addition_or_completion(self):
        from nutrition_optimizer.durable_state import DraftPlannedItem,DraftClarification
        self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=self.f.active,current_draft=None,
            planned_items=(DraftPlannedItem('item_1','eaten',Decimal('2'),'planned_quantity','eggs'),),unplanned_items=(),
            clarifications=(DraftClarification('unrecognized_statement',food_text='unparsed meal detail'),),
            last_prompt='Please clarify that detail.',source_event_id='legacy',intent='meal_report',report_scope='complete')
        self.runner.payload=lambda w:turn('addition',context(w),report(claim(food(context(w),'Vegan Sausage Patties')['food_id'],'vegan','count',value='1')))
        self.send('also one vegan patty','addition');self.assertFalse(self.store.pending(CHAT));self.assertEqual(len(self.draft().clarifications),1)
        self.runner.payload=lambda w:turn('completion',context(w),report(),scope='complete')
        self.send("that's all",'complete');self.assertFalse(self.store.pending(CHAT))
        def clarify(w):
            c=context(w);answer=turn('clarification',c,report(claim(food(c,'Corn Spaghetti')['food_id'],'spaghetti','measure',value='4',unit='oz')))
            answer['resolved_question_ids']=[c['pending_draft']['unlinked_questions'][0]['question_id']]
            return answer
        self.runner.payload=clarify;self.send('that detail was four ounces of spaghetti','resolve')
        self.assertTrue(self.store.pending(CHAT));self.assertFalse(self.f.intake())
    def test_recent_turns_use_instants_and_exclude_other_days(self):
        for i in range(6):
            self.state.record_pre_route_meal_report_outcome(source_event_id='older-'+str(i),chat_guid=CHAT,outcome_type='routing_failure',reply_text='old UTC turn',processed_at=T0)
        self.state.record_pre_route_meal_report_outcome(source_event_id='newer',chat_guid=CHAT,outcome_type='routing_failure',reply_text='new Detroit turn',processed_at=T0.replace(minute=45))
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("UPDATE meal_report_message_events SET processed_at='2026-09-29T07:45:00-04:00' WHERE source_event_id='newer'")
        history=build_conversation_world(self.state,CHAT,self.f.clock,None).semantic['recent_turns']
        self.assertEqual(history[-1]['reply_text'],'new Detroit turn')
        self.assertEqual(len(history),6)
    def test_unknown_report_question_id_cannot_clear_a_blocker(self):
        self.send('initial','initial');before=self.draft()
        def invalid(w):
            answer=turn('completion',context(w),report(),scope='complete');answer['resolved_question_ids']=['question_foreign'];return answer
        self.runner.payload=invalid;self.send('complete','foreign-question');self.assertEqual(self.draft(),before);self.assertFalse(self.store.pending(CHAT))

    def test_expired_semantic_admission_cannot_silently_restore_old_approval(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('eggs','initial');p=self.store.pending(CHAT)[0]
        with self.f.catalog._connection:
            self.f.catalog._connection.execute('INSERT INTO meal_report_continuation_admissions VALUES (?,?,?)',(CHAT,'interrupted-correction',T0.isoformat()))
        self.send('yes','expired-yes');self.assertFalse(self.f.intake());self.assertFalse(self.store.load(p.proposal_revision_id).binding_valid)
        self.send('yes','repeat-yes');self.assertFalse(self.f.intake())
        self.send('show report','re-present');self.send('yes','reviewed-yes');self.assertTrue(self.f.intake())
    def test_new_turn_after_expired_lease_invalidates_prior_approval_binding(self):
        self.runner.payload=lambda w:turn('new_report',context(w),report(claim(food(context(w),'Scrambled Eggs')['food_id'],'eggs','as_recommended',plan_item_id='item_1')),scope='complete')
        self.send('eggs','initial');p=self.store.pending(CHAT)[0]
        with self.f.catalog._connection:
            self.f.catalog._connection.execute('INSERT INTO meal_report_continuation_admissions VALUES (?,?,?)',(CHAT,'interrupted-correction',T0.isoformat()))
        self.runner.payload=lambda w:turn('information',context(w),candidates=[food(context(w),'Scrambled Eggs')['food_id']])
        self.send('what did you mean','new-turn')
        self.assertFalse(self.store.load(p.proposal_revision_id).binding_valid);self.send('yes','held-yes');self.assertFalse(self.f.intake())


if __name__=='__main__':unittest.main()
