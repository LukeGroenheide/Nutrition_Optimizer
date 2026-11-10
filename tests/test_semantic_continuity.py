"""Generic continuity acceptance; the same transitions run for unrelated foods."""
from datetime import timedelta
from nutrition_optimizer.application_clock import NutritionApplicationClock
from dataclasses import replace
from decimal import Decimal
import json
import subprocess
import threading
import unittest
from unittest.mock import patch

from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore, ReportConfirmationConfig
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, PILOT_MODEL_REF
from nutrition_optimizer.semantic_continuation import SemanticContinuationConfig
from tests import test_semantic_report_pilot as pilot
from tests.test_semantic_continuation import Runner, context, food
from tests.test_meal_report_world import CHAT, DAY, T0, menu_food
from tests.test_food_resolution import mapped, menu_day

CATEGORIES = {
    'sausage': ('Chicken Breakfast Sausage','Vegan Sausage Patties'),
    'bread': ('Plain Bread Roll','Seeded Bread Roll'),
    'soup': ('Tomato Soup','Vegetable Soup'),
    'potatoes': ('Roasted Potatoes','Mashed Potatoes'),
    'chicken': ('Grilled Chicken','Roasted Chicken'),
    'vegetables': ('Steamed Vegetables','Roasted Vegetables'),
    'beverages': ('Apple Juice','Orange Juice'),
}


def quantity(kind='count', value='2', unit=None, text='2 portions'):
    return dict(kind=kind,value=value,unit=unit,text=text)


def reference(c, names, *, existing=None, wording='food', q=None, operation='state', disposition=None, planned=None, identity='match'):
    return dict(disposition=disposition or ('TARGET_EXISTING_FACT' if existing else 'CREATE_NEW_FACT'),
        target_fact_id=existing,candidate_ids=[food(c,n)['food_id'] for n in names],identity_disposition=identity,plan_item_id=planned,
        reference_text=wording,action='eaten',operation=operation,quantity=q,historical_recipe_selected=False)


def decision(c, refs=(), *, intent='new_report', scope='preserve', information_scope=None, candidates=(), fact=None):
    return dict(intent=intent,context_id=c['context_id'],proposal_id=None,shake_id=None,
        information_scope=information_scope,information_fact_id=fact,candidate_ids=list(candidates),
        completion_state=scope,references=list(refs),resolved_question_ids=[])


def stable(c, name):
    return next(f['stable_fact_key'] for f in c['pending_draft']['facts'] if f['name']==name)


class ContinuityFixture(unittest.TestCase):
    def setUp(self):
        self.f=pilot.SemanticReportPilotTests('test_recommended_eggs_use_exact_frozen_amount_without_ounces')
        self.f.setUp();self.addCleanup(self.f.doCleanups)
        foods=[(menu_food(900,'Scrambled Eggs',quantity='4',unit='Ounce'),'Grill')]
        for i,names in enumerate(CATEGORIES.values()):
            foods.extend([(menu_food(1000+i*2,names[0],quantity='3',unit='Ounce'),'First'),
                          (menu_food(1001+i*2,names[1]),'Second')])
        # Before plan persistence: all 15 foods become frozen availability.
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',tuple(foods))),
            requested_start=DAY,requested_end=DAY,observed_at=T0)
        self.f.save(self.f.eggs());self.state=self.f.state
        self.runner=Runner(lambda w:decision(context(w)))
        self.interpreter=OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=self.runner,model_ref=PILOT_MODEL_REF)
        self.store=MealReportProposalStore(self.state)
        self.counter=0

    def send(self,text,guid=None):
        self.counter+=1
        # Each simulated inbound follows the preceding outbound receipt.
        now=self.f.clock.now()+timedelta(seconds=1)
        self.f.clock=NutritionApplicationClock(lambda:now)
        handler=MessageScopedMealReportMessageHandler(self.f.sender,ApplicationMessagingConfig(expected_chat_guid=CHAT),self.f.legacy,
            catalog_path=self.f.catalog.path,clock=self.f.clock,pilot_config=self.f.config,pilot_interpreter=self.interpreter,
            confirmation_config=ReportConfirmationConfig(True,CHAT),continuation_config=SemanticContinuationConfig(True,CHAT))
        with patch.object(self.f.legacy,'interpret_report_routing',side_effect=AssertionError('narrow router reached')):
            handler.handle(IncomingMessage(guid or f'turn-{self.counter}',text,None,CHAT,False,sent_at=now))
        return self.f.sender.calls[-1][1]

    def draft(self):return self.state.list_active_meal_report_drafts(CHAT)[0]

    def seed(self,label,*,ambiguous=True):
        names=CATEGORIES[label]
        def output(w):
            c=context(w);egg=food(c,'Scrambled Eggs')
            return decision(c,[reference(c,['Scrambled Eggs'],wording='eggs',planned=egg['active_plan_item_ids'][0],
                q=quantity('as_recommended',None,text='recommended amount')),
                reference(c,names if ambiguous else [names[1]],wording=label,q=quantity(text=f'2 {label}'))],scope='partial')
        self.runner.payload=output
        self.send(f'I had the recommended amount of eggs and 2 {label}','seed')
        return self.draft()

    def seed_oct15(self):
        from nutrition_optimizer.durable_state import DraftClarification
        draft=self.seed('sausage')
        # Preserve the exact legacy shape present when the live pilot started.
        facts=(replace(draft.unplanned_items[0],food_text='sausages',quantity_text='2 sausages'),)
        saved,_=self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=draft.persisted_plan,current_draft=draft,
            planned_items=draft.planned_items,unplanned_items=facts,clarifications=(
                DraftClarification('ambiguous_food',food_text='sausages',quantity_text='2 sausages'),
                DraftClarification('unrecognized_reference',food_text='sausages',quantity_text='2 sausages'),
                DraftClarification('completion_required')),
            last_prompt='Which sausages? What sausages? Anything else?',source_event_id='legacy-oct15',intent='meal_report',report_scope='unknown')
        return saved


class CrossFoodTests(ContinuityFixture):
    def scenario(self,label,case):
        names=CATEGORIES[label]
        if case in {'unique','zero','quantity','nonrecommended'}:
            selected=[] if case=='zero' else [names[0] if case=='quantity' else names[1]]
            def output(w):
                c=context(w);refs=[reference(c,selected,wording=label,q=quantity(text=f'2 {label}'))]
                if case=='nonrecommended':
                    refs.insert(0,reference(c,['Scrambled Eggs'],planned='item_1',wording='eggs',q=quantity('as_recommended',None)))
                return decision(c,refs,scope='complete')
            self.runner.payload=output
            reply=self.send(f'I had 2 {label}')
            self.assertFalse(self.f.intake())
            if case in {'unique','nonrecommended'}:
                p=self.store.pending(CHAT)[0]
                self.assertEqual(p.payload['additional'][0]['food']['source_value'],self.f.fixture.resolved(names[1]).source_identifier.value)
                self.assertIn(names[1],reply)
                calls=len(self.runner.calls);self.send('yes','yes');self.send('yes','yes')
                self.assertEqual(len(self.runner.calls),calls);self.assertEqual(len(self.f.intake()),2 if case=='nonrecommended' else 1)
            else:
                fact=self.draft().unplanned_items[0]
                self.assertEqual(fact.quantity_text,f'2 {label}')
                self.assertEqual(fact.identity_status,'resolved' if case=='quantity' else 'unresolved')
                self.assertEqual(fact.quantity_status,'unresolved');self.assertEqual(len(self.draft().clarifications),1)
                self.assertEqual(self.draft().clarifications[0].dimension,'quantity' if case=='quantity' else 'identity')
                self.assertNotIn('Anything else',reply);self.assertFalse(self.store.pending(CHAT))
            return
        before=self.seed(label,ambiguous=case!='correction');fact=before.unplanned_items[0]
        if case=='multiple':
            self.assertEqual(len(before.clarifications),1)
            self.assertEqual(before.clarifications[0].fact_key,fact.fact_id)
            self.assertEqual(len(before.clarifications[0].candidate_keys),2)
            for name in names:self.assertIn(name,self.f.sender.calls[-1][1])
            with OfficialNutritionCatalog(self.f.catalog.path,read_only=True) as cat:
                from nutrition_optimizer.durable_state import DurableMealState
                restarted=DurableMealState(cat).list_active_meal_report_drafts(CHAT)[0]
                self.assertEqual(restarted.clarifications,before.clarifications)
        elif case in {'restatement','correction'}:
            def output(w):
                c=context(w);refs=[reference(c,names if case=='restatement' else [names[1]],existing=stable(c,label),wording=label,
                    q=quantity(value='3' if case=='correction' else '2',text=f'{3 if case=="correction" else 2} {label}'),
                    operation='correction' if case=='correction' else 'state')]
                if case=='restatement':
                    refs.insert(0,reference(c,['Scrambled Eggs'],existing=stable(c,'Scrambled Eggs'),planned='item_1',wording='eggs',q=quantity('as_recommended',None,text='recommended amount')))
                return decision(c,refs,intent='new_report' if case=='restatement' else 'correction')
            self.runner.payload=output;reply=self.send(f'I had recommended amount of eggs for breakfast and 2 {label}' if case=='restatement' else f'Actually 3 {label}')
            after=self.draft();self.assertEqual(len(after.unplanned_items),1);self.assertEqual(after.unplanned_items[0].fact_id,fact.fact_id)
            self.assertEqual(after.planned_items[0].official_servings,Decimal('2'))
            self.assertEqual(after.unplanned_items[0].quantity_text,f'{3 if case=="correction" else 2} {label}')
            self.assertEqual(len(after.clarifications),1)
            if case=='restatement':self.assertNotIn('Anything else',reply)
        elif case=='addition':
            self.runner.payload=lambda w:decision(context(w),[reference(context(w),[names[1]],wording=f'additional {label}',q=quantity(value='1',text=f'1 {label}'))],intent='addition')
            self.send(f'Also 1 {names[1]}');after=self.draft()
            self.assertEqual(len(after.unplanned_items),2);self.assertEqual(after.unplanned_items[0],fact)
        else:
            broad=case=='broad'
            self.runner.payload=lambda w:decision(context(w),intent='information',information_scope='meal' if broad else 'matching',
                candidates=[] if broad else [food(context(w),n)['food_id'] for n in names],fact=None if broad else stable(context(w),label))
            reply=self.send('what is available for breakfast' if broad else f'which {label} options were available')
            self.assertEqual(self.draft(),before)
            for name in names:self.assertIn(name,reply)
            self.assertEqual('Scrambled Eggs' in reply,broad)
        self.assertFalse(self.f.intake());self.assertFalse(self.store.pending(CHAT))


for _category in CATEGORIES:
    for _case in ('unique','multiple','zero','quantity','restatement','correction','addition','broad','narrow','nonrecommended'):
        def _test(self,category=_category,case=_case):self.scenario(category,case)
        setattr(CrossFoodTests,f'test_{_category}_{_case}',_test)


class FailureAndDispositionTests(ContinuityFixture):
    def test_exact_live_oct15_broad_availability_and_restatement(self):
        before=self.seed_oct15();fid=before.unplanned_items[0].fact_id
        self.runner.payload=lambda w:decision(context(w),intent='information',information_scope='meal')
        reply=self.send('what is available for breakfast','oct15-options')
        self.assertIn('Scrambled Eggs',reply);self.assertIn('Plain Bread Roll',reply);self.assertEqual(self.draft(),before)
        def restate(w):
            c=context(w)
            return decision(c,[reference(c,['Scrambled Eggs'],existing=stable(c,'Scrambled Eggs'),planned='item_1',wording='eggs',q=quantity('as_recommended',None,text='recommended amount')),
                reference(c,CATEGORIES['sausage'],existing=stable(c,'sausages'),wording='sausages',q=quantity(text='2 sausages'))])
        self.runner.payload=restate;reply=self.send('I had recommended amount of eggs for breakfast and 2 sausages','oct15-restate')
        d=self.draft();self.assertEqual(d.unplanned_items[0].fact_id,fid);self.assertEqual(len(d.unplanned_items),1)
        self.assertEqual(len(d.clarifications),1);self.assertEqual(d.unplanned_items[0].quantity_text,'2 sausages')
        self.assertIn('Chicken Breakfast Sausage',reply);self.assertIn('Vegan Sausage Patties',reply)
        self.assertNotIn('Anything else',reply);self.assertFalse(self.store.pending(CHAT));self.assertFalse(self.f.intake())

    def test_failure_categories_and_unchanged_draft(self):
        before=self.seed('soup')
        cases=[('runtime',subprocess.CompletedProcess([],0,json.dumps({'ok':False,'toolName':'llm-task','error':{'message':'tool execution failed'}})),'model_not_completed'),
               ('json',subprocess.CompletedProcess([],0,'{bad json'),'invalid_json'),
               ('schema',subprocess.CompletedProcess([],0,json.dumps({'ok':True,'toolName':'llm-task','source':'plugin','output':{'details':{'provider':'openai','model':'gpt-6-luna','json':{'wrong':True}}}})),'schema_invalid_decision')]
        for guid,response,category in cases:
            with self.subTest(category=category),patch.object(self.interpreter._task,'_runner',return_value=response) as call:
                reply=self.send('a clear meal report',guid)
                self.assertEqual(self.send('a clear meal report',guid),reply);self.assertEqual(call.call_count,1)
                self.assertIn("couldn't process",reply);self.assertNotIn('clarify',reply)
                self.assertEqual(self.draft(),before)
                row=self.f.catalog._connection.execute('select category,details_json from meal_report_continuation_diagnostics where source_event_id=?',(guid,)).fetchone()
                self.assertEqual(row[0],category);self.assertNotIn('a clear meal report',row[1])
        with patch.object(self.interpreter._task,'_runner',side_effect=subprocess.TimeoutExpired('cmd',1)):
            self.assertIn("couldn't process",self.send('clear report','timeout'))
        self.assertEqual(self.f.catalog._connection.execute("select error_code from meal_report_continuation_diagnostics where source_event_id='timeout'").fetchone()[0],'timeout')
        self.assertFalse(self.f.intake());self.assertFalse(self.store.pending(CHAT))

    def test_failed_proposal_update_preserves_proposal_and_requires_review(self):
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Scrambled Eggs'],planned='item_1',wording='eggs',q=quantity('as_recommended',None))],scope='complete')
        self.send('recommended eggs');proposal=self.store.pending(CHAT)[0]
        with patch.object(self.interpreter._task,'_runner',side_effect=RuntimeError('private upstream diagnostic')):
            self.assertIn("couldn't process",self.send('actually change that','failed-update'))
        self.assertEqual(self.store.load(proposal.proposal_revision_id),proposal)
        calls=len(self.runner.calls);self.send('yes','held-yes');self.assertFalse(self.f.intake());self.assertEqual(len(self.runner.calls),calls)
        self.send('show report','show');self.send('yes','reviewed-yes');self.assertTrue(self.f.intake());self.assertEqual(len(self.runner.calls),calls)

    def test_late_original_delivery_cannot_release_failed_update_hold(self):
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Scrambled Eggs'],planned='item_1',wording='eggs',q=quantity('as_recommended',None))],scope='complete')
        self.send('recommended eggs');proposal=self.store.pending(CHAT)[0]
        with patch.object(self.interpreter._task,'_runner',side_effect=RuntimeError('injected failure')):
            self.send('actually change that','failed-update')
        self.assertEqual(self.store.load(proposal.proposal_revision_id),proposal)
        self.store.mark_delivery(proposal,'sent',self.f.clock.now(),generation=proposal.delivery_generation)
        self.assertIsNone(self.f.catalog._connection.execute("select approval_released_at from meal_report_continuation_diagnostics where source_event_id='failed-update'").fetchone()[0])
        calls=len(self.runner.calls);self.send('yes','late-delivery-yes');self.assertFalse(self.f.intake())
        self.send('show report','new-generation');self.send('yes','reviewed-yes')
        self.assertEqual(len(self.runner.calls),calls);self.assertEqual(self.f.intake()[0].official_servings,Decimal('2'))

    def test_state_and_other_failures_have_separate_diagnostics(self):
        before=self.seed('soup')
        self.runner.payload=lambda w:decision(context(w),intent='information',information_scope='meal')
        def concurrent_revision():
            self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=before.persisted_plan,current_draft=before,
                planned_items=before.planned_items,unplanned_items=before.unplanned_items,clarifications=before.clarifications,
                last_prompt='concurrent revision',source_event_id='other-worker',intent='meal_report',report_scope=before.report_scope)
        self.runner.after=concurrent_revision
        self.send('what is available','stale-revision');self.runner.after=None
        self.assertEqual(self.draft().last_prompt,'concurrent revision')
        self.assertEqual(self.f.catalog._connection.execute("select category from meal_report_continuation_diagnostics where source_event_id='stale-revision'").fetchone()[0],'state_revision_rejection')
        current=self.draft()
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Vegetable Soup'],existing=stable(context(w),'soup'),wording='soup',q=quantity(),operation='correction')],intent='correction')
        with patch('nutrition_optimizer.meal_report_continuation.merge_facts',side_effect=RuntimeError('private internal exception')):
            self.assertIn("couldn't process",self.send('the vegetable one','internal-failure'))
        row=self.f.catalog._connection.execute("select category,details_json from meal_report_continuation_diagnostics where source_event_id='internal-failure'").fetchone()
        self.assertEqual(row[0],'other_coordinator_failure');self.assertNotIn('private internal exception',row[1]);self.assertEqual(self.draft(),current)

    def test_transport_failure_and_explicit_user_ambiguity_differ(self):
        before=self.seed('beverages')
        with patch.object(self.interpreter._task,'_runner',side_effect=ConnectionRefusedError('private connection details')):
            self.assertIn("couldn't process",self.send('the juice','connection-failure'))
        row=self.f.catalog._connection.execute("select category,error_code from meal_report_continuation_diagnostics where source_event_id='connection-failure'").fetchone()
        self.assertEqual(tuple(row),('model_not_completed','transport_unavailable'))
        self.runner.payload=lambda w:dict(decision(context(w)),intent='unresolved')
        self.assertIn('clarify',self.send('that thing','genuine-ambiguity'))
        self.assertIsNone(self.f.catalog._connection.execute("select 1 from meal_report_continuation_diagnostics where source_event_id='genuine-ambiguity'").fetchone())
        self.assertEqual(self.draft(),before)

    def test_remove_and_no_change_have_explicit_owned_targets(self):
        before=self.seed('bread',ambiguous=False)
        def remove(w):
            c=context(w)
            return decision(c,[reference(c,[],existing=stable(c,'bread'),wording='bread',disposition='REMOVE_EXISTING_FACT'),
                reference(c,[],existing=stable(c,'Scrambled Eggs'),wording='eggs',disposition='NO_FACT_CHANGE')],intent='correction')
        self.runner.payload=remove;self.send('I did not eat the bread; keep the eggs')
        after=self.draft();self.assertEqual(after.planned_items,before.planned_items);self.assertFalse(after.unplanned_items)

    def test_no_change_echoed_quantity_cannot_replace_a_saved_amount(self):
        before=self.seed('bread',ambiguous=False)
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Scrambled Eggs'],
            existing=stable(context(w),'Scrambled Eggs'),planned='item_1',wording='eggs',
            q=quantity('as_recommended',None,text='recommended amount'),disposition='NO_FACT_CHANGE')])
        self.send('keep the recommended eggs','echoed-retain')
        self.assertEqual(self.draft().planned_items,before.planned_items)
        self.assertEqual(self.draft().unplanned_items,before.unplanned_items)
        self.assertIsNone(self.f.catalog._connection.execute("select 1 from meal_report_continuation_diagnostics where source_event_id='echoed-retain'").fetchone())

    def test_quantity_only_answer_preserves_resolved_identity_without_rematching(self):
        before=self.seed('chicken');fid=before.unplanned_items[0].fact_id
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Grilled Chicken'],existing=stable(context(w),'chicken'),wording='chicken',q=quantity())],intent='clarification')
        self.send('it was two grilled chicken pieces');d=self.draft()
        self.assertEqual(d.unplanned_items[0].identity_status,'resolved');self.assertEqual(d.unplanned_items[0].quantity_status,'unresolved')
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),[],existing=stable(context(w),'chicken'),wording='chicken',
            q=quantity('measure','3','ounces','3 ounces'),identity='preserve',operation='correction')],intent='clarification',scope='complete')
        self.send('exactly three ounces')
        p=self.store.pending(CHAT)[0];self.assertEqual(p.payload['additional'][0]['fact_id'],fid)
        self.assertEqual(Decimal(p.payload['additional'][0]['official_servings']),Decimal('1'));self.assertFalse(self.f.intake())

    def test_preserved_pending_identity_keeps_choices_on_amount_update(self):
        before=self.seed('soup');fid=before.unplanned_items[0].fact_id
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),[],existing=stable(context(w),'soup'),wording='soup',
            q=quantity(value='3',text='3 soups'),identity='preserve',operation='correction')],intent='clarification')
        reply=self.send('make that three, still not sure which soup')
        d=self.draft();self.assertEqual(d.unplanned_items[0].fact_id,fid);self.assertEqual(d.unplanned_items[0].quantity_text,'3 soups')
        self.assertEqual(d.clarifications[0].candidate_keys,before.clarifications[0].candidate_keys)
        for name in CATEGORIES['soup']:self.assertIn(name,reply)

    def test_short_fact_handles_survive_restart_and_typo_is_not_repaired(self):
        from nutrition_optimizer.semantic_continuation import build_conversation_world
        from nutrition_optimizer.durable_state import DurableMealState
        self.seed('beverages')
        before=build_conversation_world(self.state,CHAT,self.f.clock,None).semantic
        with OfficialNutritionCatalog(self.f.catalog.path,read_only=True) as cat:
            after=build_conversation_world(DurableMealState(cat),CHAT,self.f.clock,None).semantic
        handles=[f['stable_fact_key'] for f in context(before)['pending_draft']['facts']]
        self.assertEqual(handles,[f['stable_fact_key'] for f in context(after)['pending_draft']['facts']])
        self.assertTrue(all(h.startswith('fact_') and len(h)==17 for h in handles))
        with patch('nutrition_optimizer.continuation_contract.fact_handle',return_value='fact_collision'):
            with self.assertRaisesRegex(ValueError,'collision'):
                build_conversation_world(self.state,CHAT,self.f.clock,None)
        wrong=handles[0][:-1]+('0' if handles[0][-1]!='0' else '1');saved=self.draft()
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),[],existing=wrong,wording='eggs',disposition='NO_FACT_CHANGE')])
        self.send('keep the eggs','bad-handle');self.assertEqual(self.draft(),saved)
        self.assertEqual(self.f.catalog._connection.execute("select category from meal_report_continuation_diagnostics where source_event_id='bad-handle'").fetchone()[0],'target_validation_rejection')

    def test_target_rejection_and_duplicate_guid_are_diagnostic_not_ambiguity(self):
        before=self.seed('vegetables');calls=len(self.runner.calls)
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Steamed Vegetables'],existing='foreign-fact',wording='vegetables',q=quantity())])
        self.send('the vegetables','bad-target');self.send('the vegetables','bad-target')
        self.assertEqual(self.draft(),before);self.assertEqual(len(self.runner.calls),calls+1)
        self.assertEqual(self.f.catalog._connection.execute("select category from meal_report_continuation_diagnostics where source_event_id='bad-target'").fetchone()[0],'target_validation_rejection')

    def test_same_guid_concurrent_replay_has_one_model_call_and_fact(self):
        entered=threading.Event();release=threading.Event();errors=[]
        def output(w):
            entered.set()
            if not release.wait(10):raise TimeoutError('test release missing')
            return decision(context(w),[reference(context(w),['Vegetable Soup'],wording='soup',q=quantity())],scope='partial')
        self.runner.payload=output
        def first():
            try:self.send('two soups','concurrent-guid')
            except Exception as error:errors.append(error)
        thread=threading.Thread(target=first);thread.start()
        try:
            self.assertTrue(entered.wait(10));self.send('two soups','concurrent-guid')
        finally:release.set();thread.join(10)
        self.assertFalse(thread.is_alive());self.assertFalse(errors);self.assertEqual(len(self.runner.calls),1)
        self.assertEqual(len(self.draft().unplanned_items),1)


if __name__=='__main__':unittest.main()
