"""Exact presentation targeting survives unrelated drafts and transport races."""

from tests.catalog_plan_fixture import pin_fixture_plan
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal
import json
import sqlite3
import unittest
from dataclasses import replace
from unittest.mock import patch
from types import SimpleNamespace
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DraftClarification,DraftUnplannedItem,DraftPlannedItem
from nutrition_optimizer.meal_report import MealPlan,PlannedMealItem
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.messaging.meal_workflow import _confirmation_transport_guid
from tests import test_meal_report_proposal as proposal_tests
from tests.test_meal_report_world import CHAT,DAY,T0
from tests.test_food_resolution import mapped,menu_day
from tests.test_meal_report_world import menu_food

class PresentedBindingTests(unittest.TestCase):
    def setUp(self):
        self.p=proposal_tests.ProposalTests('test_complete_freezes_exact_report_and_yes_has_no_model_call');self.p.setUp();self.addCleanup(self.p.doCleanups)
        self.f=self.p.f;self.state=self.p.state;self.store=self.p.store

    def present_current(self):
        turn=self.store.freeze(plan=self.f.active,draft=None,planned=(DraftPlannedItem('item_1','eaten',Decimal(2),'planned_quantity','eggs'),),additional=(),chat_guid=CHAT,source_event_id='report',clock=self.f.clock,calendar=None)
        gen=self.store.mark_delivery(turn.proposal,'uncertain',self.f.clock.now())
        self.store.mark_delivery(turn.proposal,'sent',self.f.clock.now(),generation=gen)
        return self.store.load(turn.proposal.proposal_revision_id)

    def old_draft(self,days=1):
        day=DAY-timedelta(days=days)
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(day,1,'Breakfast',((menu_food(9000+days,'Old Breakfast Food'),'Old'),))),requested_start=day,requested_end=day,observed_at=T0-timedelta(days=days))
        from nutrition_optimizer.food_resolution import ResolvedFood
        row=self.f.catalog._connection.execute('select occurrence_id from fd_menu_occurrences where service_date=?',(day.isoformat(),)).fetchone()
        o=self.f.catalog.get_occurrence_by_id(row[0]);food=ResolvedFood('Old Breakfast Food',o,(o,),o.source_identifier,o.content_signature,o.nutrition_snapshot_id,o.nutrition_record,'exact_name')
        plan=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(day,1,(PlannedMealItem(food,Decimal(1),'old food'),))),created_at=T0-timedelta(days=days))
        fact=DraftUnplannedItem('unidentified food','2 pieces',None,None,None,identity_unresolved_reason='unrecognized_reference',quantity_unresolved_reason='unrecognized_reference')
        draft,_=self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=plan,current_draft=None,
            planned_items=(),unplanned_items=(fact,),clarifications=(DraftClarification('unrecognized_reference',food_text='unidentified food'),),last_prompt='Which food?',source_event_id='old-'+str(days),intent='meal_report',processed_at=T0-timedelta(days=days))
        return draft

    def test_unrelated_drafts_yes_commits_exactly_once_and_no_cancels(self):
        old=[self.old_draft(1),self.old_draft(2)]
        frozen=self.present_current();calls=len(self.f.runner.calls)
        self.p.send('yes','yes');self.p.send('yes','yes')
        self.assertEqual(len(self.f.runner.calls),calls);self.assertEqual(len(self.f.intake()),1)
        self.assertEqual(self.store.load(frozen.proposal_revision_id).payload_json,frozen.payload_json)
        for d in old:self.assertEqual(self.state.load_meal_report_draft(d.draft_id),d)

    def test_immediate_no_leaves_unrelated_draft_untouched(self):
        old=self.old_draft();p=self.present_current();calls=len(self.f.runner.calls)
        self.p.send('no','no');self.assertEqual(self.store.load(p.proposal_revision_id).status,'cancelled')
        self.assertEqual(self.state.load_meal_report_draft(old.draft_id),old);self.assertEqual(len(self.f.runner.calls),calls)

    def test_out_of_order_delivery_holds_until_exact_representing(self):
        self.p.send('report','breakfast');breakfast=self.p.proposal()
        rice=self.f.fixture.resolved('Lunch Rice',meal=2)
        lunch=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(PlannedMealItem(rice,Decimal(1),'rice'),))),created_at=T0)
        turn=self.store.freeze(plan=lunch,draft=None,planned=(DraftPlannedItem('item_1','eaten',Decimal(1),'planned_quantity','lunch'),),additional=(),chat_guid=CHAT,source_event_id='lunch',clock=self.f.clock,calendar=None)
        late=self.store.mark_delivery(breakfast,'uncertain',self.f.clock.now())
        generation=self.store.mark_delivery(turn.proposal,'uncertain',self.f.clock.now())
        self.store.mark_delivery(turn.proposal,'sent',self.f.clock.now(),generation=generation,transport_guid='transport-lunch')
        self.store.mark_delivery(breakfast,'sent',self.f.clock.now(),generation=late,transport_guid='late-breakfast')
        self.p.send('yes','ambiguous-delivery')
        self.assertFalse(self.f.intake())
        reason=self.f.catalog._connection.execute("select reason_code from meal_report_confirmation_decisions where source_event_id='ambiguous-delivery'").fetchone()[0]
        self.assertEqual(reason,'out_of_order_delivery')
        self.p.send('show report','review');self.p.send('yes','yes')
        self.assertEqual(self.store.load(turn.proposal.proposal_revision_id).status,'committed')
        self.assertEqual(self.store.load(breakfast.proposal_revision_id).status,'awaiting_confirmation')
        self.assertEqual(self.f.intake()[0].record.name,'Lunch Rice')

    def test_receipt_guid_and_specific_rejection_survive_restart(self):
        self.p.send('report','report');p=self.p.proposal()
        gen=self.store.mark_delivery(p,'uncertain',self.f.clock.now())
        self.p.send('yes','early')
        row=self.f.catalog._connection.execute("select reason_code,details_json from meal_report_confirmation_decisions where source_event_id='early'").fetchone()
        self.assertEqual(row[0],'presentation_not_completed')
        self.store.mark_delivery(p,'sent',self.f.clock.now(),generation=gen,transport_guid='real-guid')
        self.assertEqual(self.f.catalog._connection.execute('select transport_guid from meal_report_presentations order by presentation_id desc').fetchone()[0],'real-guid')
        self.p.send('yes','yes');self.assertEqual(len(self.f.intake()),1)
        self.assertEqual(_confirmation_transport_guid(SimpleNamespace(payload={'data':{'guid':'real'}})),'real')
        self.assertIsNone(_confirmation_transport_guid(SimpleNamespace(temp_guid='not-real')))

    def test_old_pending_shake_does_not_override_newer_meal_confirmation(self):
        with self.f.catalog._connection:
            self.f.catalog._connection.execute("insert into shake_intake(local_date,shake_slot,chat_guid,reminder_claimed_at,status) values(?,?,?,?,'pending')",(DAY.isoformat(),'dinner_shake',CHAT,T0.isoformat()))
        self.p.send('report','report');self.p.send('yes','yes');self.assertEqual(len(self.f.intake()),1)
        self.assertIn('dinner_shake',self.state.pending_shakes(DAY,CHAT))

    def test_oct16_exact_frozen_potatoes_eggs_with_oct15_draft(self):
        day=date(2026,10,16);now=datetime(2026,10,16,13,47,tzinfo=timezone.utc)
        self.f.clock=NutritionApplicationClock(lambda:now)
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(day,1,'Breakfast',((menu_food(810,'Roasted Red Potatoes',quantity='3',unit='Ounce'),'Grill'),(menu_food(811,'Scrambled Eggs',quantity='4',unit='Ounce'),'Grill'),(menu_food(812,'Smoked Sausage',quantity='3',unit='Ounce'),'Grill')))),requested_start=day,requested_end=day,observed_at=now-timedelta(hours=2))
        # Resolve via catalog's immutable occurrences without involving semantic AI.
        from nutrition_optimizer.food_resolution import ResolvedFood
        def exact(name,service_date=day):
            c=self.f.catalog._connection
            row=c.execute("select occurrence_id from fd_menu_occurrences join nutrition_snapshots s on s.snapshot_id=nutrition_snapshot_id where service_date=? and json_extract(s.snapshot_json,'$.name')=?",(service_date.isoformat(),name)).fetchone()
            o=self.f.catalog.get_occurrence_by_id(row[0]);return ResolvedFood(name,o,(o,),o.source_identifier,o.content_signature,o.nutrition_snapshot_id,o.nutrition_record,'exact_name')
        items=tuple(PlannedMealItem(exact(n),Decimal(q),n) for n,q in [('Roasted Red Potatoes','2'),('Smoked Sausage','0.5'),('Scrambled Eggs','2')])
        oldday=day-timedelta(days=1)
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(oldday,1,'Breakfast',((menu_food(813,'Old Eggs',quantity='4',unit='Ounce'),'Grill'),))),requested_start=oldday,requested_end=oldday,observed_at=now-timedelta(days=1))
        oldplan=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(oldday,1,(PlannedMealItem(exact('Old Eggs',oldday),Decimal(2),'eggs'),))),created_at=now-timedelta(days=1))
        old,_=self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=oldplan,current_draft=None,planned_items=(),unplanned_items=(),clarifications=(DraftClarification('completion_required'),),last_prompt='Which sausages?',source_event_id='oct15',intent='meal_report')
        plan=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(day,1,items)),created_at=now-timedelta(hours=2))
        facts=(DraftPlannedItem('item_1','eaten',Decimal(2),'planned_quantity','potatoes'),DraftPlannedItem('item_3','eaten',Decimal(2),'planned_quantity','eggs'))
        turn=self.store.freeze(plan=plan,draft=None,planned=facts,additional=(),chat_guid=CHAT,source_event_id='oct16-report',clock=self.f.clock,calendar=None)
        gen=self.store.mark_delivery(turn.proposal,'uncertain',now);self.store.mark_delivery(turn.proposal,'sent',now,generation=gen,transport_guid='oct16-presentation')
        calls=len(self.f.runner.calls)
        self.p.send('yes','oct16-yes');self.p.send('yes','oct16-yes')
        self.assertEqual(len(self.f.runner.calls),calls)
        self.assertEqual(self.state.load_meal_report_draft(old.draft_id),old)
        intake=self.state.get_daily_intake(day);self.assertEqual(len(intake),2)
        self.assertEqual({i.record.name:str(i.official_servings) for i in intake},{'Roasted Red Potatoes':'2','Scrambled Eggs':'2'})

    def test_duplicate_old_transport_completion_does_not_create_conflict(self):
        p=self.present_current()
        # Same immutable revision, newer exact re-presentation.
        gen=self.store.mark_delivery(p,'uncertain',self.f.clock.now())
        self.store.mark_delivery(p,'sent',self.f.clock.now(),generation=gen)
        self.store.mark_delivery(p,'sent',self.f.clock.now(),generation=p.delivery_generation)
        self.p.send('yes','yes');self.assertEqual(len(self.f.intake()),1)

    def test_cancel_report_withdraws_unpresented_revision_without_retargeting_yes(self):
        p=self.present_current()
        revised=self.store.freeze(plan=self.f.active,draft=None,planned=(DraftPlannedItem('item_1','eaten',Decimal(1),'explicit_deterministic','eggs'),),additional=(),chat_guid=CHAT,source_event_id='revision',clock=self.f.clock,calendar=None,previous=p).proposal
        self.p.send('yes','not-presented');self.assertFalse(self.f.intake())
        self.p.send('cancel report','cancel');self.assertEqual(self.store.load(revised.proposal_revision_id).status,'cancelled')

    def test_expiry_has_specific_durable_rejection_reason(self):
        self.present_current()
        self.f.clock=NutritionApplicationClock(lambda:T0+timedelta(days=1))
        self.p.send('yes','expired')
        row=self.f.catalog._connection.execute("select reason_code,details_json from meal_report_confirmation_decisions where source_event_id='expired'").fetchone()
        self.assertEqual(row[0],'proposal_expired');self.assertIn('plan_not_reportable',json.loads(row[1])['reasons'])
    def test_v18_migration_preserves_valid_exact_presentation_and_yes_without_ai(self):
        self.old_draft();p=self.present_current();payload=p.payload_json
        con=self.f.catalog._connection
        with con:
            con.execute('drop table meal_report_confirmation_decisions')
            con.execute('drop table meal_report_presentations')
            con.execute('pragma user_version=18')
        from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
        from nutrition_optimizer.durable_state import DurableMealState
        with OfficialNutritionCatalog(self.f.catalog.path) as migrated:
            row=migrated._connection.execute('select receipt_source,transport_guid from meal_report_presentations').fetchone()
            self.assertEqual(tuple(row),('legacy_binding',None))
        calls=len(self.f.runner.calls);self.p.send('yes','migration-yes')
        self.assertEqual(len(self.f.runner.calls),calls);self.assertEqual(self.store.load(p.proposal_revision_id).payload_json,payload)
        self.assertEqual(len(self.f.intake()),1)

    def test_v18_migration_does_not_guess_between_multiple_presented_proposals(self):
        p=self.present_current();rice=self.f.fixture.resolved('Lunch Rice',meal=2)
        lunch=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(PlannedMealItem(rice,Decimal(1),'rice'),))),created_at=T0)
        l=self.store.freeze(plan=lunch,draft=None,planned=(DraftPlannedItem('item_1','eaten',Decimal(1),'planned_quantity','rice'),),additional=(),chat_guid=CHAT,source_event_id='lunch',clock=self.f.clock,calendar=None).proposal
        gen=self.store.mark_delivery(l,'uncertain',self.f.clock.now());self.store.mark_delivery(l,'sent',self.f.clock.now(),generation=gen)
        with self.f.catalog._connection:
            self.f.catalog._connection.execute('drop table meal_report_confirmation_decisions')
            self.f.catalog._connection.execute('drop table meal_report_presentations')
            self.f.catalog._connection.execute('pragma user_version=18')
        from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
        with OfficialNutritionCatalog(self.f.catalog.path) as migrated:
            self.assertEqual(migrated._connection.execute('select count(*) from meal_report_presentations').fetchone()[0],0)
        self.p.send('yes','no-guess');self.assertFalse(self.f.intake())
    def test_transport_guid_is_persisted_by_the_actual_handler(self):
        original=self.f.sender.send_text
        def deliver(chat,text):
            original(chat,text)
            return SimpleNamespace(payload={'data':{'guid':'actual-confirmation-guid'}})
        with patch.object(self.f.sender,'send_text',side_effect=deliver):self.p.send('report','report')
        p=self.p.proposal();row=self.f.catalog._connection.execute('select transport_guid,delivery_generation,proposal_revision_id from meal_report_presentations').fetchone()
        self.assertEqual(tuple(row),('actual-confirmation-guid',p.delivery_generation,p.proposal_revision_id))

    def test_v18_binding_import_preserves_a_later_report_prompt_conflict(self):
        p=self.present_current();rice=self.f.fixture.resolved('Lunch Rice',meal=2)
        lunch=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(PlannedMealItem(rice,Decimal(1),'rice'),))),created_at=T0)
        self.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=lunch,current_draft=None,
            planned_items=(),unplanned_items=(),clarifications=(DraftClarification('completion_required'),),
            last_prompt='Anything else?',source_event_id='later-lunch-prompt',intent='meal_report',processed_at=self.f.clock.now()+timedelta(seconds=1))
        with self.f.catalog._connection:
            self.f.catalog._connection.execute('drop table meal_report_confirmation_decisions')
            self.f.catalog._connection.execute('drop table meal_report_presentations')
            self.f.catalog._connection.execute('pragma user_version=18')
        from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
        with OfficialNutritionCatalog(self.f.catalog.path):pass
        self.p.send('yes','held')
        self.assertFalse(self.f.intake())
        reason=self.f.catalog._connection.execute("select reason_code from meal_report_confirmation_decisions where source_event_id='held'").fetchone()[0]
        self.assertEqual(reason,'intervening_report_prompt')
