"""Transport ownership and fixed-shake proposal regressions."""

from tests.catalog_plan_fixture import pin_fixture_plan
from datetime import timedelta
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import unittest

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.confirmation_binding import admit_confirmation
from nutrition_optimizer.durable_state import DurableMealState, DraftPlannedItem
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.messaging.webhook import IncomingMessage, parse_webhook_event
from nutrition_optimizer.messaging.polling import parse_message_query_payload
from tests import test_presented_binding as presented_fixtures
from tests.test_reportable_quantity import QuantityFixture, UNITS
from tests.test_semantic_continuation import turn
from tests.test_meal_report_world import CHAT, DAY


class ReplyOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.fixture=presented_fixtures.PresentedBindingTests();self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.f=self.fixture.f;self.state=self.fixture.state;self.store=self.fixture.store
        self.now=self.f.clock.now(); self.f.clock=NutritionApplicationClock(lambda:self.now)
        self.a=self.fixture.present_current(); self.stamp(self.a,'out-A')
        self.now+=timedelta(seconds=2)

    def stamp(self,p,guid):
        with self.store.connection:self.store.connection.execute('UPDATE meal_report_presentations SET transport_guid=? WHERE proposal_revision_id=?',(guid,p.proposal_revision_id))

    def b(self):
        rice=self.f.fixture.resolved('Lunch Rice',meal=2)
        plan=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(PlannedMealItem(rice,Decimal(1),'rice'),))),created_at=self.now)
        t=self.store.freeze(plan=plan,draft=None,planned=(DraftPlannedItem('item_1','eaten',Decimal(1),'planned_quantity','rice'),),additional=(),chat_guid=CHAT,source_event_id='report-B',clock=self.f.clock,calendar=None)
        g=self.store.mark_delivery(t.proposal,'uncertain',self.now)
        self.store.mark_delivery(t.proposal,'sent',self.now,generation=g,transport_guid='out-B')
        self.now+=timedelta(seconds=2);return self.store.load(t.proposal.proposal_revision_id)

    def answer(self,guid,*,sent=None,quote=None,text='yes'):
        admit_confirmation(self.store.connection,IncomingMessage(guid,text,None,CHAT,False,sent,quote,42),self.now)
        return self.store.respond(chat_guid=CHAT,user_text=text,source_event_id=guid,clock=self.f.clock,calendar=None)

    def test_delayed_unquoted_yes_sent_before_b_never_commits_b(self):
        sent=self.now-timedelta(seconds=1);b=self.b()
        self.answer('late',sent=sent)
        self.assertFalse(self.f.intake()); self.assertEqual(self.store.load(b.proposal_revision_id).status,'awaiting_confirmation')
        row=self.store.connection.execute('SELECT * FROM confirmation_ingress WHERE source_event_id=\'late\'').fetchone()
        self.assertEqual(row['reason_code'],'inbound_predates_latest_presentation'); self.assertEqual(row['source_order'],42)

    def test_quoted_old_a_targets_a_and_never_b(self):
        b=self.b(); self.answer('quoted',sent=self.now,quote='out-A')
        self.assertEqual(self.store.load(self.a.proposal_revision_id).status,'committed')
        self.assertEqual(self.store.load(b.proposal_revision_id).status,'awaiting_confirmation')
        self.assertEqual(self.f.intake()[0].record.name,'Scrambled Eggs')
        decision=self.store.connection.execute("SELECT proposal_revision_id FROM meal_report_confirmation_decisions WHERE source_event_id='quoted'").fetchone()[0]
        self.assertEqual(decision,self.a.proposal_revision_id)

    def test_ambiguous_unquoted_after_two_visible_requires_review(self):
        b=self.b();self.answer('ambiguous',sent=self.now)
        self.assertFalse(self.f.intake())
        g=self.store.mark_delivery(b,'uncertain',self.now,receipt_source='explicit_review')
        self.store.mark_delivery(b,'sent',self.now,generation=g,transport_guid='review-B')
        self.now+=timedelta(seconds=1);self.answer('reviewed',sent=self.now)
        self.assertEqual(self.f.intake()[0].record.name,'Lunch Rice')

    def test_midnight_does_not_erase_older_visible_reply_target(self):
        yesterday = (self.now - timedelta(days=1)).isoformat()
        with self.store.connection:
            self.store.connection.execute('UPDATE meal_report_presentations SET presented_at=? WHERE proposal_revision_id=?',
                (yesterday, self.a.proposal_revision_id))
        self.b()
        self.answer('cross-midnight-without-chronology')
        receipt = self.store.connection.execute("SELECT reason_code FROM confirmation_ingress WHERE source_event_id='cross-midnight-without-chronology'").fetchone()
        self.assertEqual(receipt[0], 'multiple_visible_proposals_require_target')
        self.assertFalse(self.f.intake())

    def test_ingress_target_survives_new_presentation_and_restart(self):
        admit_confirmation(self.store.connection,IncomingMessage('admitted','yes',None,CHAT,False,self.now,'out-A',10),self.now)
        b=self.b()
        with OfficialNutritionCatalog(self.f.catalog.path) as cat:
            store=MealReportProposalStore(DurableMealState(cat))
            store.respond(chat_guid=CHAT,user_text='yes',source_event_id='admitted',clock=self.f.clock,calendar=None)
        self.assertEqual(self.store.load(self.a.proposal_revision_id).status,'committed')
        self.assertEqual(self.store.load(b.proposal_revision_id).status,'awaiting_confirmation')

    def test_delivery_completion_after_ingress_cannot_authorize_that_guid(self):
        generation=self.store.mark_delivery(self.a,'uncertain',self.now)
        admit_confirmation(self.store.connection,IncomingMessage('early','yes',None,CHAT,False),self.now)
        self.store.mark_delivery(self.a,'sent',self.now,generation=generation,transport_guid='late-out')
        result=self.store.respond(chat_guid=CHAT,user_text='yes',source_event_id='early',clock=self.f.clock,calendar=None)
        self.assertIsNone(result.application);self.assertFalse(self.f.intake())
        self.assertEqual(self.store.connection.execute("SELECT reason_code FROM confirmation_ingress WHERE source_event_id='early'").fetchone()[0],'presentation_not_completed')
        self.answer('new-guid',sent=self.now,quote='late-out')
        self.assertEqual(len(self.f.intake()),1)

    def test_unknown_quote_never_falls_back_to_latest(self):
        self.answer('unknown',sent=self.now,quote='unknown-outbound')
        self.assertFalse(self.f.intake())

    def test_duplicate_and_concurrent_yes_no_have_one_terminal_outcome(self):
        path=self.f.catalog.path; now=self.now
        def respond(pair):
            guid,token=pair
            with OfficialNutritionCatalog(path) as cat:
                store=MealReportProposalStore(DurableMealState(cat))
                admit_confirmation(cat._connection,IncomingMessage(guid,token,None,CHAT,False,now,'out-A'),now)
                return store.respond(chat_guid=CHAT,user_text=token,source_event_id=guid,clock=self.f.clock,calendar=None)
        with ThreadPoolExecutor(2) as pool:list(pool.map(respond,[('race-yes','yes'),('race-no','no')]))
        p=self.store.load(self.a.proposal_revision_id); self.assertIn(p.status,{'committed','cancelled'})
        respond(('race-yes','yes'));self.assertLessEqual(len(self.f.intake()),1)


class ShakeApprovalTests(QuantityFixture):
    def seed_shake(self):
        self.save(UNITS['sticks'][0]); self.output(UNITS['sticks'][0],self.unit_quantity('2'))
        self.send('two sticks','meal'); self.send('yes','meal-yes')
        self.assertEqual(self.state.load_shake(DAY,'breakfast_shake')['status'],'pending')
        self.runner.payload=lambda w:turn('shake_confirmation',shake=w['pending_shakes'][0]['shake_id'])

    def test_natural_shake_report_has_zero_write_until_exact_approval(self):
        self.seed_shake(); before=self.state.load_actual_daily_nutrients(DAY)
        self.send('I had the shake','shake-report')
        p=self.store.pending(CHAT)[0]
        self.assertEqual(p.payload['consumption_kind'],'shake');self.assertIn('580 kcal',p.confirmation_text)
        self.assertEqual(self.state.load_shake(DAY,'breakfast_shake')['status'],'pending')
        self.assertEqual(self.state.load_actual_daily_nutrients(DAY),before)
        # Quote the exact displayed shake: a meal proposal was visible earlier.
        with self.store.connection:self.store.connection.execute('UPDATE meal_report_presentations SET transport_guid=\'shake-out\' WHERE proposal_revision_id=?',(p.proposal_revision_id,))
        calls=len(self.runner.calls)
        admit_confirmation(self.store.connection,IncomingMessage('shake-yes','yes',None,CHAT,False,self.f.clock.now(),'shake-out'),self.f.clock.now())
        self.send('yes','shake-yes');self.send('yes','shake-yes')
        self.assertEqual(len(self.runner.calls),calls)
        self.assertEqual(self.state.load_shake(DAY,'breakfast_shake')['status'],'confirmed')
        self.assertEqual(self.state.load_actual_daily_nutrients(DAY).calories_kcal-before.calories_kcal,Decimal(580))
        self.assertEqual(len(self.f.intake()),1)
        self.assertEqual(self.store.load(p.proposal_revision_id).status,'committed')

    def test_shake_failure_rolls_back_profile_application_and_proposal(self):
        self.seed_shake();self.send('I had the shake','shake-report');p=self.store.pending(CHAT)[0]
        from nutrition_optimizer.shake_proposal import commit_shake
        def fail(*args):commit_shake(*args);raise RuntimeError('injected after shake writes')
        with self.store.connection:self.store.connection.execute('UPDATE meal_report_presentations SET transport_guid=\'shake-out\' WHERE proposal_revision_id=?',(p.proposal_revision_id,))
        admit_confirmation(self.store.connection,IncomingMessage('shake-yes','yes',None,CHAT,False,self.f.clock.now(),'shake-out'),self.f.clock.now())
        with patch('nutrition_optimizer.shake_proposal.commit_shake',fail):
            with self.assertRaises(Exception):self.send('yes','shake-yes')
        self.assertEqual(self.state.load_shake(DAY,'breakfast_shake')['status'],'pending')
        self.assertEqual(self.store.load(p.proposal_revision_id).status,'awaiting_confirmation')
        self.assertIsNone(self.state.load_meal_report_message_event('shake-yes'))


    def test_meal_and_shake_proposals_share_channel_but_keep_exact_subjects(self):
        self.seed_shake(); self.send('I had the shake','shake-report');shake=self.store.pending(CHAT)[0]
        from tests.test_food_resolution import mapped, menu_day
        from tests.test_meal_report_world import menu_food, T0
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,2,'Lunch',((menu_food(36000,'Lunch Roll'),'Lunch'),))),requested_start=DAY,requested_end=DAY,observed_at=T0)
        rice=self.f.fixture.resolved('Lunch Roll',meal=2)
        plan=self.state.save_meal_plan(pin_fixture_plan(self.state, MealPlan(DAY,2,(PlannedMealItem(rice,Decimal(1),'1 roll'),))),created_at=self.f.clock.now())
        meal=self.store.freeze(plan=plan,draft=None,planned=(DraftPlannedItem('item_1','eaten',Decimal(1),'planned_quantity','roll'),),additional=(),chat_guid=CHAT,source_event_id='lunch-report',clock=self.f.clock,calendar=None).proposal
        for proposal,guid in [(shake,'shake-out'),(meal,'meal-out')]:
            generation=self.store.mark_delivery(proposal,'uncertain',self.f.clock.now())
            self.store.mark_delivery(proposal,'sent',self.f.clock.now(),generation=generation,transport_guid=guid)
        admit_confirmation(self.store.connection,IncomingMessage('exact-shake','yes',None,CHAT,False,self.f.clock.now(),'shake-out'),self.f.clock.now())
        self.send('yes','exact-shake')
        self.assertEqual(self.store.load(shake.proposal_revision_id).status,'committed')
        self.assertEqual(self.store.load(meal.proposal_revision_id).status,'awaiting_confirmation')
        self.assertEqual(len(self.f.intake()),1)

    def test_shake_restart_and_concurrent_yes_no_commit_at_most_once(self):
        self.seed_shake();self.send('I had the shake','shake-report');p=self.store.pending(CHAT)[0]
        with self.store.connection:self.store.connection.execute('UPDATE meal_report_presentations SET transport_guid=\'shake-out\' WHERE proposal_revision_id=?',(p.proposal_revision_id,))
        def respond(pair):
            guid,token=pair
            with OfficialNutritionCatalog(self.f.catalog.path) as cat:
                store=MealReportProposalStore(DurableMealState(cat))
                admit_confirmation(cat._connection,IncomingMessage(guid,token,None,CHAT,False,self.f.clock.now(),'shake-out'),self.f.clock.now())
                return store.respond(chat_guid=CHAT,user_text=token,source_event_id=guid,clock=self.f.clock,calendar=None)
        with ThreadPoolExecutor(2) as pool:list(pool.map(respond,[('shake-race-yes','yes'),('shake-race-no','no')]))
        respond(('shake-race-yes','yes'))
        self.assertIn(self.store.load(p.proposal_revision_id).status,{'committed','cancelled'})
        self.assertLessEqual(self.store.connection.execute("SELECT count(*) FROM meal_report_applications WHERE application_kind='shake'").fetchone()[0],1)


class TransportMetadataTests(unittest.TestCase):
    def test_webhook_and_poll_preserve_source_time_quote_and_order(self):
        data=dict(guid='in',text='yes',isFromMe=False,dateCreated=1792263600000,threadOriginatorGuid='quoted',originalROWID=7,chats=[dict(guid='chat')])
        webhook=parse_webhook_event(dict(type='new-message',data=data));poll=parse_message_query_payload(dict(data=[data]))[0].message
        self.assertEqual(webhook,poll);self.assertEqual(webhook.reply_to_guid,'quoted');self.assertEqual(webhook.source_order,7)
        self.assertIsNotNone(webhook.sent_at)

    def test_missing_or_malformed_transport_time_stays_unknown(self):
        from nutrition_optimizer.messaging.webhook import transport_metadata
        for value in (None,'not-a-time',True,float('nan')):
            self.assertIsNone(transport_metadata(dict(dateCreated=value))['sent_at'])
