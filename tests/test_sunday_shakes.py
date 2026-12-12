"""Sunday daily totals keep the real receipt, approval and SQLite boundaries."""
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import patch
import unittest
import sqlite3

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.confirmation_binding import admit_confirmation
from nutrition_optimizer.daily_summary import DailySummaryDispatcher
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.field_lab import local_time
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.semantic_continuation import build_conversation_world, validate_targets
from nutrition_optimizer.continuation_contract import ContinuationDecision, ContinuationTargetError
from nutrition_optimizer.sunday_shakes import freeze, QUESTION, SLOTS
from tests import test_daily_summary as daily
from tests.test_food_resolution import component, mapped, menu_day

SUNDAY=date(2026,10,4)


def ensure_subjects(state,day,chat,now):
    # Explicit legacy delivered reminders for fixtures, never expected-action reservations.
    for slot in SLOTS:
        state._connection().execute('''INSERT INTO shake_intake
            (local_date,shake_slot,chat_guid,reminder_claimed_at,reminder_delivered_at,status)
            VALUES (?,?,?,?,?,'pending')''',(day.isoformat(),slot,chat,now.isoformat(),now.isoformat()))



class SundayShakeTests(unittest.TestCase):
    def setUp(self):
        self.f=daily.DailySummaryTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        f=self.f;self.state=f.state;self.chat=f.chat;self.store=MealReportProposalStore(self.state)
        f.now=local_time(f'{SUNDAY}T21:29:59')
        f.fixture.catalog.synchronize_fd_refresh(mapped(menu_day(SUNDAY,2,'Brunch',
            ((component(201,'Chicken'),'Grill'),))),requested_start=SUNDAY,requested_end=SUNDAY,observed_at=f.now)
        self.plan,_=f.fixture._applied(2,'Chicken',local_date=SUNDAY,slot='brunch')
        self.before=self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal

    def propose(self,slots=SLOTS,guid='report'):
        return freeze(self.store,chat_guid=self.chat,day=SUNDAY,slots=list(slots),
            source_event_id=guid,clock=self.f.clock).proposal

    def present(self,p):
        g=self.store.mark_delivery(p,'uncertain',self.f.now)
        self.store.mark_delivery(p,'sent',self.f.now,generation=g,transport_guid='out-'+p.proposal_revision_id)
        self.f.now+=timedelta(seconds=1)

    def approve(self,guid='approval',text='yes'):
        admit_confirmation(self.store.connection,IncomingMessage(guid,text,None,self.chat,False,self.f.now),self.f.now)
        return self.store.respond(chat_guid=self.chat,user_text=text,source_event_id=guid,clock=self.f.clock,calendar=None)

    def test_evening_asks_about_both_without_dinner_report_or_early_reminder(self):
        self.assertFalse(self.state.claim_shake_reminder(self.plan.plan_id,self.chat))
        self.assertFalse(self.state.pending_shakes(SUNDAY,self.chat))
        self.assertEqual(self.f.dispatcher.run_once(),())
        self.f.now+=timedelta(seconds=1)
        result=self.f.dispatcher.run_once()
        self.assertEqual(result[0]['outcome'],'waiting_for_dinner_shake')
        self.assertEqual(self.f.outgoing[0]['text'],QUESTION)
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before)
        self.assertFalse(self.state.pending_shakes(SUNDAY,self.chat))
        self.f.dispatcher.run_once();self.assertEqual(len(self.f.outgoing),1)

    def test_evening_does_not_redisplay_old_single_shake_even_when_its_subject_was_skipped(self):
        with self.store.connection:ensure_subjects(self.state,SUNDAY,self.chat,self.f.now)
        old=self.store.freeze_shake(chat_guid=self.chat,shake_slot='breakfast_shake',
            source_event_id='old-single-report',clock=self.f.clock).proposal
        self.present(old)
        self.state.resolve_shake(SUNDAY,'breakfast_shake',self.chat,'old-misread-skip',
            confirmed=False,resolved_at=self.f.now)
        self.f.now=local_time(f'{SUNDAY}T21:30:00')
        self.f.dispatcher.run_once()
        self.assertEqual(self.f.outgoing[0]['text'],QUESTION)
        row=self.store.connection.execute('SELECT * FROM dinner_shake_followups').fetchone()
        self.assertIsNone(row['proposal_revision_id'])
        self.f.now+=timedelta(seconds=1)
        p=self.propose(guid='daily-correction');self.present(p);self.approve('correct-both')
        self.assertEqual(self.store.load(old.proposal_revision_id).status,'superseded')
        self.assertTrue(all(self.state.load_shake(SUNDAY,s)['status']=='confirmed' for s in SLOTS))

    def test_release_guard_accepts_expected_actions_and_real_receipts_but_not_uncertain_send(self):
        from ops.release import safe_state, Stop
        self.f.now=local_time(f'{SUNDAY}T21:30:00')
        self.f.dispatcher.run_once()
        self.assertFalse(self.state.pending_shakes(SUNDAY,self.chat))
        safe_state(self.f.fixture.path)
        self.f.now+=timedelta(seconds=1)
        p=self.propose();self.assertFalse(self.state.pending_shakes(SUNDAY,self.chat))
        with self.assertRaises(Stop):safe_state(self.f.fixture.path)  # Real proposal still needs delivery.
        self.present(p);safe_state(self.f.fixture.path)
        self.approve('receipt-authorized');safe_state(self.f.fixture.path)
        self.assertTrue(all(self.state.load_shake(SUNDAY,s)['reminder_delivered_at'] for s in SLOTS))

    def test_unknown_question_delivery_still_blocks_release_without_creating_fake_shake_claims(self):
        from ops.release import safe_state, Stop
        self.f.now=local_time(f'{SUNDAY}T21:30:00')
        with patch.object(self.f.sender,'send_text',side_effect=TimeoutError):self.f.dispatcher.run_once()
        self.assertFalse(self.state.pending_shakes(SUNDAY,self.chat))
        with self.assertRaisesRegex(Stop,'uncertain dinner_shake_followups'):safe_state(self.f.fixture.path)

    def test_two_shakes_commit_only_after_receipted_approval_and_repeated_guid_is_safe(self):
        p=self.propose()
        self.assertIn('2 shakes total',p.confirmation_text)
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before)
        self.present(p);self.approve()
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before+Decimal(1160))
        self.approve()
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before+Decimal(1160))
        self.assertEqual(self.state.load_recommendation_ledger(SUNDAY).total_consumed_nutrients.calories_kcal,self.before)

    def test_already_confirmed_morning_is_not_added_twice(self):
        with self.store.connection:ensure_subjects(self.state,SUNDAY,self.chat,self.f.now)
        self.state.resolve_shake(SUNDAY,'breakfast_shake',self.chat,'morning',confirmed=True,resolved_at=self.f.now)
        p=self.propose();self.present(p);self.approve()
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before+Decimal(1160))
        self.assertEqual(self.state.load_shake(SUNDAY,'breakfast_shake')['resolution_source_event_id'],'morning')

    def test_previous_skip_can_be_corrected_to_two_without_losing_quantity(self):
        with self.store.connection:ensure_subjects(self.state,SUNDAY,self.chat,self.f.now)
        self.state.resolve_shake(SUNDAY,'breakfast_shake',self.chat,'old-skip',confirmed=False,resolved_at=self.f.now)
        p=self.propose();self.present(p);self.approve()
        self.assertTrue(all(self.state.load_shake(SUNDAY,s)['status']=='confirmed' for s in SLOTS))

    def test_one_named_shake_and_neither_are_exact_totals(self):
        p=self.propose(['breakfast_shake']);self.present(p);self.approve('one')
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before+Decimal(580))
        p=self.propose([],guid='correct-none');self.present(p);self.approve('neither')
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before)

    def test_stale_total_and_uncertain_delivery_cannot_commit(self):
        p=self.propose();self.present(p)
        with self.store.connection:ensure_subjects(self.state,SUNDAY,self.chat,self.f.now)
        self.state.resolve_shake(SUNDAY,'breakfast_shake',self.chat,'other-report',confirmed=False,resolved_at=self.f.now)
        self.approve('stale')
        self.assertEqual(self.store.load(p.proposal_revision_id).status,'stale')
        p=self.propose(guid='new-report');self.store.mark_delivery(p,'uncertain',self.f.now)
        self.approve('uncertain')
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before)

    def test_transaction_interruption_rolls_back_both_slots_and_approval(self):
        p=self.propose();self.present(p)
        con=self.store.connection
        con.execute("""CREATE TRIGGER fail_second_shake BEFORE INSERT ON shake_intake
            WHEN NEW.shake_slot='dinner_shake' BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        with self.assertRaises(sqlite3.IntegrityError):self.approve()
        self.assertTrue(all(self.state.load_shake(SUNDAY,s) is None for s in SLOTS))
        self.assertEqual(self.store.load(p.proposal_revision_id).status,'awaiting_confirmation')

    def test_cutoff_excludes_both_then_late_confirmation_does_not_rewrite_summary(self):
        self.f.now=local_time(f'{SUNDAY}T23:00:00');self.f.dispatcher.run_once()
        text=self.f.outgoing[0]['text'];self.assertIn('Sunday shakes not confirmed by 11:00 PM',text)
        self.f.now+=timedelta(hours=2)
        p=self.propose();self.present(p);self.approve()
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before+Decimal(1160))
        self.assertEqual(self.f.outgoing[0]['text'],text)
        self.assertFalse(self.state.pending_shakes(self.f.now.date(),self.chat))

    def test_file_restart_preserves_confirmation_and_shake_rows(self):
        p=self.propose();self.present(p)
        with OfficialNutritionCatalog(self.f.fixture.path) as catalog:
            state=DurableMealState(catalog,clock=self.f.clock)
            store=MealReportProposalStore(state)
            admit_confirmation(store.connection,IncomingMessage('restart','yes',None,self.chat,False,self.f.now),self.f.now)
            store.respond(chat_guid=self.chat,user_text='yes',source_event_id='restart',clock=self.f.clock,calendar=None)
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before+Decimal(1160))

    def test_unreported_or_retired_recommendation_can_anchor_independent_shake_total(self):
        with self.store.connection:
            self.store.connection.execute("UPDATE meal_plans SET status='superseded' WHERE plan_id=?",(self.plan.plan_id,))
        p=self.propose();self.present(p);self.approve('retired-origin')
        self.assertEqual(self.state.load_actual_daily_nutrients(SUNDAY).calories_kcal,self.before+Decimal(1160))

    def test_world_exposes_dated_total_without_claiming_unseen_prompt(self):
        w=build_conversation_world(self.state,self.chat,self.f.clock,None)
        t=next(s for s in w.shakes if s['shake_slot']=='daily_shakes')
        self.assertEqual(t['expected_shakes'],2);self.assertIsNone(t['reminder_text'])
        d=daily.daily_decision();d.update(intent='shake_day_report',information_topic='availability',
            shake_id=t['shake_id'],reported_shake_slots=list(SLOTS))
        validate_targets(w,ContinuationDecision.model_validate(d))
        d.update(intent='shake_rejection',reported_shake_slots=None)
        with self.assertRaises(ContinuationTargetError):validate_targets(w,ContinuationDecision.model_validate(d))


class SundayWorkflowTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from contextlib import redirect_stdout
        from tests import test_field_lab as lab_tests
        from tests import test_shake_intake_v14 as shake_tests
        self.f=lab_tests.FieldLabTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        f=self.f;f.subject.manifest['now']=f'{SUNDAY}T21:29:00-04:00'
        with OfficialNutritionCatalog(f.subject.db) as catalog:
            catalog.synchronize_fd_refresh(mapped(menu_day(SUNDAY,2,'Brunch',
                ((component(201,'Chicken'),'Grill'),))),requested_start=SUNDAY,requested_end=SUNDAY,
                observed_at=f.subject.clock.now())
            state=DurableMealState(catalog,clock=f.subject.clock)
            shake_tests.ShakeIntakeV14Tests._applied(SimpleNamespace(catalog=catalog,state=state),
                2,'Chicken',local_date=SUNDAY,slot='brunch')
        with redirect_stdout(f.output):f.subject.checkpoint('before-sunday-check')

    def infer_total(self,slots=SLOTS):
        import json,subprocess
        def infer(command,**kwargs):
            params=json.loads(command[-1]);w=json.loads(params['args']['input'])['conversation_world']
            target=next(s for s in w['pending_shakes'] if s['shake_slot']=='daily_shakes')
            d=daily.daily_decision();d.update(intent='shake_day_report',information_topic='availability',
                shake_id=target['shake_id'],reported_shake_slots=list(slots))
            return subprocess.CompletedProcess(command,0,json.dumps(dict(ok=True,toolName='llm-task',source='plugin',
                output={'details':{'json':d,'provider':'openai','model':params['args']['model'].split('/')[-1]}})),'')
        return infer

    def test_evening_question_then_report_approval_restart_and_restore(self):
        from contextlib import redirect_stdout
        from nutrition_optimizer.field_lab import Lab
        f=self.f
        f.subject.manifest['now']=f'{SUNDAY}T21:30:00-04:00'
        with redirect_stdout(f.output):f.subject.tick()
        self.assertEqual(f.trace()['outgoing'][0]['text'],QUESTION)
        f.process.side_effect=self.infer_total()
        f.send('yes','answer-question')
        self.assertIn('2 shakes total',f.trace()['outgoing'][0]['text'])
        self.assertTrue(all(r['status']=='pending' for r in f.trace()['after']['business']['shake_intake']))
        f.subject=Lab(f.run);f.process.side_effect=f.infer
        f.send('yes','approve-both')
        after=f.trace()['after']['business']
        self.assertTrue(all(r['status']=='confirmed' for r in after['shake_intake']))
        self.assertTrue(f.trace()['outgoing'][-1]['text'].startswith('Daily summary'))
        self.assertEqual(f.trace()['model_calls'],0)
        f.send('yes','approve-both');self.assertEqual(f.trace()['after']['business']['shake_intake'],after['shake_intake'])
        with redirect_stdout(f.output):f.subject.restore('before-sunday-check')
        f.subject=Lab(f.run)
        self.assertFalse(f.subject.snapshot()['business']['shake_intake'])

    def test_one_unnamed_shake_requests_time_without_inventing_a_slot(self):
        import json,subprocess
        def infer(command,**kwargs):
            params=json.loads(command[-1]);w=json.loads(params['args']['input'])['conversation_world']
            target=next(s for s in w['pending_shakes'] if s['shake_slot']=='daily_shakes')
            d=daily.daily_decision();d.update(intent='unresolved',information_topic='availability',shake_id=target['shake_id'])
            return subprocess.CompletedProcess(command,0,json.dumps(dict(ok=True,toolName='llm-task',source='plugin',
                output={'details':{'json':d,'provider':'openai','model':params['args']['model'].split('/')[-1]}})),'')
        f=self.f;f.process.side_effect=infer;f.send('Only one shake','one-unnamed')
        self.assertIn('morning only, night only',f.trace()['outgoing'][0]['text'])
        self.assertFalse(f.trace()['after']['business']['shake_intake'])
        self.assertFalse(f.trace()['after']['business']['meal_report_proposals'])

    def test_double_correction_replaces_single_proposal_without_skip_or_commit(self):
        f=self.f;f.process.side_effect=self.infer_total()
        f.send('I had 2 shakes','two-report')
        first=f.trace()['after']['business']['meal_report_proposals'][0]
        f.send('No I had double','double-correction')
        after=f.trace()['after']['business']
        self.assertTrue(all(r['status']=='pending' for r in after['shake_intake']))
        self.assertEqual(next(p for p in after['meal_report_proposals'] if p['proposal_revision_id']==first['proposal_revision_id'])['status'],'superseded')
        self.assertIn('2 shakes total',f.trace()['outgoing'][0]['text'])
        f.process.side_effect=f.infer;f.send('yes','double-approval')
        self.assertTrue(all(r['status']=='confirmed' for r in f.trace()['after']['business']['shake_intake']))
