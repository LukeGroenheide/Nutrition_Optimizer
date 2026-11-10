"""Ordinary yes/no over the observed wire contract, with history retained."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from nutrition_optimizer.confirmation_binding import admit_confirmation, actionable_presentations
from nutrition_optimizer.durable_state import DurableMealState, DraftPlannedItem
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.messaging.polling import parse_message_query_payload
from nutrition_optimizer.messaging.webhook import parse_webhook_event
from tests import test_predeployment_approval as approval_fixtures
from tests.test_meal_report_world import CHAT, DAY

OBSERVED = json.loads((Path(__file__).parent/'fixtures/bluebubbles_inbound_metadata.json').read_text())['data'][0]


def incoming(guid, now, *, quote=None, text='yes', chronology=True, order=True):
    row = deepcopy(OBSERVED)
    row.update(guid=guid, text=text, replyToGuid=quote, chats=[dict(guid=CHAT)])
    row['dateCreated'] = int(now.timestamp()*1000) if chronology else None
    row['originalROWID'] = 42
    hooked = parse_webhook_event(dict(type='new-message', data=row))
    polled = parse_message_query_payload(dict(data=[row]))[0].message
    assert hooked == polled
    if not order:
        from dataclasses import replace
        hooked = replace(hooked, source_order=None)
    return hooked


class ActionableTargetTests(unittest.TestCase):
    def setUp(self):
        self.f = approval_fixtures.ReplyOwnershipTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def answer(self, guid, **kwargs):
        message = incoming(guid, self.f.now, **kwargs)
        admit_confirmation(self.f.store.connection, message, self.f.now)
        return self.f.store.respond(chat_guid=CHAT,user_text=message.text,source_event_id=guid,clock=self.f.f.clock,calendar=None)

    def test_fresh_single_plain_yes_without_optional_metadata_commits_once(self):
        self.answer('plain', chronology=False, order=False)
        self.answer('plain', chronology=False, order=False)
        self.assertEqual(len(self.f.f.intake()),1)

    def test_cancelled_history_does_not_block_one_current_proposal_with_time(self):
        self.answer('cancel-A', text='no')
        b = self.f.b()
        self.answer('plain-B')
        self.assertEqual(self.f.store.load(b.proposal_revision_id).status,'committed')
        self.assertEqual(self.f.f.intake()[0].record.name,'Lunch Rice')

    def test_committed_meal_history_does_not_block_next_meal_or_old_draft(self):
        old = self.f.fixture.old_draft()
        self.answer('commit-A')
        b = self.f.b()
        self.answer('commit-B')
        self.assertEqual(self.f.store.load(b.proposal_revision_id).status,'committed')
        self.assertEqual(len(self.f.f.intake()),2)
        self.assertEqual(self.f.state.load_meal_report_draft(old.draft_id),old)

    def revise(self):
        old=self.f.a
        revised=self.f.store.freeze(plan=self.f.f.active,draft=None,
            planned=(DraftPlannedItem('item_1','eaten',Decimal(1),'explicit_deterministic','eggs'),),
            additional=(),chat_guid=CHAT,source_event_id='revision',clock=self.f.f.clock,calendar=None,previous=old).proposal
        generation=self.f.store.mark_delivery(revised,'uncertain',self.f.now)
        self.f.store.mark_delivery(revised,'sent',self.f.now,generation=generation,transport_guid='out-revised')
        from datetime import timedelta
        self.f.now+=timedelta(seconds=1)
        return revised

    def test_superseded_revision_is_history_and_cannot_capture_or_retarget_quote(self):
        revised=self.revise()
        self.answer('old-quote',quote='out-A')
        self.assertFalse(self.f.f.intake())
        self.answer('new-plain')
        self.assertEqual(self.f.store.load(revised.proposal_revision_id).status,'committed')

    def test_delayed_old_reply_never_approves_replacement_even_when_it_is_unique(self):
        sent=self.f.now
        from datetime import timedelta
        self.f.now+=timedelta(seconds=2)
        revised=self.revise()
        admit_confirmation(self.f.store.connection,incoming('delayed',sent),self.f.now)
        self.f.store.respond(chat_guid=CHAT,user_text='yes',source_event_id='delayed',clock=self.f.f.clock,calendar=None)
        self.assertFalse(self.f.f.intake())
        self.assertEqual(self.f.store.load(revised.proposal_revision_id).status,'awaiting_confirmation')

    def test_two_actionable_proposals_require_target_even_with_recent_timestamp(self):
        b=self.f.b()
        self.assertEqual(len(actionable_presentations(self.f.store.connection,CHAT,self.f.now)),2)
        self.answer('ambiguous')
        self.assertFalse(self.f.f.intake())
        self.answer('quote-A',quote='out-A')
        self.assertEqual(self.f.store.load(self.f.a.proposal_revision_id).status,'committed')
        self.assertEqual(self.f.store.load(b.proposal_revision_id).status,'awaiting_confirmation')

    def test_missing_time_after_target_change_holds_but_exact_quote_needs_no_time(self):
        self.answer('cancel-A',text='no')
        b=self.f.b()
        self.answer('missing-time',chronology=False)
        reason=self.f.store.connection.execute("SELECT reason_code FROM confirmation_ingress WHERE source_event_id='missing-time'").fetchone()[0]
        self.assertEqual(reason,'source_chronology_required')
        self.assertFalse(self.f.f.intake())
        self.answer('targeted',chronology=False,quote='out-B')
        self.assertEqual(self.f.store.load(b.proposal_revision_id).status,'committed')

    def test_equal_source_time_after_target_change_does_not_establish_order(self):
        self.answer('cancel-A',text='no')
        self.f.b()
        receipt=self.f.store.connection.execute('SELECT presented_at FROM meal_report_presentations ORDER BY presentation_id DESC LIMIT 1').fetchone()[0]
        from datetime import datetime
        msg=incoming('equal-time',datetime.fromisoformat(receipt))
        admit_confirmation(self.f.store.connection,msg,self.f.now)
        self.f.store.respond(chat_guid=CHAT,user_text='yes',source_event_id=msg.message_guid,clock=self.f.f.clock,calendar=None)
        self.assertFalse(self.f.f.intake())

    def test_missing_time_cannot_ignore_archival_displays_without_imported_receipts(self):
        b=self.f.b();con=self.f.store.connection
        with con:
            con.execute('DROP TABLE meal_report_confirmation_decisions')
            con.execute('DROP TABLE meal_report_presentations')
            con.execute('PRAGMA user_version=18')
        with OfficialNutritionCatalog(self.f.f.catalog.path):pass
        self.assertEqual(con.execute('SELECT count(*) FROM meal_report_presentations').fetchone()[0],0)
        revised=self.f.store.freeze(plan=self.f.state.load_meal_plan(b.plan_id),draft=None,
            planned=(DraftPlannedItem('item_1','eaten',Decimal(1),'planned_quantity','rice'),),additional=(),
            chat_guid=CHAT,source_event_id='legacy-revision',clock=self.f.f.clock,calendar=None,previous=b).proposal
        g=self.f.store.mark_delivery(revised,'uncertain',self.f.now)
        self.f.store.mark_delivery(revised,'sent',self.f.now,generation=g,transport_guid='current-after-legacy')
        self.answer('legacy-without-time',chronology=False)
        self.assertFalse(self.f.f.intake())
        self.assertEqual(con.execute("SELECT reason_code FROM confirmation_ingress WHERE source_event_id='legacy-without-time'").fetchone()[0],'source_chronology_required')
        self.answer('explicit-after-legacy',chronology=False,quote='current-after-legacy')
        self.assertEqual(self.f.store.load(revised.proposal_revision_id).status,'committed')

    def test_quoted_terminal_or_unknown_target_never_falls_back(self):
        self.answer('cancel-A',text='no')
        b=self.f.b()
        self.answer('terminal',quote='out-A')
        self.answer('unknown',quote='unknown')
        self.assertFalse(self.f.f.intake())
        self.assertEqual(self.f.store.load(b.proposal_revision_id).status,'awaiting_confirmation')

    def test_conflicting_wire_targets_cannot_fall_back_to_ordinary_yes(self):
        row=deepcopy(OBSERVED);row.update(chats=[dict(guid=CHAT)],replyToGuid='out-A',threadOriginatorGuid='other')
        message=parse_webhook_event(dict(type='new-message',data=row))
        admit_confirmation(self.f.store.connection,message,self.f.now)
        self.f.store.respond(chat_guid=CHAT,user_text='yes',source_event_id=message.message_guid,clock=self.f.f.clock,calendar=None)
        self.assertFalse(self.f.f.intake())

    def test_ingress_ownership_survives_restart_and_poll_webhook_replay(self):
        msg=incoming('ingress',self.f.now)
        admit_confirmation(self.f.store.connection,msg,self.f.now)
        b=self.f.b()
        with OfficialNutritionCatalog(self.f.f.catalog.path) as catalog:
            store=MealReportProposalStore(DurableMealState(catalog))
            # A duplicate arriving after B may not reselect B.
            admit_confirmation(catalog._connection,msg,self.f.now)
            store.respond(chat_guid=CHAT,user_text='yes',source_event_id='ingress',clock=self.f.f.clock,calendar=None)
        self.assertEqual(self.f.store.load(self.f.a.proposal_revision_id).status,'committed')
        self.assertEqual(self.f.store.load(b.proposal_revision_id).status,'awaiting_confirmation')
        self.assertEqual(len(self.f.f.intake()),1)

    def test_concurrent_wire_yes_no_has_one_terminal_outcome(self):
        def answer(pair):
            guid,text=pair;msg=incoming(guid,self.f.now,text=text)
            with OfficialNutritionCatalog(self.f.f.catalog.path) as catalog:
                store=MealReportProposalStore(DurableMealState(catalog))
                admit_confirmation(catalog._connection,msg,self.f.now)
                store.respond(chat_guid=CHAT,user_text=text,source_event_id=guid,clock=self.f.f.clock,calendar=None)
        with ThreadPoolExecutor(2) as pool:list(pool.map(answer,[('yes-race','yes'),('no-race','no')]))
        self.assertIn(self.f.store.load(self.f.a.proposal_revision_id).status,{'committed','cancelled'})
        self.assertLessEqual(len(self.f.f.intake()),1)

    def test_real_poller_and_webhook_replay_keep_original_owner_after_restart(self):
        from nutrition_optimizer.messaging.polling import BlueBubblesPollingWorker, RowIDCursorStore
        from nutrition_optimizer.messaging.webhook import RecentMessageGuids, deliver_incoming_message
        row=deepcopy(OBSERVED)
        row.update(guid='wire-replay',chats=[dict(guid=CHAT)],replyToGuid=None,dateCreated=int(self.f.now.timestamp()*1000))
        calls=[]
        def handle(message):
            calls.append(message.message_guid)
            with OfficialNutritionCatalog(self.f.f.catalog.path) as catalog:
                store=MealReportProposalStore(DurableMealState(catalog))
                admit_confirmation(catalog._connection,message,self.f.now)
                store.respond(chat_guid=CHAT,user_text=message.text,source_event_id=message.message_guid,clock=self.f.f.clock,calendar=None)
        cache=RecentMessageGuids()
        deliver_incoming_message(parse_webhook_event(dict(type='new-message',data=row)),handle,cache)
        b=self.f.b()
        client=SimpleNamespace(query_messages=lambda *args,**kwargs:dict(data=[row]))
        with tempfile.TemporaryDirectory() as directory:
            for index,recent in enumerate((cache,RecentMessageGuids())):
                cursor=RowIDCursorStore(Path(directory)/str(index));cursor.initialize(0)
                worker=BlueBubblesPollingWorker(client,handle,cursor_store=cursor,recent_message_guids=recent)
                worker.poll_once()
                self.assertEqual(worker.cursor,row['originalROWID'])
        self.assertEqual(calls,['wire-replay','wire-replay'])
        self.assertEqual(len(self.f.f.intake()),1)
        self.assertEqual(self.f.store.load(b.proposal_revision_id).status,'awaiting_confirmation')
        owner=self.f.store.connection.execute("SELECT p.proposal_revision_id FROM confirmation_ingress i JOIN meal_report_presentations p ON p.presentation_id=i.presentation_id WHERE i.source_event_id='wire-replay'").fetchone()[0]
        self.assertEqual(owner,self.f.a.proposal_revision_id)


class OrdinaryShakeTests(unittest.TestCase):
    def test_newer_other_shake_reminder_cannot_capture_existing_shake_yes(self):
        from datetime import timedelta
        from nutrition_optimizer.application_clock import NutritionApplicationClock
        f=approval_fixtures.ShakeApprovalTests();f.setUp();self.addCleanup(f.doCleanups)
        f.seed_shake();f.send('I had the shake','shake-report');proposal=f.store.pending(CHAT)[0]
        before=f.state.load_actual_daily_nutrients(DAY)
        now=f.f.clock.now()+timedelta(seconds=2)
        f.f.clock=NutritionApplicationClock(lambda:now)
        with f.store.connection:
            f.store.connection.execute("INSERT INTO shake_intake(local_date,shake_slot,chat_guid,reminder_claimed_at,reminder_delivered_at,status) VALUES(?,?,?,?,?,'pending')",(DAY.isoformat(),'dinner_shake',CHAT,now.isoformat(),now.isoformat()))
        now+=timedelta(seconds=1)
        admit_confirmation(f.store.connection,incoming('other-reminder-yes',now),now)
        f.send('yes','other-reminder-yes')
        self.assertEqual(f.store.load(proposal.proposal_revision_id).status,'awaiting_confirmation')
        self.assertEqual(f.state.load_actual_daily_nutrients(DAY),before)
        self.assertEqual(f.state.load_shake(DAY,'dinner_shake')['status'],'pending')
        # An actual explicit target disambiguates the earlier immutable shake.
        with f.store.connection:
            f.store.connection.execute('UPDATE meal_report_presentations SET transport_guid=? WHERE proposal_revision_id=?',('breakfast-receipt',proposal.proposal_revision_id))
        admit_confirmation(f.store.connection,incoming('explicit-breakfast',f.f.clock.now(),quote='breakfast-receipt'),f.f.clock.now())
        f.send('yes','explicit-breakfast')
        self.assertEqual(f.store.load(proposal.proposal_revision_id).status,'committed')
        self.assertEqual(f.state.load_shake(DAY,'dinner_shake')['status'],'pending')

    def test_meal_then_shake_plain_yes_without_quote_commits_shake_once(self):
        f=approval_fixtures.ShakeApprovalTests();f.setUp();self.addCleanup(f.doCleanups)
        f.seed_shake();before=f.state.load_actual_daily_nutrients(DAY)
        f.send('I had the shake','shake-report');proposal=f.store.pending(CHAT)[0]
        self.assertEqual(f.state.load_actual_daily_nutrients(DAY),before)
        calls=len(f.runner.calls)
        from datetime import timedelta
        from nutrition_optimizer.application_clock import NutritionApplicationClock
        now=f.f.clock.now()+timedelta(seconds=1)
        f.f.clock=NutritionApplicationClock(lambda:now)
        msg=incoming('plain-shake-yes',f.f.clock.now())
        admit_confirmation(f.store.connection,msg,f.f.clock.now())
        f.send('yes','plain-shake-yes');f.send('yes','plain-shake-yes')
        self.assertEqual(len(f.runner.calls),calls)
        self.assertEqual(f.store.load(proposal.proposal_revision_id).status,'committed')
        self.assertEqual(f.state.load_actual_daily_nutrients(DAY).calories_kcal-before.calories_kcal,Decimal(580))
