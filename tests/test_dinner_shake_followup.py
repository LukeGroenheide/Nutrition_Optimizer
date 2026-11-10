"""Durable 21:30 follow-up, real presentation receipts, and confirmation authority."""
from contextlib import redirect_stdout
from datetime import timedelta
import unittest
from unittest.mock import patch

from nutrition_optimizer.dinner_shake_followup import QUESTION
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.field_lab import Lab, local_time
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.recommendation_delivery import RecommendationNotAcceptedError
from tests import test_daily_summary as daily
from tests.test_meal_report_world import DAY


class FollowupOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.f = daily.DailySummaryTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.dinner()

    def row(self):
        return self.f.state._connection().execute('SELECT * FROM dinner_shake_followups').fetchone()

    def test_once_per_day_durable_token_and_no_consumption(self):
        f = self.f
        before = f.state.load_actual_daily_nutrients(daily.shakes.DAY)
        self.assertEqual(f.dispatcher.run_once(), ())
        result = f.due()
        self.assertEqual(result[-1]['kind'], 'dinner_shake_reminder')
        self.assertEqual(result[-1]['outcome'], 'delivered')
        self.assertEqual(f.outgoing[0]['text'], QUESTION)
        self.assertEqual(self.row()['delivery_token'], f.outgoing[0]['temp_guid'])
        self.assertEqual(self.row()['transport_guid'], f.outgoing[0]['guid'])
        for _ in range(3):
            f.now += timedelta(minutes=5)
            f.dispatcher.run_once()
        with OfficialNutritionCatalog(f.fixture.path) as catalog:
            f.dispatch(DurableMealState(catalog)).run_once()
        self.assertEqual(len(f.outgoing), 1)
        self.assertEqual(f.state.load_actual_daily_nutrients(daily.shakes.DAY), before)
        self.assertEqual(f.state.load_shake(daily.shakes.DAY,'dinner_shake')['status'], 'pending')
        self.assertFalse(MealReportProposalStore(f.state).pending(f.chat))

    def test_known_failure_retries_same_message_and_guid(self):
        f = self.f
        with patch.object(f.sender,'send_text',side_effect=RecommendationNotAcceptedError):
            self.assertEqual(f.due()[-1]['outcome'], 'delivery_failed')
        frozen = dict(self.row())
        f.now += timedelta(minutes=5)
        f.dispatcher.run_once()
        self.assertEqual(self.row()['status'], 'delivered')
        self.assertEqual(f.outgoing[0]['text'], frozen['message'])
        self.assertEqual(f.outgoing[0]['temp_guid'], frozen['delivery_token'])

    def test_unknown_send_no_retry_and_does_not_block_2300(self):
        f = self.f
        with patch.object(f.sender,'send_text',side_effect=TimeoutError) as send:
            self.assertEqual(f.due()[-1]['outcome'], 'delivery_state_unknown')
            f.dispatcher.run_once()
            self.assertEqual(send.call_count, 1)
        f.now = local_time(f'{daily.shakes.DAY}T23:00:00')
        f.dispatcher.run_once()
        self.assertEqual(len(f.outgoing), 1)
        self.assertTrue(f.outgoing[0]['text'].startswith('Daily summary'))
        self.assertEqual(self.row()['status'], 'sending')

    def test_resolved_shake_cancels_known_failure_retry(self):
        f = self.f
        with patch.object(f.sender,'send_text',side_effect=RecommendationNotAcceptedError):
            f.due()
        f.state.resolve_shake(daily.shakes.DAY,'dinner_shake',f.chat,'skip',confirmed=False,resolved_at=f.now)
        # Follow-up also guards a stale scheduler decision directly.
        f.dispatcher.followup.run_once(daily.shakes.DAY.isoformat())
        self.assertEqual(self.row()['status'], 'cancelled')
        self.assertFalse(f.outgoing)

    def test_transport_unlocked_and_competing_owner_cannot_send(self):
        f = self.f
        original = f.sender.send_text
        def send(*args, **kwargs):
            with OfficialNutritionCatalog(f.fixture.path) as catalog:
                con = catalog._connection
                con.execute('BEGIN IMMEDIATE');con.rollback()
                results = f.dispatch(DurableMealState(catalog)).run_once()
                self.assertEqual(results[-1]['outcome'], 'delivery_state_unknown')
            return original(*args, **kwargs)
        with patch.object(f.sender,'send_text',side_effect=send):
            f.due()
        self.assertEqual(len(f.outgoing), 1)

    def test_no_reminder_at_cutoff_or_for_resolved_shake(self):
        f = self.f
        f.now = local_time(f'{daily.shakes.DAY}T23:00:00')
        f.dispatcher.run_once()
        self.assertIsNone(self.row())
        self.assertEqual(len(f.outgoing), 1)
        self.assertTrue(f.outgoing[0]['text'].startswith('Daily summary'))

    def test_known_failure_does_not_retry_after_user_opens_confirmation(self):
        f = self.f
        with patch.object(f.sender,'send_text',side_effect=RecommendationNotAcceptedError):
            f.due()
        MealReportProposalStore(f.state).freeze_shake(chat_guid=f.chat,
            shake_slot='dinner_shake',source_event_id='subsequent-shake-report',clock=f.clock)
        f.dispatcher.run_once()
        self.assertEqual(self.row()['status'], 'cancelled')
        self.assertFalse(f.outgoing)


class FollowupWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.workflow = daily.DailySummaryWorkflowTests()
        self.workflow.setUp()
        self.addCleanup(self.workflow.doCleanups)
        self.workflow.seed_dinner()
        self.f = self.workflow.f

    def report(self):
        self.f.process.side_effect = self.workflow.shake_response('shake_confirmation')
        self.f.send('I drank the dinner shake', 'shake-report')
        self.f.process.side_effect = self.f.infer
        return next(p for p in self.f.trace()['after']['business']['meal_report_proposals']
                    if p['status']=='awaiting_confirmation')

    def test_frozen_confirmation_represented_with_real_receipt_then_yes(self):
        f = self.f
        original = self.report()
        with redirect_stdout(f.output):f.subject.checkpoint('before-evening-reminder')
        f.tick('21:30:00')
        trace = f.trace()
        self.assertEqual(trace['outgoing'][0]['text'], original['confirmation_text'])
        proposal = trace['after']['business']['meal_report_proposals'][0]
        self.assertEqual(proposal['payload_json'], original['payload_json'])
        self.assertGreater(proposal['delivery_generation'], original['delivery_generation'])
        reminder = trace['after']['business']['dinner_shake_followups'][0]
        presentation = trace['after']['business']['meal_report_presentations'][-1]
        self.assertEqual(presentation['transport_guid'], trace['outgoing'][0]['guid'])
        self.assertEqual(reminder['transport_guid'], presentation['transport_guid'])
        self.assertEqual(trace['after']['business']['shake_intake'][0]['status'], 'pending')
        f.subject = Lab(f.run)
        f.send('yes', 'reminder-approval')
        trace = f.trace()
        self.assertEqual(trace['model_calls'], 0)
        self.assertEqual(trace['after']['business']['shake_intake'][0]['status'], 'confirmed')
        self.assertTrue(trace['outgoing'][-1]['text'].startswith('Daily summary'))
        with redirect_stdout(f.output):f.subject.restore('before-evening-reminder')
        f.subject = Lab(f.run)
        f.tick('21:30:00')
        self.assertEqual(len(f.trace()['outgoing']), 1)
        self.assertEqual(f.trace()['outgoing'][0]['text'], original['confirmation_text'])

    def test_question_is_visible_to_interpreter_and_yes_only_proposes(self):
        f = self.f
        f.tick('21:30:00')
        shown = f.trace()['outgoing'][0]['text']
        self.assertEqual(shown, QUESTION)
        infer = self.workflow.shake_response('shake_confirmation')
        def answer(command, **kwargs):
            import json
            world = json.loads(json.loads(command[-1])['args']['input'])['conversation_world']
            self.assertEqual(world['pending_shakes'][0]['reminder_text'], shown)
            self.assertIn('21:30', world['pending_shakes'][0]['reminder_delivered_at'])
            return infer(command, **kwargs)
        f.process.side_effect = answer
        f.send('yes', 'answer-evening-question')
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'pending')
        self.assertEqual(len(f.trace()['after']['business']['meal_report_proposals']), 1)
        self.assertEqual(len(f.trace()['outgoing']), 1)  # No immediate duplicate reminder.
        f.process.side_effect = f.infer
        f.send('yes', 'approve-evening-report')
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'confirmed')

    def test_uncertain_confirmation_reminder_cannot_authorize_intake(self):
        f = self.f
        self.report()
        real = f.subject.sender.send_text
        def lost_receipt(*args, **kwargs):
            real(*args, **kwargs)
            raise TimeoutError('simulated lost acknowledgement')
        with patch.object(f.subject.sender,'send_text',side_effect=lost_receipt):
            f.tick('21:30:00')
        state = f.trace()['after']['business']
        self.assertEqual(state['dinner_shake_followups'][0]['status'], 'sending')
        self.assertEqual(state['meal_report_proposals'][0]['binding_valid'], 0)
        f.send('yes', 'uncertain-reminder-yes')
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'pending')
        f.tick('23:00:00')
        self.assertTrue(f.trace()['outgoing'][-1]['text'].startswith('Daily summary'))

    def test_claim_and_presentation_roll_back_together(self):
        f = self.f
        original = self.report()
        method = MealReportProposalStore.mark_delivery
        def fail_after_mark(store, *args, **kwargs):
            result = method(store,*args,**kwargs)
            if kwargs.get('in_transaction'):raise RuntimeError('interrupted before claim commit')
            return result
        with patch.object(MealReportProposalStore,'mark_delivery',fail_after_mark):
            with self.assertRaises(RuntimeError):f.tick('21:30:00')
        state = f.subject.snapshot()['business']
        self.assertFalse(state['dinner_shake_followups'])
        self.assertEqual(state['meal_report_proposals'][0]['delivery_generation'], original['delivery_generation'])
        self.assertEqual(state['meal_report_proposals'][0]['binding_valid'], original['binding_valid'])

    def test_quote_of_question_is_a_report_answer_not_approval(self):
        f = self.f
        f.tick('21:30:00')
        question_guid = f.trace()['outgoing'][0]['guid']
        before = f.trace()['after']['business']['accepted_intake_entries']
        f.process.side_effect = self.workflow.shake_response('shake_confirmation')
        with redirect_stdout(f.output):
            f.subject.send('yes','quoted-question',reply_to=question_guid)
        trace = f.trace()
        self.assertEqual(trace['model_calls'], 1)
        self.assertEqual(trace['after']['business']['accepted_intake_entries'], before)
        self.assertEqual(trace['after']['business']['shake_intake'][0]['status'], 'pending')
        self.assertEqual(len(trace['after']['business']['meal_report_proposals']), 1)


class FollowupCompetingActionTests(unittest.TestCase):
    def setUp(self):
        self.workflow = daily.DailySummaryWorkflowTests()
        self.workflow.setUp()
        self.addCleanup(self.workflow.doCleanups)
        self.f = self.workflow.f
        self.f.tick()
        self.f.send()  # A real frozen breakfast report remains unconfirmed.
        self.old = self.f.trace()['after']['business']['meal_report_proposals'][0]
        self.workflow.seed_dinner()
        self.intake = self.f.subject.snapshot()['business']['accepted_intake_entries']

    def test_yes_answers_question_without_approving_other_report(self):
        f = self.f
        f.tick('21:30:00')
        self.assertEqual(f.trace()['outgoing'][0]['text'], QUESTION)
        f.process.side_effect = self.workflow.shake_response('shake_confirmation')
        f.send('yes','answer-question-with-competing-report')
        state = f.trace()['after']['business']
        old = next(p for p in state['meal_report_proposals']
                   if p['proposal_revision_id']==self.old['proposal_revision_id'])
        self.assertEqual(old['status'], 'awaiting_confirmation')
        self.assertEqual(state['accepted_intake_entries'], self.intake)
        self.assertEqual(state['shake_intake'][0]['status'], 'pending')
        self.assertEqual(f.trace()['model_calls'], 1)
        self.assertEqual(len(state['meal_report_proposals']), 2)

    def test_unknown_question_delivery_blocks_older_confirmation(self):
        f = self.f
        from nutrition_optimizer.confirmation_binding import binding_reasons, latest_presentation
        with patch.object(f.subject.sender,'send_text',side_effect=TimeoutError):
            f.tick('21:30:00')
        with OfficialNutritionCatalog(f.subject.db) as catalog:
            state = DurableMealState(catalog,clock=f.subject.clock)
            con = catalog._connection
            proposal = MealReportProposalStore(state).load(self.old['proposal_revision_id'])
            reasons = binding_reasons(con,proposal,latest_presentation(con,f.subject.manifest['chat']),f.subject.clock.now())
            self.assertIn('competing_shake_presentation', reasons)
        f.send('yes','uncertain-question-approval')
        self.assertEqual(f.trace()['after']['business']['accepted_intake_entries'], self.intake)
        self.assertEqual(f.trace()['after']['business']['shake_intake'][0]['status'], 'pending')

    def test_no_answers_question_without_cancelling_other_report(self):
        f = self.f
        f.tick('21:30:00')
        f.process.side_effect = self.workflow.shake_response('shake_rejection')
        f.send('no','decline-question-with-competing-report')
        state = f.trace()['after']['business']
        old = next(p for p in state['meal_report_proposals']
                   if p['proposal_revision_id']==self.old['proposal_revision_id'])
        self.assertEqual(old['status'], 'awaiting_confirmation')
        self.assertEqual(state['accepted_intake_entries'], self.intake)
        self.assertEqual(state['shake_intake'][0]['status'], 'skipped')
        self.assertTrue(f.trace()['outgoing'][-1]['text'].startswith('Daily summary'))

    def test_question_interrupts_old_binding_even_without_followup_table(self):
        f = self.f
        f.tick('21:30:00')
        from nutrition_optimizer.confirmation_binding import binding_reasons, latest_presentation
        with OfficialNutritionCatalog(f.subject.db) as catalog:
            state = DurableMealState(catalog,clock=f.subject.clock)
            con = catalog._connection
            with con:con.execute('DROP TABLE dinner_shake_followups')
            # A reader unaware of the new table still honors the existing interruption field.
            proposal = MealReportProposalStore(state).load(self.old['proposal_revision_id'])
            self.assertIn('intervening_report_prompt', binding_reasons(con,proposal,
                latest_presentation(con,f.subject.manifest['chat']),f.subject.clock.now()))
        f.send('yes','old-reader-safety')
        self.assertEqual(f.trace()['after']['business']['accepted_intake_entries'], self.intake)
