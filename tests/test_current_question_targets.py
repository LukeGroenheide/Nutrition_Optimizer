"""Current question ownership must not leak from previous model decisions."""
import json
import unittest

from nutrition_optimizer.continuation_contract import continuation_schema
from nutrition_optimizer.semantic_continuation import build_conversation_world, unlinked_questions
from nutrition_optimizer.durable_state import DraftClarification
from tests import test_uncertain_food_reports as reports
from tests.test_semantic_continuity import decision, reference, quantity, stable
from tests.test_semantic_continuation import context
from tests.test_meal_report_world import CHAT


class CurrentQuestionTargetTests(unittest.TestCase):
    def setUp(self):
        fixture=reports.UncertainFoodReportsTests();fixture.setUp()
        self.addCleanup(fixture.doCleanups);fixture.seed();self.f=fixture.f

    def world(self):
        return build_conversation_world(self.f.state,CHAT,self.f.f.clock,None)

    def test_fact_linked_questions_cannot_be_cleared_as_general_questions(self):
        w=self.world();schema=continuation_schema(w)
        self.assertFalse(unlinked_questions(w.contexts[0].effective_draft))
        self.assertEqual(schema['properties']['resolved_question_ids']['maxItems'],0)
        self.assertTrue(schema['properties']['resolved_question_ids']['uniqueItems'])
        before=self.f.draft()
        def output(data):
            c=context(data)
            d=decision(c,[reference(c,['Tomato Soup'],existing=stable(c,'soup'),wording='soup',
                q=quantity('same_as_draft',None,None,None))],intent='clarification')
            d['resolved_question_ids']=['question_obsolete']
            return d
        self.f.runner.payload=output;self.f.send('Tomato Soup','bad-question')
        self.assertEqual(self.f.draft(),before)
        self.assertFalse(self.f.f.intake())

    def test_old_action_ids_are_absent_from_model_history_but_raw_receipt_remains(self):
        con=self.f.state._connection()
        raw=json.loads(con.execute("SELECT decision_json FROM meal_report_continuation_events WHERE source_event_id='report'").fetchone()[0])
        raw['decision']['resolved_question_ids']=['question_obsolete']
        with con:con.execute("UPDATE meal_report_continuation_events SET decision_json=? WHERE source_event_id='report'",(json.dumps(raw),))
        w=self.world();history=w.semantic['recent_turns']
        self.assertNotIn('question_obsolete',json.dumps(history))
        self.assertEqual(json.loads(history[-1]['decision_json'])['user_message'],raw['user_message'])
        self.assertIn('question_obsolete',con.execute("SELECT decision_json FROM meal_report_continuation_events WHERE source_event_id='report'").fetchone()[0])
        self.f.runner.payload=lambda data:decision(context(data),[reference(context(data),['Tomato Soup'],
            existing=stable(context(data),'soup'),wording='soup',q=quantity('same_as_draft',None,None,None))],intent='clarification')
        reply=self.f.send('Tomato Soup','identity-only')
        self.assertNotIn('could not apply',reply)
        facts=self.f.draft().unplanned_items
        self.assertEqual(next(f for f in facts if f.food and f.food.record.name=='Tomato Soup').quantity_text,'5 oz')
        self.assertFalse(self.f.f.intake())

    def test_schema_enumerates_actual_general_questions(self):
        d=self.f.draft()
        self.f.state.save_meal_report_draft(chat_guid=CHAT,persisted_plan=d.persisted_plan,current_draft=d,
            planned_items=d.planned_items,unplanned_items=d.unplanned_items,
            clarifications=(*d.clarifications,DraftClarification('unrecognized_statement',food_text='unclear detail')),
            last_prompt='Which detail?',source_event_id='general-question',intent='meal_report',
            processed_at=self.f.f.clock.now(),report_scope=d.report_scope)
        w=self.world();expected=sorted(unlinked_questions(w.contexts[0].effective_draft))
        self.assertTrue(expected)
        field=continuation_schema(w)['properties']['resolved_question_ids']
        self.assertEqual(field['items']['enum'],expected)
        self.assertNotIn('maxItems',field)
