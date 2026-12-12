"""Completion preserves saved facts; model targets use current exact handles."""
from decimal import Decimal
import json
import unittest

from nutrition_optimizer.continuation_contract import ContinuationDecision
from tests.test_reportable_quantity import QuantityFixture
from tests.test_semantic_continuity import decision, reference, quantity, stable
from tests.test_semantic_continuation import context, food
from tests.test_meal_report_world import CHAT


class CompletionFactContractTests(unittest.TestCase):
    def setUp(self):
        self.f = QuantityFixture(); self.f.setUp(); self.addCleanup(self.f.doCleanups)
        self.f.save('Scrambled Eggs')

    def seed(self, unresolved=False):
        def output(w):
            c = context(w)
            return decision(c, [
                reference(c, ['Scrambled Eggs'], planned='item_1', wording='eggs',
                    q=quantity('as_recommended', None, None, 'recommended eggs')),
                reference(c, ['Braised Vegetables'], wording='vegetables',
                    q=quantity('unspecified', None, None, None) if unresolved else
                    quantity('presentation_unit', '6', food(c, 'Braised Vegetables')['reportable_units'][0]['unit_id'], '6 oz')),
            ], scope='partial')
        self.f.runner.payload = output
        self.f.send('I had the eggs and vegetables', 'seed')

    def complete(self):
        self.f.runner.payload = lambda w: decision(context(w), intent='completion', scope='complete')
        return self.f.send('That’s all', 'completion')

    def test_completion_keeps_exact_facts_and_waits_for_approval_once(self):
        self.seed(); before = self.f.draft()
        self.complete()
        p = self.f.store.pending(CHAT)[0]
        self.assertEqual(Decimal(p.payload['planned'][0]['official_servings']), Decimal(2))
        self.assertEqual(Decimal(p.payload['additional'][0]['official_servings']), Decimal('1.5'))
        self.assertEqual(p.payload['additional'][0]['fact_id'], before.unplanned_items[0].fact_id)
        self.assertFalse(self.f.f.intake())
        self.f.send('That’s all', 'completion')
        self.assertEqual(len(self.f.store.pending(CHAT)), 1)
        self.f.send('yes', 'approval'); self.f.send('yes', 'approval')
        self.assertEqual(len(self.f.f.intake()), 2)

    def test_schema_exposes_exact_current_handles_without_mutating_base_schema(self):
        self.seed(); self.complete()
        call = self.f.runner.calls[-1]
        c = context(json.loads(call['input'])['conversation_world'])
        expected = {None, *(f['stable_fact_key'] for f in c['pending_draft']['facts'])}
        schema = call['schema']
        self.assertEqual(set(schema['$defs']['ContinuationReference']['properties']['target_fact_id']['enum']), expected)
        self.assertEqual(set(schema['properties']['information_fact_id']['enum']), expected)
        self.assertEqual(json.loads(call['prompt'].split('JSON_SCHEMA:', 1)[1]), schema)
        self.assertNotIn('enum', ContinuationDecision.model_json_schema()['properties']['information_fact_id'])
        # The first request had no saved draft, so no model reference can name one.
        self.assertEqual(self.f.runner.calls[0]['schema']['properties']['information_fact_id']['enum'], [None])

    def test_truncated_handle_is_rejected_without_guessing_or_changing_facts(self):
        self.seed(); before = self.f.draft()
        def bad(w):
            c = context(w)
            return decision(c, [reference(c, [], existing=stable(c, 'Braised Vegetables')[:-2],
                identity='preserve', wording='vegetables', q=quantity('same_as_draft', None))],
                intent='completion', scope='complete')
        self.f.runner.payload = bad
        self.f.send('That’s all', 'malformed-completion')
        self.assertEqual(self.f.draft(), before)
        self.assertFalse(self.f.store.pending(CHAT)); self.assertFalse(self.f.f.intake())
        self.assertIn('unchanged', self.f.f.sender.calls[-1][1])

    def test_completion_does_not_resolve_missing_quantity(self):
        self.seed(unresolved=True); before = self.f.draft().unplanned_items[0]
        self.complete()
        after = self.f.draft().unplanned_items[0]
        self.assertEqual(after.fact_id, before.fact_id)
        self.assertEqual(after.quantity_status, 'unresolved')
        self.assertIsNone(after.official_servings)
        self.assertFalse(self.f.store.pending(CHAT)); self.assertFalse(self.f.f.intake())
