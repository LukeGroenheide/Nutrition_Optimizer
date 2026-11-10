"""Cross-item regression checks; controlled meaning tests Python, not live AI."""
from decimal import Decimal
import unittest
from tests import test_recommendation_context_reports as contextual
from tests import test_semantic_continuation as workflow
from tests.test_semantic_continuity import decision, reference, quantity, stable
from tests.test_meal_report_world import CHAT


class GeneralizedFeedbackTests(unittest.TestCase):
    def fixture(self):
        f = contextual.RecommendationContextReportTests()
        f.setUp()
        return f

    def test_resolved_amount_restatements_preserve_proof_across_planned_items(self):
        for position in range(3):
            for relative, multiplier in (('1/2',Decimal('0.5')),('3/2',Decimal('1.5'))):
                with self.subTest(position=position,relative=relative):
                    fixture = self.fixture()
                    try:
                        flow = fixture.flow
                        plan = flow.f.active.plan
                        item = plan.items[position]
                        item_id, name = plan.item_id(item), item.food.record.name
                        flow.runner.payload = lambda w:decision(workflow.context(w),[
                            reference(workflow.context(w),[name],planned=item_id,
                                q=quantity('recommendation_relative',relative,None,'my stated amount'))],scope='partial')
                        flow.send('So far, I ate my stated amount.', 'initial')
                        proof = flow.draft().planned_items[0].quantity_evidence_json
                        expected = item.recommended_official_servings * multiplier
                        flow.runner.payload = lambda w:decision(workflow.context(w),[
                            reference(workflow.context(w),[name],existing=stable(workflow.context(w),name),
                                planned=item_id,q=quantity('same_as_draft',None,None,'that food'))],scope='complete')
                        flow.send('That food is all I had.', 'restate')
                        proposal = flow.store.pending(CHAT)[0]
                        fact = proposal.payload['planned'][0]
                        self.assertEqual(Decimal(fact['official_servings']), expected)
                        self.assertEqual(fact['quantity_evidence_json'], proof)
                        self.assertFalse(flow.f.intake())
                        flow.send('yes','approve')
                        self.assertEqual(len(flow.f.intake()), 1)
                        self.assertEqual(flow.f.intake()[0].plan_item_id, item_id)
                        self.assertEqual(flow.f.intake()[0].official_servings, expected)
                    finally:
                        fixture.doCleanups()

    def test_mixed_display_handles_other_fractions_and_binding_kinds(self):
        cases = (
            (0,'7/8','- 1 + 3/4 × '),
            (1,'7/4','- 1 + 3/4 × the recommended portion of '),
            (2,'9/8','- 2 + 1/4 × '),
        )
        for position, relative, prefix in cases:
            with self.subTest(position=position,relative=relative):
                fixture = self.fixture()
                try:
                    flow = fixture.flow
                    plan = flow.f.active.plan
                    item = plan.items[position]
                    item_id, name = plan.item_id(item), item.food.record.name
                    flow.runner.payload = lambda w:decision(workflow.context(w),[
                        reference(workflow.context(w),[name],planned=item_id,
                            q=quantity('recommendation_relative',relative,None,'my stated amount'))],scope='complete')
                    flow.send('I ate my stated amount. That is all.', 'report')
                    proposal = flow.store.pending(CHAT)[0]
                    self.assertIn(prefix+name,proposal.confirmation_text)
                    self.assertFalse(flow.f.intake())
                    proof = proposal.payload['planned'][0]['quantity_evidence_json']
                    flow.send('yes','approve')
                    self.assertEqual(flow.f.intake()[0].quantity_evidence_json, proof)
                finally:
                    fixture.doCleanups()
