"""Mixed-number displays keep exact proof and frozen historical approvals."""
from decimal import Decimal
import unittest
from unittest.mock import patch
from nutrition_optimizer import meal_report_proposal as proposals
from nutrition_optimizer.durable_formats import preflight, SUPPORTED_FORMATS, UnsupportedDurableFormatError
from tests import test_recommendation_context_reports as contextual
from tests.test_meal_report_world import CHAT


class MixedConfirmationDisplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture=contextual.RecommendationContextReportTests()
        self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.flow=self.fixture.flow
        def report(world):
            result=self.fixture.report(world)
            result['references'][0]['quantity']['value']='1.5'
            result['references'][0]['quantity']['text']='one and a half rolls'
            return result
        self.flow.runner.payload=report

    def test_mixed_display_retains_exact_proof_through_approval_and_reopen(self):
        self.flow.send('I had one and a half rolls, the eggs and the biscuits','report')
        proposal=self.flow.store.pending(CHAT)[0]
        self.assertIn('1 + 1/2 × Cinnamon Rolls',proposal.confirmation_text)
        self.assertEqual(proposal.payload['quantity_display_policy'],'quantity_evidence_mixed_v4')
        self.assertEqual(Decimal(proposal.payload['planned'][0]['official_servings']),Decimal('1.5'))
        self.assertFalse(self.flow.f.intake())
        from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
        from nutrition_optimizer.durable_state import DurableMealState
        with OfficialNutritionCatalog(self.flow.f.catalog.path,read_only=True) as catalog:
            loaded=proposals.MealReportProposalStore(DurableMealState(catalog)).load(proposal.proposal_revision_id)
            self.assertEqual(loaded.payload_json,proposal.payload_json)
        self.flow.send('yes','approve')
        self.assertEqual(self.flow.f.intake()[0].official_servings,Decimal('1.5'))
        self.assertEqual(self.flow.f.intake()[0].quantity_evidence_json,proposal.payload['planned'][0]['quantity_evidence_json'])

    def test_old_display_remains_frozen_and_approvable(self):
        with patch.object(proposals,'CURRENT_QUANTITY_DISPLAY_POLICY','quantity_evidence_v3'):
            self.flow.send('I had one and a half rolls, the eggs and the biscuits','old-report')
        proposal=self.flow.store.pending(CHAT)[0]
        self.assertIn('3/2 × Cinnamon Rolls',proposal.confirmation_text)
        self.flow.send('yes','old-approve')
        self.assertEqual(self.flow.f.intake()[0].official_servings,Decimal('1.5'))
        self.assertEqual(self.flow.store.load(proposal.proposal_revision_id).confirmation_text,proposal.confirmation_text)

    def test_old_reader_rejects_new_display_instead_of_reinterpreting(self):
        self.flow.send('I had one and a half rolls, the eggs and the biscuits','new-report')
        supported=dict(SUPPORTED_FORMATS,quantity_display=SUPPORTED_FORMATS['quantity_display']-{'quantity_evidence_mixed_v4'})
        with self.assertRaises(UnsupportedDurableFormatError):
            preflight(self.flow.state._connection(),supported)
        self.assertFalse(self.flow.f.intake())
