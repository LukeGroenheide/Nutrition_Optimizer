"""Recover unresolved planned identities and cancel reports without intake."""
from decimal import Decimal
import json
import unittest
from tests import test_semantic_continuity as fixtures
from tests.test_semantic_continuity import context,reference,quantity,decision,stable
from tests.test_semantic_continuation import turn
from tests.test_meal_report_world import CHAT


class ClarificationRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.ContinuityFixture();self.f.setUp();self.addCleanup(self.f.doCleanups)

    def seed(self,kind='recommendation_relative',value='2'):
        def output(w):
            c=context(w)
            return decision(c,[reference(c,['Scrambled Eggs','Mashed Potatoes'],wording='unclear food',
                planned='item_1',q=quantity(kind,value,text='twice the recommended portion')),
                reference(c,[],wording='unlisted bread item',q=quantity('count','1',text='one bread item'))],scope='complete')
        self.f.runner.payload=output;self.f.send('Initial synthetic report','seed')
        self.assertEqual(len(self.f.draft().unplanned_items),2)

    def clarify(self):
        def output(w):
            c=context(w)
            return decision(c,[reference(c,['Scrambled Eggs'],existing=stable(c,'unclear food'),
                wording='the recommended eggs',planned='item_1',operation='correction'),
                reference(c,[],existing=stable(c,'unlisted bread item'),wording='ignore the bread item',
                    disposition='REMOVE_EXISTING_FACT')],intent='clarification')
        self.f.runner.payload=output
        return self.f.send('I meant the recommended eggs; ignore the bread item','clarify')

    def test_clarification_rebinds_to_plan_and_retains_multiplier_before_confirmation(self):
        self.seed();self.clarify()
        proposal=self.f.store.pending(CHAT)[0]
        self.assertFalse(proposal.payload['additional'])
        self.assertEqual(Decimal(proposal.payload['planned'][0]['official_servings']),Decimal('4'))
        self.assertFalse(self.f.f.intake())
        self.f.send('yes','approval')
        self.assertEqual(len(self.f.f.intake()),1)
        self.assertEqual(self.f.f.intake()[0].official_servings,Decimal('4'))
        self.f.send('yes','approval');self.assertEqual(len(self.f.f.intake()),1)

    def test_rebinding_does_not_turn_unsupported_count_into_recommended_quantity(self):
        self.seed('count','2');self.clarify()
        self.assertFalse(self.f.store.pending(CHAT));self.assertFalse(self.f.f.intake())
        draft=self.f.draft()
        self.assertFalse(draft.unplanned_items)
        self.assertEqual(draft.planned_items[0].quantity_status,'unresolved')

    def test_cancel_report_releases_stuck_draft_without_skipping_meal(self):
        self.seed()
        self.f.runner.payload=lambda w:turn('cancel_report',context(w))
        text=self.f.send('Never mind','cancel')
        self.assertIn('Cancelled',text)
        self.assertFalse(self.f.state.list_active_meal_report_drafts(CHAT))
        self.assertFalse(self.f.f.intake())
        self.assertEqual(self.f.state.load_meal_plan(self.f.f.active.plan_id).status,'active')
        calls=len(self.f.runner.calls)
        self.assertEqual(self.f.send('Never mind','cancel'),text)
        self.assertEqual(len(self.f.runner.calls),calls)

    def test_cancel_pending_draft_proposal_invalidates_later_yes(self):
        self.seed();self.clarify()
        proposal=self.f.store.pending(CHAT)[0]
        self.f.runner.payload=lambda w:turn('cancel_report',context(w),proposal=context(w)['proposal_id'])
        self.assertIn('Cancelled',self.f.send('Cancel that report','cancel-proposal'))
        self.assertEqual(self.f.store.load(proposal.proposal_revision_id).status,'cancelled')
        self.assertFalse(self.f.state.list_active_meal_report_drafts(CHAT))
        self.f.send('yes','late-yes');self.assertFalse(self.f.f.intake())

    def test_new_report_after_cancellation_does_not_inherit_abandoned_multiplier(self):
        self.seed()
        self.f.runner.payload=lambda w:turn('cancel_report',context(w))
        self.f.send('Never mind','cancel-before-new')
        self.f.runner.payload=lambda w:decision(context(w),[
            reference(context(w),['Scrambled Eggs'],planned='item_1',
                      q=quantity('as_recommended',None,text='recommended amount'))],scope='complete')
        self.f.send('A fresh report','new-report')
        recent=json.loads(self.f.runner.calls[-1]['input'])['conversation_world']['recent_turns']
        self.assertNotIn('Initial synthetic report',json.dumps(recent))
        self.assertIn('Never mind',json.dumps(recent))
        p=self.f.store.pending(CHAT)[0]
        self.assertEqual(Decimal(p.payload['planned'][0]['official_servings']),Decimal('2'))
        self.assertFalse(p.payload['additional']);self.assertFalse(self.f.f.intake())

    def test_two_unresolved_facts_cannot_silently_collapse_into_one_planned_item(self):
        self.seed();before=self.f.draft()
        def output(w):
            c=context(w)
            return decision(c,[reference(c,['Scrambled Eggs'],existing=stable(c,name),
                planned='item_1',q=quantity('recommendation_relative','2'))
                for name in ['unclear food','unlisted bread item']],intent='clarification')
        self.f.runner.payload=output
        self.f.send('Both were the recommended food','duplicate-promotion')
        self.assertEqual(self.f.draft(),before)
        self.assertFalse(self.f.store.pending(CHAT));self.assertFalse(self.f.f.intake())
