"""Exact quantity, archived codecs, preflight, and post-write recovery."""
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import json
import sqlite3
from unittest.mock import patch

from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.durable_formats import preflight, SUPPORTED_FORMATS, UnsupportedDurableFormatError
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog, NutritionCatalogError
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.presentation_binding import PresentationBinding
from nutrition_optimizer.quantity_units import authoritative_decimal
from tests.test_reportable_quantity import QuantityFixture, UNITS
from tests.test_semantic_continuity import quantity
from tests.test_meal_report_world import CHAT, DAY


class ExactEvidenceTests(QuantityFixture):
    def test_optimizer_retains_source_ratio_before_decimal_and_freezes_it_directly(self):
        from nutrition_optimizer.meal_optimizer import optimize_meal, MealOptimizationPolicy
        from nutrition_optimizer.meal_request import RequestedMealFood
        from nutrition_optimizer.nutrition import DailyLedger
        from nutrition_optimizer.recommendation_rendering import render_meal_recommendation, RecommendedPortionRenderer
        from tests.test_meal_optimizer import targets
        food = self.f.fixture.resolved(UNITS['sticks'][0])
        policy = MealOptimizationPolicy(minimum_servings=Decimal('.25'), maximum_servings_per_food=Decimal('.34'))
        self.assertEqual(policy.exact_serving_multipliers_for(food.record.serving), (Fraction(1, 3),))
        recommendation = optimize_meal(DAY, 1, targets(), DailyLedger(), (food.occurrence,), policy=policy,
            required_foods=(RequestedMealFood(food.record.name, food.source_identifier.kind,
                food.source_identifier.value, food.content_signature),))
        self.assertEqual(recommendation.items[0].exact_official_servings, Fraction(1, 3))
        self.assertEqual(recommendation.items[0].official_servings, authoritative_decimal(Fraction(1, 3)))
        with patch('nutrition_optimizer.exact_quantity.source_baseline', side_effect=AssertionError('new optimizer ratio must not be reconstructed')):
            rendered = render_meal_recommendation(recommendation, RecommendedPortionRenderer())
        self.assertEqual(rendered.meal_plan.items[0].presentation_binding.exact_official_servings, Fraction(1, 3))

    def proposal(self,kind):
        name=UNITS['sticks'][0]
        self.save(name,amount=str(authoritative_decimal(Fraction(1,3))))
        self.output(name,self.unit_quantity('3') if kind=='unit' else quantity('count','3',None,'3 sticks') if kind=='count' else quantity('recommendation_relative','3',None,'three times recommended'))
        self.send('synthetic three sticks','report')
        return self.store.pending(CHAT)[0]

    def test_exact_third_baseline_times_three_is_one_with_useful_display(self):
        p=self.proposal('relative');proof=json.loads(p.payload['planned'][0]['quantity_evidence_json'])
        self.assertEqual(proof['exact_official_servings'],dict(numerator='1',denominator='1'))
        self.assertEqual(proof['baseline']['exact_official_servings'],dict(numerator='1',denominator='3'))
        self.assertEqual(p.payload['planned'][0]['official_servings'],'1')
        self.assertIn('3 × Toasted Grain Sticks',p.confirmation_text)
        self.send('yes','yes');self.assertEqual(self.f.intake()[0].exact_official_servings,Fraction(1))
        self.assertEqual(self.f.intake()[0].quantity_evidence_json,p.payload['planned'][0]['quantity_evidence_json'])

    def test_cross_path_count_unit_and_relative_have_identical_exact_values(self):
        from nutrition_optimizer.meal_report_world import build_meal_report_world
        from nutrition_optimizer.meal_report_validation import BoundSemanticReport, validate_report_claims
        from nutrition_optimizer.meal_report_whole_message import WholeMessageReportResult
        from tests.test_whole_message_report import claim, report
        name=UNITS['sticks'][0];plan=self.save(name,amount=str(authoritative_decimal(Fraction(1,3))))
        world=build_meal_report_world(self.f.catalog,self.state,plan,chat_guid=CHAT,as_of=self.f.clock.now())
        candidate=next(c for c in world.candidates if c.canonical_name==name)
        unit=world.active_items[0].presentation_binding.units[0]
        for kind,value,u in [('count','1',None),('presentation_unit','1',unit.unit_id),('recommendation_relative','1',None)]:
            result=WholeMessageReportResult.model_validate(report(claim(candidate.candidate_id,name,kind,value=value,unit=u,plan_item_id='item_1',text='one stick')))
            fact=validate_report_claims(world,BoundSemanticReport(world,result)).accepted[0]
            self.assertEqual(fact.exact_official_servings,Fraction(1,3));self.assertEqual(fact.official_servings,authoritative_decimal(Fraction(1,3)))

    def test_restart_preserves_exact_proof_and_confirmation_uses_zero_models(self):
        p=self.proposal('relative');calls=len(self.runner.calls)
        with OfficialNutritionCatalog(self.f.catalog.path) as cat:
            store=MealReportProposalStore(DurableMealState(cat))
            loaded=store.load(p.proposal_revision_id);self.assertEqual(loaded.payload_json,p.payload_json)
        self.send('yes','yes');self.assertEqual(len(self.runner.calls),calls)
        with OfficialNutritionCatalog(self.f.catalog.path,read_only=True) as cat:
            self.assertEqual(DurableMealState(cat).get_daily_intake(DAY)[0].exact_official_servings,Fraction(1))

    def test_old_format_one_and_two_decode_without_semantic_upgrade(self):
        binding=self.item(UNITS['sticks'][0],amount='1').presentation_binding
        for version in (1,2):
            old=replace(binding,format_version=version,reportable_units=() if version==1 else binding.units,exact_official_servings=None)
            text=old.to_json();loaded=PresentationBinding.from_json(text)
            self.assertEqual(loaded.to_json(),text);self.assertIsNone(loaded.exact_official_servings)
        self.assertEqual(PresentationBinding.from_json(binding.to_json()).exact_official_servings,Fraction(1))

    def test_unsupported_reader_preflight_rejects_before_open_mutates_state(self):
        self.proposal('relative');before=list(self.f.catalog._connection.iterdump())
        old=dict(SUPPORTED_FORMATS,binding=frozenset({1,2}))
        with self.assertRaisesRegex(UnsupportedDurableFormatError,'unsupported reader capabilities'):
            preflight(self.f.catalog._connection,old)
        with patch('nutrition_optimizer.durable_formats.SUPPORTED_FORMATS',old):
            with self.assertRaisesRegex(NutritionCatalogError,'unsupported reader capabilities'):
                OfficialNutritionCatalog(self.f.catalog.path)
        self.assertEqual(list(self.f.catalog._connection.iterdump()),before)

    def test_post_release_recovery_keeps_intake_guid_proposal_and_presentation(self):
        p=self.proposal('relative');self.send('yes','approval');proof=self.f.intake()[0].quantity_evidence_json
        recovery=self.f.catalog.path.with_name('post-release-restored.sqlite3')
        with sqlite3.connect(recovery) as target:self.f.catalog._connection.backup(target)
        with OfficialNutritionCatalog(recovery) as cat:
            state=DurableMealState(cat);store=MealReportProposalStore(state)
            self.assertEqual(state.get_daily_intake(DAY)[0].quantity_evidence_json,proof)
            self.assertEqual(store.load(p.proposal_revision_id).status,'committed')
            self.assertEqual(store.load(p.proposal_revision_id).payload_json,p.payload_json)
            self.assertIsNotNone(state.load_meal_report_message_event('approval'))
            self.assertTrue(cat._connection.execute('SELECT 1 FROM meal_report_presentations').fetchone())
            store.respond(chat_guid=CHAT,user_text='yes',source_event_id='approval',clock=self.f.clock,calendar=None)
            self.assertEqual(len(state.get_daily_intake(DAY)),1)
            self.assertEqual(cat._connection.execute('PRAGMA integrity_check').fetchone()[0],'ok')
