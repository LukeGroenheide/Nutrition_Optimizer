"""Astra authority regressions through the shared coordinator and SQLite."""
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.presentation_binding import freeze_presentation, PresentationKind
from nutrition_optimizer.serving_presentation import ServingPresentationCalibration
from tests.test_reportable_quantity import QuantityFixture, UNITS
from tests.test_semantic_continuity import quantity, reference, decision, stable
from tests.test_semantic_continuation import context, food, turn
from tests.test_meal_report_world import CHAT, DAY, T0, menu_food
from tests.test_food_resolution import mapped, menu_day
from tests.test_historical_retrieval import HistoricalFixture


class IdentityQuantityTests(QuantityFixture):
    def seed_additional(self, name, q):
        self.save('Scrambled Eggs')
        self.runner.payload = lambda w: decision(context(w), [reference(context(w), [name], wording=name, q=q(context(w)) if callable(q) else q)], scope='partial')
        self.send('synthetic initial report', 'initial')

    def correct(self, old, new):
        self.runner.payload = lambda w: decision(context(w), [reference(context(w), [new],
            existing=stable(context(w), old), wording=new, operation='correction',
            q=quantity('same_as_draft', None, None, 'same amount'))], intent='correction', scope='complete')
        return self.send('synthetic identity correction, same amount', 'correct')

    def test_exact_astra_count_to_soup_reopens_only_quantity_and_retains_wording(self):
        self.seed_additional(UNITS['sticks'][0], quantity('count', '2', None, '2 sticks'))
        self.correct(UNITS['sticks'][0], 'Tomato Soup')
        fact = self.draft().unplanned_items[0]
        self.assertEqual(fact.food.record.name, 'Tomato Soup')
        self.assertEqual(fact.quantity_text, '2 sticks')
        self.assertIsNone(fact.official_servings)
        self.assertEqual([(q.dimension, q.reason) for q in self.draft().clarifications],
                         [('quantity', 'identity_changed_quantity_unverified')])
        self.assertFalse(self.store.pending(CHAT)); self.assertFalse(self.f.intake())

    def test_portable_cup_expression_is_revalidated_not_old_multiplier(self):
        foods = [(menu_food(31000+i, n, quantity=q, unit=u), 'Unit Station') for i,(n,q,u) in enumerate(UNITS.values())]
        foods += [(menu_food(34000,'Another Soup',quantity='1',unit='Cup'),'Unit Station'),
                  (menu_food(34001,'Scrambled Eggs',quantity='4',unit='Ounce'),'Grill')]
        self.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',tuple(foods))),requested_start=DAY,requested_end=DAY,observed_at=T0)
        self.seed_additional('Tomato Soup', lambda c: quantity('presentation_unit','1',food(c,'Tomato Soup')['reportable_units'][0]['unit_id'],'1 cup'))
        self.assertEqual(self.draft().unplanned_items[0].official_servings, Decimal(2))
        self.correct('Tomato Soup', 'Another Soup')
        p = self.store.pending(CHAT)[0]
        self.assertEqual(Decimal(p.payload['additional'][0]['official_servings']), Decimal(1))
        self.send('yes','yes'); self.assertEqual(self.f.intake()[0].official_servings, Decimal(1))

    def test_scoop_is_not_portable_by_linguistic_name(self):
        self.seed_additional('Cottage Cheese', lambda c: quantity('presentation_unit','1',food(c,'Cottage Cheese')['reportable_units'][0]['unit_id'],'1 scoop'))
        self.correct('Cottage Cheese','Tomato Soup')
        self.assertIsNone(self.draft().unplanned_items[0].official_servings)

    def test_restart_keeps_expression_and_duplicate_correction_replays(self):
        self.seed_additional(UNITS['sticks'][0], quantity('count','2',None,'2 sticks'))
        with OfficialNutritionCatalog(self.f.catalog.path,read_only=True) as cat:
            loaded=DurableMealState(cat).list_active_meal_report_drafts(CHAT)[0]
            self.assertEqual(json.loads(loaded.unplanned_items[0].quantity_evidence_json)['expression']['value'],'2')
        self.correct(UNITS['sticks'][0],'Tomato Soup'); before=self.draft()
        calls=len(self.runner.calls); self.send('synthetic identity correction','correct')
        self.assertEqual(len(self.runner.calls),calls); self.assertEqual(self.draft(),before)

    def test_empty_historical_offer_does_not_constrain_new_current_identity(self):
        self.save('Scrambled Eggs')
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),[],wording='mystery pastry',q=quantity('count','1',None,'1 piece'))],scope='partial')
        self.send('mystery pastry','initial'); prior=self.draft().unplanned_items[0]
        self.assertEqual(prior.historical_offer.choices,())
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Tomato Soup'],existing=stable(context(w),'mystery pastry'),wording='Tomato Soup',operation='correction',q=quantity('presentation_unit','1',food(context(w),'Tomato Soup')['reportable_units'][0]['unit_id'],'1 cup'))],intent='correction',scope='partial')
        self.send('actually tomato soup','correct'); fact=self.draft().unplanned_items[0]
        self.assertEqual(fact.food.record.name,'Tomato Soup'); self.assertIsNone(fact.historical_offer)
        archived=self.f.catalog._connection.execute('SELECT historical_offer_json FROM meal_report_draft_unplanned_item_history WHERE fact_id=?',(prior.fact_id,)).fetchone()
        self.assertEqual(archived[0],prior.historical_offer.to_json())

    def test_current_identity_clarification_retires_offer_without_correction_label(self):
        self.save('Scrambled Eggs')
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),[],wording='mystery pastry',q=quantity('count','1',None,'1 piece'))],scope='partial')
        self.send('mystery pastry','initial');prior=self.draft().unplanned_items[0]
        self.runner.payload=lambda w:decision(context(w),[reference(context(w),['Tomato Soup'],
            existing=stable(context(w),'mystery pastry'),wording='Tomato Soup',operation='state',
            q=quantity('presentation_unit','1',food(context(w),'Tomato Soup')['reportable_units'][0]['unit_id'],'1 cup'))],intent='clarification',scope='partial')
        self.send('That was tomato soup, one cup','clarified')
        fact=self.draft().unplanned_items[0]
        self.assertEqual(fact.food.record.name,'Tomato Soup')
        self.assertEqual(fact.official_servings,Decimal(2))
        self.assertIsNone(fact.historical_offer)
        self.assertEqual(self.f.catalog._connection.execute('SELECT historical_offer_json FROM meal_report_draft_unplanned_item_history WHERE fact_id=?',(prior.fact_id,)).fetchone()[0],prior.historical_offer.to_json())

    def test_no_plan_handoff_is_not_a_semantic_failure(self):
        self.runner.payload=lambda w:turn('legacy_request')
        self.send('Recommend breakfast','no-plan')
        self.assertEqual(self.f.catalog._connection.execute('SELECT count(*) FROM meal_report_continuation_diagnostics').fetchone()[0],0)
        self.assertEqual(self.state.load_meal_report_message_event('no-plan').outcome_type,'no_reportable_context')


class PopulatedOfferTests(HistoricalFixture):
    def test_current_clarification_does_not_require_correction_operation(self):
        self.seed('vegetables');prior=self.draft().unplanned_items[0]
        self.output=lambda w:decision(context(w),[reference(context(w),['Scrambled Eggs'],existing=stable(context(w),'carrots'),wording='Scrambled Eggs',operation='state',q=quantity('measure','4','oz','4 oz'))],intent='clarification',scope='partial')
        self.send('That was four ounces of eggs','clarified')
        fact=self.draft().unplanned_items[0]
        self.assertEqual(fact.food.record.name,'Scrambled Eggs')
        self.assertEqual(fact.official_servings,Decimal(1));self.assertIsNone(fact.historical_offer)
        self.assertEqual(self.f.catalog._connection.execute('SELECT historical_offer_json FROM meal_report_draft_unplanned_item_history WHERE fact_id=?',(prior.fact_id,)).fetchone()[0],prior.historical_offer.to_json())

    def test_populated_historical_offer_retires_on_current_identity_correction(self):
        self.seed('vegetables'); prior=self.draft().unplanned_items[0]
        self.assertTrue(prior.historical_offer.choices)
        self.output=lambda w:decision(context(w),[reference(context(w),['Scrambled Eggs'],existing=stable(context(w),'carrots'),wording='Scrambled Eggs',operation='correction',q=quantity('measure','4','oz','4 oz'))],intent='correction',scope='partial')
        self.send('Actually four ounces of eggs','correct')
        fact=self.draft().unplanned_items[0]
        self.assertIsNone(fact.historical_offer); self.assertEqual(fact.official_servings,Decimal(1))
        archived=self.f.catalog._connection.execute('SELECT historical_offer_json FROM meal_report_draft_unplanned_item_history WHERE fact_id=?',(prior.fact_id,)).fetchone()[0]
        self.assertEqual(archived,prior.historical_offer.to_json())


class CalibrationScopeTests(QuantityFixture):
    def calibration(self):
        f=self.f.fixture.resolved('Observed Grain Bowl')
        return f, ServingPresentationCalibration('synthetic-scope',1,'Synthetic observed marked portions',f.source_identifier,
            f.record.serving.quantity,f.record.serving.unit,f.record.name,Decimal(2),'marked portion','marked portions',('marked portion','marked portions'),
            scope_content_signature=f.content_signature,scope_station_name=f.occurrence.station_name,scope_station_concept_id=f.occurrence.station_concept_id)

    def test_exact_version_and_station_scope(self):
        f,c=self.calibration()
        args=dict(content_signature=f.content_signature,station_name=f.occurrence.station_name,station_concept_id=f.occurrence.station_concept_id)
        self.assertTrue(c.matches(f.source_identifier,f.record.serving,**args))
        for changed in [dict(content_signature='nutrition-changed'),dict(content_signature='recipe-changed'),dict(station_name='Other'),dict(station_concept_id='other')]:
            self.assertFalse(c.matches(f.source_identifier,f.record.serving,**dict(args,**changed)))
        self.assertEqual(freeze_presentation(f,Decimal(1),'2 marked portions',PresentationKind.CALIBRATED_VISUAL,c).calibration,c)

    def test_broader_scope_requires_explicit_data(self):
        f,c=self.calibration(); broad=replace(c,scope_policy='source_serving',scope_any_station=True)
        self.assertTrue(broad.matches(f.source_identifier,f.record.serving,content_signature='other-version',station_name='Other'))
        self.assertFalse(replace(c,scope_content_signature=None).matches(f.source_identifier,f.record.serving))

    def test_archival_calibration_cannot_authorize_new_binding(self):
        f,c=self.calibration(); old=replace(c,scope_policy='archival')
        with self.assertRaisesRegex(ValueError,'not authorized'):
            freeze_presentation(f,Decimal(1),'2 marked portions',PresentationKind.CALIBRATED_VISUAL,old)


class ReviewedHistoricalDimensionTests(HistoricalFixture):
    def test_quantity_only_correction_retains_exact_offer_and_typed_expression(self):
        self.seed('vegetables');prior=self.draft().unplanned_items[0]
        self.assertIsNotNone(prior.quantity_evidence_json)
        self.assertEqual(json.loads(prior.quantity_evidence_json)['expression']['value'],'2')
        self.output=lambda w:decision(context(w),[reference(context(w),[],existing=stable(context(w),'carrots'),
            wording='carrots',identity='preserve',operation='correction',q=quantity('count','3',None,'3 portions'))],intent='correction',scope='preserve')
        self.send('Actually three portions, same food','quantity-only')
        fact=self.draft().unplanned_items[0]
        self.assertEqual(fact.historical_offer,prior.historical_offer)
        self.assertEqual(json.loads(fact.quantity_evidence_json)['expression']['value'],'3')
        self.assertEqual(fact.identity_status,'unresolved');self.assertIsNone(fact.official_servings)
        with OfficialNutritionCatalog(self.f.catalog.path,read_only=True) as cat:
            loaded=DurableMealState(cat).list_active_meal_report_drafts(CHAT)[0].unplanned_items[0]
            self.assertEqual(loaded.historical_offer,prior.historical_offer)
            self.assertEqual(loaded.quantity_evidence_json,fact.quantity_evidence_json)
        self.assertFalse(self.f.intake())


class ReviewedRuntimeRecoveryTests(QuantityFixture):
    def test_ingress_bookkeeping_does_not_hide_or_invent_business_mutation(self):
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'benchmarks'), *sys.path]):
            from semantic_continuity_rehearsal import synthetic_turn
        self.save(UNITS['sticks'][0])
        self.output(UNITS['sticks'][0], self.unit_quantity('2'))
        real_runner = self.interpreter._task._runner
        failure = subprocess.CompletedProcess([], 0, json.dumps({
            'ok': False, 'error': {'code': 'internal_error', 'message': 'tool execution failed'}}))
        attempts = []
        def run(command, **kwargs):
            attempts.append(command)
            return failure if len(attempts) == 1 else real_runner(command, **kwargs)
        recoveries = []
        with tempfile.TemporaryDirectory() as directory, patch.object(self.interpreter._task, '_runner', side_effect=run):
            synthetic_turn(self, 'I ate two sticks. That is all.', 'runtime-attempt', Path(directory), recoveries)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(len(recoveries), 1)
        self.assertTrue(recoveries[0]['business_state_unchanged'])
        self.assertTrue(recoveries[0]['explicit_new_guid_retry'])
        self.assertIn("couldn't process", recoveries[0]['reply'])
        guids = [r[0] for r in self.f.catalog._connection.execute('SELECT source_event_id FROM confirmation_ingress ORDER BY rowid')]
        self.assertEqual(guids, ['runtime-attempt', 'runtime-attempt-explicit-retry'])
        self.assertEqual(len(self.store.pending(CHAT)), 1)
        self.assertFalse(self.f.intake())
