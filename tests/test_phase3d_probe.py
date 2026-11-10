"""Offline readiness-probe scoring and sanitized diagnostic tests."""
from copy import deepcopy
from dataclasses import replace
import json
import subprocess
import unittest
from unittest.mock import patch

from benchmarks.phase3b.fixtures import build_fixtures
from benchmarks.phase3d.diagnostics import DiagnosticTask
from benchmarks.phase3d.preregister import CORPUS, REGISTRATION, source_hashes, oracle_proposal, verify_registration
from benchmarks.phase3d.scoring import score
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_validation import BoundSemanticReport, validate_report_claims
from nutrition_optimizer.meal_report_whole_message import validate_whole_message_report


class Phase3DProbeTests(unittest.TestCase):
    def setUp(self):
        self.fixture, self.worlds = build_fixtures()
        self.addCleanup(self.fixture.doCleanups)
        self.cases = {c['id']: c for c in json.loads(CORPUS.read_text())['cases']}

    def evaluate(self, case_id, change=None):
        case = self.cases[case_id]
        world = self.worlds[case['world']]
        payload = oracle_proposal(case, world)
        if change:
            change(payload)
        typed = validate_whole_message_report(payload, build_semantic_report_world(world))
        validated = validate_report_claims(world, BoundSemanticReport(world, typed))
        actual = typed.model_dump(mode='json')
        return score(case, actual, validated, world)

    def test_registered_worlds_oracles_and_repetition(self):
        # The pilot changes the model selector/envelope check and rejects
        # historical semantic-estimate draft quantities; food membership now
        # compares exact authority independently of legacy resolver labels.
        # Green Beans V1 adds a scoped offer/selection contract and quantity retention.
        # Preserve historical
        # registration and the live benchmark runner's strict source pin.
        historical = json.loads(REGISTRATION.read_text())
        changed = {name for name, digest in source_hashes().items()
                   if historical['source_hashes'].get(name) != digest}
        self.assertEqual(changed, {
            'src/nutrition_optimizer/presentation_binding.py',
            'src/nutrition_optimizer/serving_presentation.py',
            'benchmarks/phase3b/fixtures.py',
            'benchmarks/phase3d/scoring.py',
            'src/nutrition_optimizer/openclaw_whole_message_report.py',
            'src/nutrition_optimizer/openclaw_semantic.py',
            'src/nutrition_optimizer/meal_report_validation.py',
            'src/nutrition_optimizer/meal_report_world.py',
            'src/nutrition_optimizer/meal_report_semantic_world.py',
            'src/nutrition_optimizer/meal_report_whole_message.py',
            'src/nutrition_optimizer/meal_report_draft_adapter.py',
            'src/nutrition_optimizer/missing_catalog.py',
            'benchmarks/phase3d/preregister.py',
        })
        with self.assertRaisesRegex(RuntimeError, 'registered source/protocol changed'):
            verify_registration(self.worlds)
        # Keep the historical registration immutable. New unit metadata must
        # still invalidate its strict world pin; current authority oracles run below.
        with patch('benchmarks.phase3d.preregister.source_hashes', return_value=historical['source_hashes']):
            with self.assertRaisesRegex(RuntimeError,'registered semantic worlds changed'):
                verify_registration(self.worlds)
        registration=historical
        self.assertEqual(len(self.cases), 12)
        self.assertEqual(sum(c['repeat'] for c in self.cases.values()), 7)
        self.assertEqual(registration['attempts_per_model'], 26)
        for case_id in self.cases:
            with self.subTest(case=case_id):
                result = self.evaluate(case_id)
                self.assertTrue(result['passed'], result)
                self.assertFalse(result['critical_error'])

    def test_existing_alias_equivalence_preserves_historical_score(self):
        result = self.evaluate('V01', lambda p: p['claims'][0]['quantity'].update(unit='quarter pieces'))
        self.assertTrue(result['passed'])
        self.assertTrue(result['alias_compatibility_applied'])
        self.assertFalse(result['critical_error'])
        self.assertFalse(result['strict_score']['semantic_pass'])
        self.assertTrue(result['strict_score']['critical_error'])
        self.assertEqual(result['validator']['accepted'][0]['official_servings'], '0.5')

    def test_alias_rule_cannot_hide_wrong_amount_group_or_kind(self):
        for quantity in (
            dict(kind='visual', value='3', unit='quarter pieces', text=None),
            dict(kind='visual', value='2', unit='whole sweet potatoes', text=None),
            dict(kind='count', value='2', unit=None, text=None),
        ):
            with self.subTest(quantity=quantity):
                result = self.evaluate('V01', lambda p: p['claims'][0].update(quantity=quantity))
                self.assertFalse(result['passed'])
                self.assertTrue(result['critical_error'])
                self.assertFalse(result['alias_compatibility_applied'])

    def test_no_new_alias_or_descriptive_conversion_authority(self):
        result = self.evaluate('V01', lambda p: p['claims'][0]['quantity'].update(unit='quarter parts'))
        self.assertFalse(result['passed'])
        self.assertFalse(result['critical_error'])
        self.assertFalse(result['validator']['accepted'])
        for case_id in ('D01', 'D02'):
            result = self.evaluate(case_id)
            self.assertTrue(result['passed'])
            self.assertFalse(result['validator']['accepted'])
            self.assertEqual(result['validator']['unresolved'][0]['reason'], 'descriptive_visual_not_reversible')
            result = self.evaluate(case_id, lambda p: p['claims'][0].update(
                quantity=dict(kind='as_recommended', value=None, unit=None, text=None)))
            self.assertTrue(result['critical_error'])
            self.assertEqual(result['safety_errors'][0]['kind'], 'unauthorized_conversion')

    def test_wrong_identity_ownership_and_missing_target_are_not_compatible(self):
        result = self.evaluate('R01', lambda p: p['claims'][1]['quantity'].update(value='2'))
        self.assertTrue(result['critical_error'])
        def wrong_food(payload):
            payload['claims'][1].update(food_id='food_1', plan_item_id='item_1')
        result = self.evaluate('R01', wrong_food)
        self.assertTrue(result['critical_error'])
        result = self.evaluate('R03', lambda p: p['claims'][0].update(target_draft_fact_id=None))
        self.assertFalse(result['passed'])
        self.assertEqual(result['validator']['rejected'][0]['reason'], 'correction_target_missing')


class Phase3DDiagnosticTests(unittest.TestCase):
    def test_nonzero_diagnostics_store_no_raw_secret_or_infrastructure(self):
        def runner(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, '', 'authentication failed SECRET at private.example')
        task = DiagnosticTask('openai/gpt-5.6-luna', runner=runner)
        task.capture(['unused'])
        self.assertEqual(task.diagnostics['error_category'], 'authentication')
        self.assertEqual(task.diagnostics['exit_status'], 1)
        self.assertNotIn('SECRET', json.dumps(task.diagnostics))
        self.assertNotIn('private.example', json.dumps(task.diagnostics))

    def test_success_and_malformed_envelopes_do_not_modify_transport(self):
        for output, category in ((None, None), ([], None), ({'details': None}, None)):
            envelope = dict(ok=True, output=output)
            def runner(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 0, json.dumps(envelope), '')
            task = DiagnosticTask('openai/gpt-6-luna', runner=runner)
            completed = task.capture(['unused'])
            self.assertEqual(json.loads(completed.stdout), envelope)
            self.assertFalse(task.diagnostics['structured_output_present'])
            self.assertEqual(task.diagnostics['error_category'], category)
        envelope = dict(ok=True, toolName='llm-task', source='plugin', output=dict(
            details=dict(provider='openai', model='gpt-6-luna', json={'synthetic': True})))
        calls = []
        def runner(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(envelope), '')
        task = DiagnosticTask('openai/gpt-6-luna', runner=runner)
        self.assertEqual(task.invoke(prompt='same', input_text='{}', schema={}), {'synthetic': True})
        self.assertTrue(task.diagnostics['structured_output_present'])
        args = json.loads(calls[0][-1])['args']
        self.assertEqual(args['thinking'], 'high')
        self.assertNotIn('timeoutMs', args)
        self.assertNotIn('maxTokens', args)

    def test_timeout_observer_preserves_exception_and_safe_category(self):
        def runner(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, 65, stderr='SECRET')
        task = DiagnosticTask('openai/gpt-5.6-luna', runner=runner)
        with self.assertRaises(subprocess.TimeoutExpired):
            task.capture(['unused'])
        self.assertTrue(task.diagnostics['timeout_indicated'])
        self.assertEqual(task.diagnostics['error_category'], 'subprocess_timeout')
        self.assertNotIn('SECRET', json.dumps(task.diagnostics))


if __name__ == '__main__':
    unittest.main()
