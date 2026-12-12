"""Containment and application integration; only inference is controlled offline."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nutrition_optimizer import field_lab as lab
from nutrition_optimizer import field_lab_safety as safety
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.interaction_observer import observing, observe
from nutrition_optimizer.messaging.bluebubbles import BlueBubblesClient
from tests import test_meal_report_world as world_fixture
DAY = world_fixture.DAY
from tests.test_semantic_continuity import decision, reference, quantity


def profile(executable='/offline-tests/openclaw-unconfigured'):
    targets = ('3200','125','450','100','38')
    return dict(format=1, environment={
        **dict(zip(safety.TARGET_KEYS,targets)),
        **{prefix + '_ENABLED':'true' for prefix in safety.GATE_PREFIXES}},
        verification={'executable':executable})


class FieldLabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fixture = world_fixture.MealReportWorldTests('test_active_plan_current_menu_and_personal_authority_are_distinct')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.source = self.fixture.catalog.path
        self.profile_path = self.root / 'profile.json'
        # Keep the real startup executable check without depending on host OpenClaw.
        # All semantic calls below are intercepted; accidental execution fails closed.
        self.executable=self.root/'offline-openclaw'
        self.executable.write_text('#!/bin/sh\nexit 97\n')
        self.executable.chmod(0o700)
        safety.private_json(self.profile_path, profile(str(self.executable)))
        self.run = self.root / 'run'
        self.output = io.StringIO()
        self.addCleanup(patch.stopall)
        patch.object(BlueBubblesClient,'__init__',side_effect=AssertionError('live messaging constructed')).start()
        patch.object(lab,'verify_live').start()
        self.processes = []
        self.semantic_mode = 'complete'
        self.process = patch.object(lab,'run_task',side_effect=self.infer).start()
        with redirect_stdout(self.output):
            lab.start(self.run,self.source,self.profile_path,f'{DAY}T07:29:00')
        self.subject = lab.Lab(self.run)

    def infer(self, command, **kwargs):
        self.assertEqual(command[0],str(self.executable))
        params = json.loads(command[-1]); args = params['args']
        self.processes.append((params,kwargs))
        self.assertTrue(params['sessionKey'].startswith('agent:main:field-lab:'))
        self.assertNotIn('NUTRITION_OPTIMIZER_BLUEBUBBLES_PASSWORD',kwargs['env'])
        data = json.loads(args['input'])
        if 'natural_descriptor' in args['schema'].get('properties',{}):
            result = dict(natural_descriptor=None,confidence='high',presentation_practicality='unclear')
        else:
            world = data['conversation_world']
            context = world['contexts'][0]
            refs = []
            for item in context['active_recommendation']:
                candidate = next(c for c in context['candidates'] if c['food_id']==item['food_id'])
                refs.append(reference(context,[candidate['name']],planned=item['plan_item_id'],
                    wording=candidate['name'],q=quantity('as_recommended',None,None,'as recommended')))
            result = decision(context,refs,scope=self.semantic_mode)
        envelope = dict(ok=True,toolName='llm-task',source='plugin',
                        output={'details':{'json':result,'provider':'openai','model':args['model'].split('/')[-1]}})
        return subprocess.CompletedProcess(command,0,json.dumps(envelope),'secret diagnostics never recorded')

    def tick(self, at='07:30:00'):
        self.subject.manifest['now']=f'{DAY}T{at}-04:00'
        with redirect_stdout(self.output):
            self.subject.tick()

    def send(self, text='I ate the recommended breakfast.', guid='test-in'):
        with redirect_stdout(self.output):
            self.subject.send(text,guid)

    def trace(self):
        return self.subject.read(self.subject.manifest['latest_trace'])

    def test_offline_fixture_uses_only_its_disposable_executable(self):
        self.assertTrue(self.executable.is_relative_to(self.root))
        self.tick()
        self.send()
        self.assertTrue(self.processes)
        self.assertEqual(self.subject.env['NUTRITION_OPTIMIZER_OPENCLAW_PATH'],str(self.executable))

    def test_archive_provenance_keeps_content_hash_without_inventing_revision(self):
        with patch.object(lab.subprocess,'check_output',side_effect=subprocess.CalledProcessError(128,['git'])):
            result=lab.source_info()
        self.assertIsNone(result['revision'])
        self.assertRegex(result['source_sha256'],r'^[0-9a-f]{64}$')
        self.assertEqual(result['source_root'],str(lab.SOURCE_ROOT))

    def test_seed_preserves_exact_authority_and_excludes_business_rows(self):
        before = self.source.read_bytes()
        with safety.read_only(self.source) as src, safety.read_only(self.subject.db) as dest:
            for table in safety.CATALOG_TABLES:
                self.assertEqual(src.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall(),
                                 dest.execute(f'SELECT * FROM "{table}" ORDER BY rowid').fetchall())
            self.assertEqual(dest.execute('SELECT count(*) FROM accepted_intake_entries').fetchone()[0],0)
        with OfficialNutritionCatalog(self.subject.db,read_only=True) as catalog:
            selection = catalog.select_current_meal(DAY,1)
            self.assertEqual(selection.generation,self.fixture.catalog.select_current_meal(DAY,1).generation)
        self.assertEqual(self.source.read_bytes(),before)
        self.assertEqual(self.subject.db.stat().st_mode & 0o777,0o600)
        self.assertEqual(self.run.stat().st_mode & 0o777,0o700)

    def test_protected_paths_aliases_and_source_are_rejected_before_writes(self):
        with patch.object(safety,'PROTECTED',(self.root / 'protected',)):
            protected=self.root/'protected';protected.mkdir();original=protected/'db';original.write_text('untouched')
            alias=self.root/'alias';alias.symlink_to(protected,target_is_directory=True)
            hard=self.root/'hard';os.link(original,hard)
            for path in (original,alias/'db',hard,protected/'new'):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    safety.writable_path(path)
            self.assertEqual(original.read_text(),'untouched')
        with patch.object(safety,'SOURCE_ROOT',safety.PRODUCTION), self.assertRaises(ValueError):
            safety.check_source()
        self.assertEqual(lab.SOURCE_ROOT,Path(__file__).resolve().parents[1])

    def test_recording_sender_receipts_tokens_and_identity(self):
        timeline=[];receipts={};clock=NutritionApplicationClock(lambda:datetime(2026,10,23,11,30,tzinfo=timezone.utc))
        sender=lab.RecordingSender('field-lab:test',clock,timeline,receipts)
        first=sender.send_text('field-lab:test','hello',temp_guid='owned-token')
        second=sender.send_text('field-lab:test','hello',temp_guid='owned-token')
        self.assertEqual(first.payload,second.payload)
        self.assertEqual(first.temp_guid,'owned-token')
        self.assertTrue(first.payload['data']['guid'].startswith('field-lab-out:'))
        with self.assertRaises(ValueError):sender.send_text('production-chat','hello')
        with self.assertRaises(ValueError):sender.send_text('field-lab:test','changed',temp_guid='owned-token')
        self.assertEqual(timeline[0]['at'],clock.now().isoformat())

    def test_real_composition_confirmation_commit_clock_guid_and_restore(self):
        self.tick()
        scheduled=self.subject.snapshot()['business']['scheduled_recommendation_dispatches'][0]
        self.assertEqual(scheduled['status'],'delivered')
        self.assertEqual(datetime.fromisoformat(scheduled['created_at']),self.subject.clock.now())
        self.assertEqual(datetime.fromisoformat(scheduled['delivery_started_at']),self.subject.clock.now())
        self.assertEqual(datetime.fromisoformat(scheduled['delivered_at']),self.subject.clock.now())
        with redirect_stdout(self.output):self.subject.checkpoint('before-report')
        self.send()
        trace=self.trace();state=trace['after']['business']
        self.assertFalse(state['accepted_intake_entries'])
        self.assertEqual(state['meal_report_proposals'][0]['status'],'awaiting_confirmation')
        self.assertEqual(state['meal_report_proposals'][0]['delivery_state'],'sent')
        self.assertEqual([e['stage'] for e in trace['events']],['openclaw','validation','conversation'])
        self.assertEqual(trace['events'][0]['request']['args']['model'],'openai/gpt-6-luna')
        self.assertEqual(trace['events'][0]['request']['args']['thinking'],'high')
        self.assertNotIn('secret diagnostics',json.dumps(trace))
        original_trace=self.run/self.subject.manifest['latest_trace']
        self.send('yes','approve')
        state=self.subject.snapshot()['business']
        self.assertTrue(state['accepted_intake_entries'])
        self.assertTrue(all(datetime.fromisoformat(row['recorded_at'])==self.subject.clock.now() for row in state['accepted_intake_entries']))
        self.assertEqual(self.trace()['model_calls'],0)
        self.assertEqual(state['shake_intake'][0]['status'],'pending')
        self.assertEqual(datetime.fromisoformat(state['shake_intake'][0]['reminder_claimed_at']),self.subject.clock.now())
        self.assertEqual(datetime.fromisoformat(state['shake_intake'][0]['reminder_delivered_at']),self.subject.clock.now())
        count=len(self.processes)
        self.send('yes','approve')
        self.assertEqual(len(self.processes),count)
        self.assertEqual(self.subject.snapshot()['business']['accepted_intake_entries'],state['accepted_intake_entries'])
        with redirect_stdout(self.output):self.subject.restore('before-report')
        self.assertFalse(self.subject.snapshot()['business']['accepted_intake_entries'])
        self.assertFalse(self.subject.snapshot()['business']['meal_report_proposals'])
        # Same saved pre-turn state and text runs inference again, rather than hitting GUID replay.
        self.send()
        self.assertEqual(len(self.processes),count+1)
        with redirect_stdout(self.output):self.subject.restore('before-report')
        count=len(self.processes)
        with redirect_stdout(self.output):self.subject.send('I ate the recommended breakfast.','test-in',replay_trace=original_trace)
        self.assertEqual(len(self.processes),count)
        self.assertEqual(self.trace()['mode'],'recorded-output-replay')
        self.assertEqual(self.trace()['events'][0]['mode'],'recorded-output-replay')
        with redirect_stdout(self.output):self.subject.restore('before-report')
        with redirect_stdout(self.output), self.assertRaises(ValueError):
            self.subject.send('different input','new-id',replay_trace=original_trace)

    def test_partial_report_and_expired_confirmation_do_not_commit(self):
        self.tick();self.semantic_mode='partial';self.send()
        self.assertTrue(self.subject.snapshot()['business']['meal_report_drafts'])
        self.assertFalse(self.subject.snapshot()['business']['meal_report_proposals'])
        with redirect_stdout(self.output):self.subject.restore('start')
        self.tick();self.semantic_mode='complete';self.send(guid='complete')
        self.subject.manifest['now']=(self.subject.clock.now()+timedelta(days=1)).isoformat()
        self.send('yes','next-day-yes')
        self.assertFalse(self.subject.snapshot()['business']['accepted_intake_entries'])
        self.assertNotEqual(self.subject.snapshot()['business']['meal_report_proposals'][0]['status'],'committed')

    def test_observer_failure_does_not_change_application_result(self):
        self.tick()
        real = lab.encoded
        def fail(value):
            if type(value).__name__=='ValidatedMealReport':raise RuntimeError('observer failure')
            return real(value)
        with patch.object(lab,'encoded',side_effect=fail):self.send()
        self.assertEqual(self.subject.snapshot()['business']['meal_report_proposals'][0]['status'],'awaiting_confirmation')
        self.assertFalse(self.subject.snapshot()['business']['accepted_intake_entries'])
        observe('no active observer',object())

    def test_blocked_live_verification_prevents_application_mutation(self):
        before=self.subject.snapshot()
        with patch.object(lab,'verify_live',side_effect=ValueError('changed gateway')), redirect_stdout(self.output):
            with self.assertRaisesRegex(ValueError,'changed gateway'):
                self.subject.send('I ate breakfast.','blocked')
        self.assertEqual(self.subject.snapshot(),before)
        self.assertFalse(self.processes)
        self.assertFalse(self.trace()['outgoing'])
        self.assertEqual(self.trace()['error_class'],'ValueError')

    def test_enrollment_keeps_only_nonsecret_effective_settings(self):
        package=self.root/'openclaw'/'dist';(package/'extensions/llm-task').mkdir(parents=True)
        entry=package/'index.js';entry.write_text('gateway code')
        plugin=package/'extensions/llm-task/index.js'
        plugin.write_text('api.runtime.llm.complete( mode: "isolated-agent-runtime" Do not call tools.')
        cli=self.root/'cli';cli.write_text(str(entry))
        config=self.root/'config.json';config.write_text(json.dumps({'plugins':{'entries':{'llm-task':{'enabled':True}}},'gateway':{'auth':{'token':'secret-token'}}}))
        env={**profile()['environment'],'NUTRITION_OPTIMIZER_BLUEBUBBLES_CHAT_GUID':'private-chat',
            'NUTRITION_OPTIMIZER_BLUEBUBBLES_PASSWORD':'private-password','NUTRITION_OPTIMIZER_OPENCLAW_PATH':str(cli),
            **{prefix+'_CHAT_GUID':'private-chat' for prefix in safety.GATE_PREFIXES}}
        health={'ok':True,'channels':{},'plugins':{'loaded':['llm-task'],'errors':[]}}
        def process(pid):
            if pid==10:return env,['python','nutrition_optimizer.messaging.webhook'],safety.PRODUCTION.resolve()
            return {'OPENCLAW_CONFIG_PATH':str(config)},['node',str(entry),'gateway'],self.root
        # The process-path fingerprint uses the current test process only; no real service is read.
        with patch.object(safety,'_service_pid',side_effect=[10,os.getpid()]), \
             patch.object(safety,'_process',side_effect=process), \
             patch.object(safety.subprocess,'check_output',side_effect=[json.dumps(health),'b32e005b3236eea22f67bdfc2e2365939c4fefe6']):
            result=safety.enroll()
        text=json.dumps(result)
        self.assertNotIn('private-chat',text);self.assertNotIn('private-password',text);self.assertNotIn('secret-token',text)
        self.assertEqual(result['environment'],profile()['environment'])
        safety.verify_live(result)
        plugin.write_text('changed package')
        with self.assertRaisesRegex(ValueError,'changed'):
            safety.verify_live(result)

    def test_populated_source_application_state_is_not_imported(self):
        from tests.catalog_plan_fixture import pin_fixture_plan
        self.fixture.state.save_meal_plan(pin_fixture_plan(self.fixture.state,self.fixture.active_plan()))
        destination=self.root/'populated-seed.sqlite3'
        safety.import_catalog(self.source,destination)
        with safety.read_only(destination) as con:
            self.assertEqual(con.execute('SELECT count(*) FROM meal_plans').fetchone()[0],0)
            self.assertEqual(con.execute('SELECT count(*) FROM meal_report_message_events').fetchone()[0],0)

    def test_replay_gate_and_clock_defaults(self):
        runner=lab.TaskRunner({},'test',[],replay=[])
        with self.assertRaises(ValueError):runner(['/bin/echo','message','send'])
        with self.assertRaises(ValueError):lab.local_time('2026-11-01T01:30:00')
        self.assertEqual(lab.local_time('2026-11-01T01:30:00-05:00').utcoffset(),timedelta(hours=-5))
        with OfficialNutritionCatalog(self.subject.db) as catalog:
            self.assertAlmostEqual(DurableMealState(catalog)._now().timestamp(),datetime.now(timezone.utc).timestamp(),delta=2)
        env=profile()['environment'];env['SECRET']='bad'
        with self.assertRaises(ValueError):lab.profile_environment({'environment':env},'field-lab:test')

    def test_unbound_request_in_real_composition_keeps_existing_recommendation(self):
        from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter
        from nutrition_optimizer.meal_user_request import NoActiveMealRequestProcessor
        from tests.test_semantic_continuation import turn
        self.tick()
        with patch.object(OpenClawWholeMessageReportInterpreter,'interpret_continuation',return_value=turn('legacy_request')), \
             patch.object(NoActiveMealRequestProcessor,'process',return_value=None) as processor:
            self.send('Change that recommendation','unbound-composed')
        processor.assert_called_once()
        trace=self.trace()
        self.assertIn('breakfast',trace['outgoing'][-1]['text'])
        self.assertNotIn("don't have an active meal plan",trace['outgoing'][-1]['text'])
        for table in ['accepted_intake_entries','meal_plans','meal_report_drafts','meal_report_proposals']:
            self.assertEqual(trace['before']['business'][table],trace['after']['business'][table])

    def test_valid_new_meal_request_still_uses_context_free_processor(self):
        from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter
        from nutrition_optimizer.meal_user_request import NoActiveMealRequestProcessor, NoActiveMealRequestResult
        from nutrition_optimizer.messaging.meal_workflow import ActiveMealPlanContextResolver
        from tests.test_semantic_continuation import turn
        self.tick()
        reply='Which upcoming meal would you like?'
        with patch.object(OpenClawWholeMessageReportInterpreter,'interpret_continuation',return_value=turn('legacy_request')), \
             patch.object(NoActiveMealRequestProcessor,'process',return_value=NoActiveMealRequestResult('reply',reply)), \
             patch.object(ActiveMealPlanContextResolver,'resolve',side_effect=AssertionError('new request rebound to active meal')):
            self.send('Recommend another meal','new-meal-composed')
        self.assertEqual(self.trace()['outgoing'][-1]['text'],reply)
        self.assertFalse(self.trace()['after']['business']['accepted_intake_entries'])


if __name__=='__main__':unittest.main()
