"""Disposable terminal adapter around the production Nutrition Optimizer runtime.

Run with ``python -m nutrition_optimizer.field_lab --help`` from a development
checkout. This module has no live messaging capability.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
import fcntl
from fractions import Fraction
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
from subprocess import run as run_task
import time
from uuid import uuid4

from .application_clock import NutritionApplicationClock, NUTRITION_APPLICATION_TIMEZONE
from .durable_state import DurableMealState
from .fdmealplanner import OfficialNutritionCatalog
from .interaction_observer import observing
from .messaging.bluebubbles import SendMessageResult
from .messaging.meal_workflow import open_production_meal_report_runtime
from .messaging.recommendation_scheduler import compose_scheduler
from .messaging.webhook import IncomingMessage, RecentMessageGuids, deliver_incoming_message
from .recommendation_scheduler import DEFAULT_RECOMMENDATION_DISPATCH_SCHEDULE
from .field_lab_safety import (
    SOURCE_ROOT, CATALOG_TABLES, TARGET_KEYS, GATE_PREFIXES, check_source,
    writable_path, private_json, read_only, online_backup, import_catalog,
    enroll, verify_live, child_environment,
)


def encoded(value):
    if is_dataclass(value):
        return {f.name: encoded(getattr(value, f.name)) for f in fields(value)}
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if isinstance(value, dict):
        return {str(k):encoded(v) for k,v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [encoded(v) for v in value]
    if isinstance(value, Fraction):
        return dict(numerator=str(value.numerator), denominator=str(value.denominator))
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (Decimal, Path)):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return {'type':type(value).__name__}


def source_info():
    digest = hashlib.sha256()
    for p in sorted((SOURCE_ROOT / 'src').rglob('*.py')):
        digest.update(str(p.relative_to(SOURCE_ROOT)).encode())
        digest.update(p.read_bytes())
    versions = {}
    for package in ('pydantic','curl-cffi','openai'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'unavailable'
    try:
        revision = subprocess.check_output(
            ['git','-C',str(SOURCE_ROOT),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        # Exported release archives have content provenance, not a Git checkout.
        # Never invent a revision or borrow one from another repository.
        revision = None
    return dict(revision=revision,source_sha256=digest.hexdigest(),
                source_root=str(SOURCE_ROOT),dependencies=versions)


def local_time(value):
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        # Reject DST gaps and ambiguous local times instead of choosing a fold.
        candidates = [instant.replace(tzinfo=NUTRITION_APPLICATION_TIMEZONE, fold=f) for f in (0,1)]
        if candidates[0].utcoffset() != candidates[1].utcoffset():
            raise ValueError('ambiguous/nonexistent Detroit time; supply an explicit UTC offset')
        instant = candidates[0]
    return instant.astimezone(NUTRITION_APPLICATION_TIMEZONE)


def profile_environment(profile, chat):
    source = profile['environment']
    allowed = set(TARGET_KEYS) | {prefix + '_ENABLED' for prefix in GATE_PREFIXES}
    if set(source) != allowed:
        raise ValueError('profile contains unexpected fields or lacks production settings')
    env = dict(source)
    env['NUTRITION_OPTIMIZER_BLUEBUBBLES_CHAT_GUID'] = chat
    env['NUTRITION_OPTIMIZER_BLUEBUBBLES_SENDER_ADDRESS'] = 'field-lab-user'
    for prefix in GATE_PREFIXES:
        env[prefix + '_CHAT_GUID'] = chat
    executable = profile.get('verification', {}).get('executable')
    if executable:
        env['NUTRITION_OPTIMIZER_OPENCLAW_PATH'] = executable
    from .application import load_production_daily_targets
    load_production_daily_targets(env)
    if any(source[prefix + '_ENABLED'] not in {'true','false'} for prefix in GATE_PREFIXES):
        raise ValueError('profile has invalid gate settings')
    return env


class RecordingSender:
    def __init__(self, chat, clock, timeline, receipts):
        self.chat, self.clock, self.timeline, self.receipts = chat, clock, timeline, receipts

    def send_text(self, chat_guid, message, *, temp_guid=None):
        if chat_guid != self.chat or not chat_guid.startswith('field-lab:'):
            raise ValueError('recording sender accepts only its synthetic run chat')
        token = temp_guid or 'field-lab-temp:' + str(uuid4())
        prior = self.receipts.get(token)
        if prior and prior['message'] != message:
            raise ValueError('delivery token was reused for different text')
        guid = prior['guid'] if prior else 'field-lab-out:' + str(uuid4())
        self.receipts[token] = dict(guid=guid, message=message)
        payload = {'status':200, 'data':{'guid':guid, 'tempGuid':token}}
        self.timeline.append(dict(direction='out', at=self.clock.now().isoformat(), text=message,
                                  guid=guid, temp_guid=token, receipt=payload))
        return SendMessageResult(200, chat_guid, token, payload)


class TaskRunner:
    """Observe an actual llm-task subprocess, or explicitly replay a recording."""
    def __init__(self, profile, run_id, events, replay=None):
        self.profile, self.run_id, self.events = profile, run_id, events
        self.replay = list(replay) if replay is not None else None
        self.calls = 0
        self.verified = False
        self.replay_failure = None

    def __call__(self, command, **kwargs):
        if command[1:4] != ['gateway','call','tools.invoke'] or '--params' not in command:
            raise ValueError('field lab only permits the isolated llm-task RPC')
        command = list(command)
        index = command.index('--params') + 1
        params = json.loads(command[index])
        if params.get('name') != 'llm-task' or set(params) != {'name','sessionKey','args'}:
            raise ValueError('field lab cannot invoke other gateway tools')
        params['sessionKey'] = 'agent:main:field-lab:' + self.run_id
        command[index] = json.dumps(params, separators=(',', ':'))
        event = dict(stage='openclaw', mode='recorded-output-replay' if self.replay is not None else 'live',
                     request=params, started_at=datetime.now(timezone.utc).isoformat())
        self.events.append(event)
        started = time.monotonic()
        try:
            if self.replay is not None:
                if not self.replay:
                    self.replay_failure = 'recording exhausted; no live fallback'
                    raise ValueError(self.replay_failure)
                recorded = self.replay.pop(0)
                # Session namespace may differ; prompt/input/schema/model must match exactly.
                if recorded.get('returncode') != 0 or recorded.get('response',{}).get('ok') is not True:
                    self.replay_failure = 'only successful preserved task envelopes can be replayed exactly'
                    raise ValueError(self.replay_failure)
                if recorded['request']['args'] != params['args']:
                    self.replay_failure = 'recorded prompt/input/schema/model differs; replay refused'
                    raise ValueError(self.replay_failure)
                result = subprocess.CompletedProcess(command, recorded['returncode'], json.dumps(recorded['response']), '')
            else:
                if not self.verified:
                    verify_live(self.profile)
                    self.verified = True
                expected = self.profile['verification']['executable']
                if command[0] != expected:
                    raise ValueError('unexpected OpenClaw executable')
                kwargs['env'] = child_environment()
                result = run_task(command, **kwargs)
            self.calls += 1
            event['returncode'] = result.returncode
            try:
                response = json.loads(result.stdout)
            except (TypeError, json.JSONDecodeError):
                # Don't archive arbitrary CLI stderr/diagnostics which may contain secrets.
                response = {'malformed_stdout':True}
            # Success envelope contains only task output/model metadata, never auth state.
            if response.get('ok') is True:
                event['response'] = response
            else:
                event['response'] = {'ok':False, 'error':{'code':response.get('error',{}).get('code','task_failed')}}
            return result
        except BaseException as error:
            event['error_class'] = type(error).__name__
            raise
        finally:
            event['elapsed_ms'] = round((time.monotonic() - started) * 1000, 2)


class Lab:
    def __init__(self, root):
        check_source()
        self.root = writable_path(root)
        self.manifest_path = writable_path(self.root / 'run.json')
        self.db = writable_path(self.root / 'nutrition.sqlite3')
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest.get('format') != 1 or not self.manifest.get('chat','').startswith('field-lab:'):
            raise ValueError('not a field-lab run')
        self.timeline = self.read('timeline.json')
        self.receipts = self.read('receipts.json')
        self.events = []
        self.clock = NutritionApplicationClock(lambda:local_time(self.manifest['now']))
        self.env = profile_environment(self.manifest['profile'], self.manifest['chat'])
        from .openclaw_semantic import RUNTIME_PROFILE_ENV, RUNTIME_PROFILES
        selected = self.manifest.get('runtime_profile', 'luna-high')
        if selected not in RUNTIME_PROFILES:
            raise ValueError('unknown runtime profile')
        self.env[RUNTIME_PROFILE_ENV] = selected
        self.sender = RecordingSender(self.manifest['chat'], self.clock, self.timeline, self.receipts)

    def read(self, name):
        return json.loads(writable_path(self.root / name).read_text())

    def save(self):
        private_json(self.root / 'timeline.json', self.timeline)
        private_json(self.root / 'receipts.json', self.receipts)
        private_json(self.manifest_path, self.manifest)

    def snapshot(self):
        with read_only(self.db) as con:
            con.row_factory = sqlite3.Row
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            business = {table:[dict(r) for r in con.execute(f'SELECT * FROM "{table}" ORDER BY rowid')]
                        for table in tables if table not in CATALOG_TABLES}
            schema = con.execute('PRAGMA user_version').fetchone()[0]
        with OfficialNutritionCatalog(self.db, read_only=True) as cat:
            state = DurableMealState(cat, clock=self.clock)
            summary = dict(recorded_meal_nutrients=encoded(state.load_recommendation_ledger(self.clock.service_date()).total_consumed_nutrients),
                           actual_nutrients_with_confirmed_shakes=encoded(state.load_actual_daily_nutrients(self.clock.service_date())))
        return dict(schema=schema, business=business, **summary)

    def interaction(self, operation, action, *, replay_trace=None):
        self.events = []
        recording = None
        if replay_trace:
            original = json.loads(Path(replay_trace).read_text())
            recording = [event for event in original['events'] if event['stage']=='openclaw']
        runner = TaskRunner(self.manifest['profile'], self.manifest['run_id'], self.events, replay=recording)
        trace_id = str(uuid4())
        trace = dict(format=1, trace_id=trace_id, operation=operation,
                     mode='recorded-output-replay' if recording is not None else 'live', source=source_info(),
                     now=self.manifest['now'], effective_environment=self.env,
                     seed=self.manifest['seed'], before=self.snapshot(), events=self.events)
        outbound_start = len(self.timeline)
        result = None
        try:
            if recording is None:
                verify_live(self.manifest['profile'])
                runner.verified = True
            with observing(lambda stage,value:self.events.append(dict(stage=stage, value=encoded(value)))):
                result = action(runner)
            trace['result'] = encoded(result)
            if runner.replay_failure:
                raise ValueError(runner.replay_failure)
            if runner.replay:
                raise ValueError('unused recorded calls; replay diverged')
        except BaseException as error:
            trace['error_class'] = type(error).__name__
            raise
        finally:
            trace['after'] = self.snapshot()
            trace['outgoing'] = [event for event in self.timeline[outbound_start:] if event['direction']=='out']
            trace['task_calls'] = runner.calls
            trace['model_calls'] = runner.calls if recording is None else 0
            path = self.root / 'traces' / (trace_id + '.json')
            private_json(path, trace)
            self.manifest['latest_trace'] = str(path.relative_to(self.root))
            self.save()
            for event in trace['outgoing']:
                print('Application: ' + event['text'])
            print(f'Trace: {path}\nIntake rows: {len(trace["before"]["business"]["accepted_intake_entries"])} -> {len(trace["after"]["business"]["accepted_intake_entries"])}; live model calls: {trace["model_calls"]}; mode: {trace["mode"]}')
        return result

    def tick(self, replay_trace=None):
        def act(runner):
            with OfficialNutritionCatalog(self.db) as catalog:
                return compose_scheduler(catalog, self.sender, environ=self.env, clock=self.clock,
                                         task_runner=runner).run_once()
        return self.interaction(dict(kind='scheduler'), act, replay_trace=replay_trace)

    def send(self, text, guid=None, reply_to=None, *, sent_at=None, source_order=None, replay_trace=None):
        self.manifest['now'] = (self.clock.now() + timedelta(seconds=1)).isoformat()
        message = IncomingMessage(guid or 'field-lab-in:' + str(uuid4()), text, 'field-lab-user',
                                  self.manifest['chat'], False, sent_at=local_time(sent_at) if sent_at else self.clock.now(),
                                  reply_to_guid=reply_to, source_order=source_order if source_order is not None else len(self.timeline)+1)
        self.timeline.append(dict(direction='in', at=self.manifest['now'], text=text, guid=message.message_guid,
                                  message=encoded(message)))
        def act(runner):
            runtime = open_production_meal_report_runtime(self.sender, environ=self.env, catalog_path=self.db,
                                                         clock=self.clock, task_runner=runner)
            try:
                # A short-lived process has a fresh cache. Durable GUID replay remains real.
                return deliver_incoming_message(message, runtime.handler, RecentMessageGuids())
            finally:
                runtime.close()
        return self.interaction(dict(kind='message', message=encoded(message)), act, replay_trace=replay_trace)

    def checkpoint(self, name):
        name = checkpoint_name(name)
        folder = writable_path(self.root / 'checkpoints' / name)
        folder.mkdir(mode=0o700)
        online_backup(self.db, folder / 'nutrition.sqlite3')
        private_json(folder / 'state.json', dict(now=self.manifest['now'], timeline=self.timeline,
                                               receipts=self.receipts, latest_trace=self.manifest.get('latest_trace')))
        print('Checkpoint: ' + str(folder))

    def restore(self, name):
        folder = writable_path(self.root / 'checkpoints' / checkpoint_name(name))
        state = json.loads(writable_path(folder / 'state.json').read_text())
        temporary = writable_path(self.root / 'restore.sqlite3')
        online_backup(folder / 'nutrition.sqlite3', temporary)
        with read_only(temporary) as con:
            if con.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or con.execute('PRAGMA foreign_key_check').fetchall():
                temporary.unlink()
                raise ValueError('invalid checkpoint')
        # All lab operations hold the same exclusive lock; no application connection survives a turn.
        for suffix in ('-wal','-shm','-journal'):
            sidecar = writable_path(str(self.db) + suffix)
            if sidecar.exists():
                sidecar.unlink()
        temporary.replace(self.db)
        self.manifest.update(now=state['now'], latest_trace=state['latest_trace'])
        self.timeline, self.receipts = state['timeline'], state['receipts']
        self.sender.timeline, self.sender.receipts = self.timeline, self.receipts
        self.save()
        print('Restored ' + name + '; next interaction loads current development code.')


def state_summary(snapshot):
    """Diagnostic labels describe evidence, never supply missing intake."""
    rows = snapshot['business']
    reports = {row['plan_id'] for row in rows['meal_report_applications']}
    drafts = {row['plan_id'] for row in rows['meal_report_drafts'] if row['status'] in {'draft','awaiting_clarification'}}
    proposals = {row['plan_id'] for row in rows['meal_report_proposals'] if row['status']=='awaiting_confirmation'}
    plans = []
    for plan in rows['meal_plans']:
        identifier=plan['plan_id']
        status=('reported' if identifier in reports else 'awaiting_confirmation' if identifier in proposals
                else 'clarification_pending' if identifier in drafts else 'unreported')
        plans.append(dict(plan_id=identifier, date=plan['service_date'], meal=plan['meal_slot'],
                          lifecycle=plan['status'], report_status=status,
                          items=[item for item in rows['meal_plan_items'] if item['plan_id']==identifier]))
    return dict(schema=snapshot['schema'], meals=plans,
        intake_rows=len(rows['accepted_intake_entries']),
        recorded_meal_nutrients=snapshot['recorded_meal_nutrients'],
        actual_nutrients_with_confirmed_shakes=snapshot['actual_nutrients_with_confirmed_shakes'],
        drafts=[dict(draft_id=row['draft_id'],status=row['status'],revision=row['revision']) for row in rows['meal_report_drafts']],
        questions=rows['meal_report_draft_clarifications'],
        proposals=[dict(status=row['status'],delivery_state=row['delivery_state'],confirmation_text=row['confirmation_text'])
                   for row in rows['meal_report_proposals']],
        dispatches=[dict(plan_id=row['plan_id'],status=row['status']) for row in rows['scheduled_recommendation_dispatches']],
        confirmation_decisions=rows['meal_report_confirmation_decisions'], shakes=rows['shake_intake'],
        daily_summaries=rows.get('daily_summary_dispatches', []),
        dinner_shake_followups=rows.get('dinner_shake_followups', []))


def checkpoint_name(name):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
        raise ValueError('checkpoint name must use letters, digits, underscores or hyphens')
    return name


@contextmanager
def locked(root):
    root = writable_path(root)
    path = writable_path(root / '.lock')
    with path.open('a') as stream:
        os.chmod(path, 0o600)
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def start(root, source, profile_path, at, runtime_profile="luna-high"):
    check_source()
    root = writable_path(root)
    profile = json.loads(Path(profile_path).read_text())
    run_id = str(uuid4())
    chat = 'field-lab:' + run_id
    profile_environment(profile, chat)
    instant = local_time(at)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ('traces','checkpoints'):
        (root / name).mkdir(mode=0o700)
    seed = import_catalog(source, root / 'nutrition.sqlite3')
    manifest = dict(format=1, runtime_profile=runtime_profile, run_id=run_id, chat=chat, now=instant.isoformat(), profile=profile,
                    seed=seed, source=source_info(), created_at=datetime.now(timezone.utc).isoformat())
    private_json(root / 'run.json', manifest)
    private_json(root / 'timeline.json', [])
    private_json(root / 'receipts.json', {})
    with locked(root):
        lab = Lab(root)
        with OfficialNutritionCatalog(lab.db, read_only=True) as catalog:
            for meal in (1,2,3):
                coverage = catalog.meal_coverage(instant.date(), meal)
                print(f'{instant.date()} FD meal {meal}: {coverage.state}')
        lab.checkpoint('start')
    print('Run: ' + str(root))


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('enroll', help='read production flags and verify the running gateway; no inference')
    p.add_argument('--output', required=True, type=Path)
    p = sub.add_parser('start')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--profile', type=Path, required=True)
    from .openclaw_semantic import RUNTIME_PROFILES
    p.add_argument('--runtime-profile', choices=tuple(RUNTIME_PROFILES), default='luna-high')
    p.add_argument('--at', required=True, help='Detroit ISO datetime, or datetime with explicit offset')
    for name in ('history','inspect','scheduler','advance','send','redeliver','checkpoint','restore','status'):
        p = sub.add_parser(name)
        p.add_argument('--run', type=Path, required=True)
        if name in ('inspect','status'):
            p.add_argument('--full', action='store_true', help='include the complete private evidence')
        if name in ('scheduler','advance','send','redeliver'):
            p.add_argument('--replay-trace', type=Path, help='offline recorded-output replay, never new inference')
        if name == 'advance':
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument('--to')
            group.add_argument('--meal', choices=('breakfast','lunch','dinner','brunch'))
        if name == 'send':
            p.add_argument('text', nargs='?', help='verbatim text; if omitted, read one terminal line')
            p.add_argument('--guid')
            p.add_argument('--reply-to')
            p.add_argument('--sent-at')
        if name == 'redeliver':
            p.add_argument('--guid', required=True)
        if name in ('checkpoint','restore'):
            p.add_argument('name')
    args = parser.parse_args(argv)
    try:
        check_source()
        if args.command == 'enroll':
            profile = enroll()
            target = writable_path(args.output)
            if target.exists():
                raise ValueError('profile exists; choose a new output path to reenroll')
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            private_json(target, profile)
            print('Verified, credential-free profile: ' + str(target))
        elif args.command == 'start':
            start(args.run,args.catalog,args.profile,args.at,args.runtime_profile)
        else:
            with locked(args.run):
                lab = Lab(args.run)
                if args.command == 'history':
                    for event in lab.timeline:
                        print(f'{event["at"]} {"You" if event["direction"]=="in" else "Application"}: {event["text"]}\n  GUID: {event["guid"]}')
                elif args.command == 'inspect':
                    path = lab.manifest.get('latest_trace')
                    trace = lab.read(path) if path else None
                    value = trace if args.full and trace else (dict(operation=trace['operation'], mode=trace['mode'],
                        model_calls=trace['model_calls'], trace=path, state=state_summary(trace['after'])) if trace else state_summary(lab.snapshot()))
                    print(json.dumps(value, indent=2, ensure_ascii=False))
                elif args.command == 'status':
                    print(json.dumps(dict(now=lab.manifest['now'], run_id=lab.manifest['run_id'],
                        latest_trace=lab.manifest.get('latest_trace'), **(lab.snapshot() if args.full else state_summary(lab.snapshot()))), indent=2, ensure_ascii=False))
                elif args.command == 'send':
                    text = args.text if args.text is not None else input('You: ')
                    lab.send(text,args.guid,args.reply_to,sent_at=args.sent_at,replay_trace=args.replay_trace)
                elif args.command == 'redeliver':
                    event = next((e for e in lab.timeline if e['direction']=='in' and e['guid']==args.guid), None)
                    if event is None:
                        raise ValueError('inbound GUID not found in this timeline')
                    message = event['message']
                    lab.send(message['text'],message['message_guid'],message['reply_to_guid'],
                             sent_at=message['sent_at'],source_order=message['source_order'],replay_trace=args.replay_trace)
                elif args.command == 'scheduler':
                    lab.tick(args.replay_trace)
                elif args.command == 'advance':
                    if args.to:
                        instant = local_time(args.to)
                    else:
                        opportunities = DEFAULT_RECOMMENDATION_DISPATCH_SCHEDULE.opportunities_for(lab.clock.service_date())
                        opportunity = next((o for o in opportunities if o.meal_slot==args.meal), None)
                        if opportunity is None:
                            raise ValueError('that meal slot is not scheduled on this date')
                        instant = datetime.combine(lab.clock.service_date(),opportunity.activation_time,NUTRITION_APPLICATION_TIMEZONE)
                    if instant < lab.clock.now():
                        raise ValueError('time cannot move backwards; restore a checkpoint')
                    lab.manifest['now'] = instant.isoformat()
                    lab.tick(args.replay_trace)
                elif args.command == 'checkpoint':
                    lab.checkpoint(args.name)
                elif args.command == 'restore':
                    lab.restore(args.name)
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as error:
        # Exception messages are from our guards/application boundaries. Raw CLI errors are never printed.
        print(f'Field lab stopped: {type(error).__name__}: {error}', file=__import__('sys').stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
