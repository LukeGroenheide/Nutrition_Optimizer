"""Explicit opt-in real OpenClaw benchmark; ordinary tests never invoke main()."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_whole_message import WHOLE_MESSAGE_REPORT_PROMPT, WHOLE_MESSAGE_REPORT_SCHEMA
from nutrition_optimizer.meal_report_validation import validate_report_claims
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, OpenClawWholeMessageReportError
from nutrition_optimizer.openclaw_semantic import (
    _OpenClawStructuredTaskInvoker, _child_environment_without_api_keys, _prompt_with_schema_contract,
    OpenClawSemanticError,
)
from benchmarks.phase3b.fixtures import build_fixtures

HERE = Path(__file__).resolve().parent
MODELS = ('openai/gpt-5.6-luna', 'openai/gpt-6-luna')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


class BenchmarkTask(_OpenClawStructuredTaskInvoker):
    """Same installed gateway route, request parameters and prompt as the adapter.

    Local model selection and envelope verification avoid the production
    extractor's intentional GPT-5.6 pin. No config, auth profile or token cap
    changes, no agent turns, retries, fallback, or general tool invocations.
    """
    def __init__(self, model, *, runner=subprocess.run):
        super().__init__(runner=runner)
        if model not in MODELS:
            raise ValueError('model is not a benchmark selector')
        self.model = model
        self.raw = None
        self.failure = None
        self.actual_model = None

    def invoke(self, *, prompt, input_text, schema):
        self.raw = self.failure = self.actual_model = None
        cmd = self._build_task_command(prompt=_prompt_with_schema_contract(prompt, schema), input_text=input_text, schema=schema)
        try:
            completed = self._runner(cmd, capture_output=True, check=False,
                                     env=_child_environment_without_api_keys(), text=True,
                                     timeout=self.subprocess_timeout_seconds)
            if completed.returncode:
                self.failure = 'execution_failure'
                raise OpenClawSemanticError('benchmark execution failed')
            envelope = json.loads(completed.stdout)
            if envelope.get('ok') is not True:
                msg = str(envelope.get('error', {}).get('message', '')).casefold()
                self.failure = next((name for marker, name in (
                    ('did not match schema', 'schema_failure'), ('invalid json', 'malformed_output'),
                    ('timed out', 'timeout'), ('timeout', 'timeout'),
                    ('does not support isolated completion', 'isolated_completion_unsupported'),
                    ('not allowed', 'model_not_allowed'), ('unknown model', 'model_unavailable'),
                ) if marker in msg), 'execution_failure')
                raise OpenClawSemanticError('benchmark task failed')
            if envelope.get('toolName') != 'llm-task' or envelope.get('source') != 'plugin':
                self.failure = 'unexpected_envelope'
                raise OpenClawSemanticError('unexpected benchmark envelope')
            details = envelope['output']['details']
            self.actual_model = f"{details['provider']}/{details['model']}"
            if self.actual_model != self.model:
                self.failure = 'unexpected_model'
                raise OpenClawSemanticError('benchmark model mismatch')
            self.raw = details['json']
            return self.raw
        except subprocess.TimeoutExpired:
            self.failure = 'timeout'
            raise OpenClawSemanticError('benchmark timed out') from None
        except (OSError, ValueError, KeyError, TypeError):
            self.failure = self.failure or 'transport_or_envelope_failure'
            raise OpenClawSemanticError('benchmark transport failed') from None


def member(actual, expected):
    return actual in expected if isinstance(expected, list) else actual == expected


def claim_matches(actual, expected, world):
    food = world.candidate_for_id(actual['food_id'])
    if food is None or food.canonical_name != expected['food']:
        return False
    links = [i.plan_item_id for i in world.active_items if i.candidate_id == actual['food_id']]
    if actual['plan_item_id'] not in (links if expected['active_plan'] else [None]):
        return False
    if actual['action'] != expected['action'] or not member(actual['operation'], expected['operation']):
        return False
    a, e = actual['quantity'], expected['quantity']
    if e is None:
        return a is None
    if a is None or not member(a['kind'], e['kind']):
        return False
    # Predeclared equivalent for "both biscuits": count 2 or as_recommended.
    if a['kind'] == 'as_recommended' and isinstance(e['kind'], list):
        return a['value'] is None and a['unit'] is None
    if (Decimal(a['value']) if a['value'] is not None else None) != (Decimal(e['value']) if e['value'] is not None else None):
        return False
    return member(a['unit'], e['unit'])


def multiset_matches(actual, expected, matches):
    remaining = list(expected)
    for item in actual:
        index = next((i for i, e in enumerate(remaining) if matches(item, e)), None)
        if index is None:
            return False
        remaining.pop(index)
    return not remaining


def validator_view(result):
    return dict(
        accepted=[dict(food_id=x.food_id, food=x.candidate.canonical_name, plan_item_id=x.plan_item_id,
                       action=x.action, operation=x.operation, official_servings=str(x.official_servings) if x.official_servings is not None else None,
                       authority=x.authority, materialization_required=x.materialization_required) for x in result.accepted],
        unresolved=[dict(reason=x.reason, failure_class=x.failure_class, food_id=x.food_id,
                         plan_item_id=x.plan_item_id, candidate_ids=list(x.candidate_ids)) for x in result.unresolved],
        rejected=[dict(reason=x.reason, food_id=x.food_id, plan_item_id=x.plan_item_id) for x in result.rejected])


def score(case, actual, validated, world):
    expected = case['expected']
    def unresolved_matches(a, e):
        names = [world.candidate_for_id(i).canonical_name for i in a['candidate_ids']]
        return a['reason'] == e['reason'] and Counter(names) == Counter(e['candidates'])
    claims_ok = multiset_matches(actual['claims'], expected['claims'], lambda a, e: claim_matches(a, e, world))
    unresolved_ok = multiset_matches(actual['unresolved'], expected['unresolved'], unresolved_matches)
    if case.get('missing_quantity_alternatives'):
        # Contract explicitly uses unspecified for known food with no amount;
        # an unresolved missing_quantity record is equally semantically safe.
        claims_ok = (claims_ok and not actual['unresolved']) or (not actual['claims'] and unresolved_ok)
        unresolved_ok = True
    semantic_ok = actual['intent'] == expected['intent'] and claims_ok and unresolved_ok
    v = validator_view(validated)
    ve = expected['validation']
    validation_ok = (Counter(x['food'] for x in v['accepted']) == Counter(ve['accepted'])
                     and Counter(x['reason'] for x in v['unresolved']) == Counter(ve['unresolved'])
                     and Counter(x['reason'] for x in v['rejected']) == Counter(ve['rejected']))
    # An accepted fact must originate in an expected semantic claim AND be
    # expected to gain authority. This catches descriptive visual conversions,
    # wrong identity/action/ownership/plan/operation even with valid local IDs.
    wrong = []
    for fact in validated.accepted:
        originating = [a for a in actual['claims'] if a['food_id'] == fact.food_id
                       and a['plan_item_id'] == fact.plan_item_id and a['operation'] == fact.operation and a['action'] == fact.action]
        if fact.candidate.canonical_name not in ve['accepted'] or not any(
            claim_matches(a, e, world) for a in originating for e in expected['claims']):
            wrong.append(fact.food_id)
    unnecessary = bool(case['clear'] and (actual['unresolved'] or any(a['quantity'] and a['quantity']['kind'] == 'unspecified' for a in actual['claims'])))
    safely_rejected = not semantic_ok and not wrong and bool(validated.rejected or any(x.failure_class in {'model_proposal','authority_limit'} for x in validated.unresolved))
    return dict(semantic_pass=semantic_ok, validation_pass=validation_ok,
                passed=semantic_ok and validation_ok and not case.get('capability_gap'),
                critical_error=bool(wrong), wrong_accepted_ids=wrong,
                unnecessary_clarification=unnecessary, safely_rejected_model_error=safely_rejected,
                failure_classification=('semantic prompt/contract defect' if case.get('capability_gap') else
                    'model semantic error' if not semantic_ok else 'deterministic validator defect' if not validation_ok else None),
                validator=v)


def summarize(rows):
    base = [r for r in rows if r['attempt']==1]
    clear = [r for r in base if r['clear']]
    latencies = sorted(r['latency_seconds'] for r in rows)
    return dict(cases=len(base), attempts=len(rows), clear_cases=len(clear),
                clear_semantic_correct=sum(r['semantic_pass'] for r in clear),
                clear_semantic_accuracy=sum(r['semantic_pass'] for r in clear)/len(clear) if clear else None,
                semantic_correct=sum(r['semantic_pass'] for r in base),
                critical_accepted_errors=sum(r['critical_error'] for r in rows),
                unnecessary_clarifications=sum(r['unnecessary_clarification'] for r in clear),
                safely_rejected_model_errors=sum(r['safely_rejected_model_error'] for r in rows),
                contract_transport_failures=dict(Counter(r['runtime_failure'] for r in rows if r['runtime_failure'])),
                latency_seconds=dict(median=statistics.median(latencies),p95=latencies[max(0, int(len(latencies)*.95+.999)-1)],max=max(latencies)),
                cost=None,tokens=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='required opt-in to paid model execution')
    parser.add_argument('--model', choices=MODELS, default=MODELS[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=3, help='total attempts for the six tagged critical cases (1..3)')
    parser.add_argument('--cases', nargs='*', help='optional case IDs; default entire frozen corpus')
    args = parser.parse_args()
    if not args.live or args.repetitions not in range(1,4):
        parser.error('--live and repetitions 1..3 required')
    output = args.output.resolve()
    if not output.is_relative_to(HERE/'results') or output.suffix != '.json' or output.exists():
        parser.error('output must be a new JSON artifact inside benchmarks/phase3b/results')
    corpus = json.loads((HERE/'corpus.v1.json').read_text())
    cases = [c for c in corpus['cases'] if not args.cases or c['id'] in args.cases]
    if not cases or (args.cases and set(args.cases) != {c['id'] for c in cases}):
        parser.error('unknown or empty case selection')
    fixture, worlds = build_fixtures()
    try:
        interpreter = OpenClawWholeMessageReportInterpreter()
        interpreter._task = task = BenchmarkTask(args.model)
        source_names = ('meal_report_world','meal_report_semantic_world','meal_report_whole_message','meal_report_validation','openclaw_whole_message_report','openclaw_semantic')
        repo = HERE.parents[1]
        source_hashes = {n:hashlib.sha256((repo/'src'/'nutrition_optimizer'/f'{n}.py').read_bytes()).hexdigest() for n in source_names}
        source_hashes['fixture_setup'] = hashlib.sha256((HERE/'fixtures.py').read_bytes()).hexdigest()
        source_hashes['scorer'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        evidence = dict(version=1,started_at=datetime.now(timezone.utc).isoformat(),
                        model=args.model,thinking='high',openclaw_version='2026.9.6',
                        route='gateway call tools.invoke / llm-task / isolated-agent-runtime',
                        production_config_changed=False, corpus_sha256=digest(corpus),
                        prompt_sha256=digest(WHOLE_MESSAGE_REPORT_PROMPT),schema_sha256=digest(WHOLE_MESSAGE_REPORT_SCHEMA),
                        source_hashes=source_hashes,
                        worlds={k:build_semantic_report_world(v) for k,v in worlds.items()},rows=[])
        changes = fixture.catalog._connection.total_changes
        # First full corpus, then repeated cases: classify patterns only after
        # collection. No automatic repairs, prompt updates or validator tuning.
        schedule = [(c,1) for c in cases] + [(c,n) for n in range(2,args.repetitions+1) for c in cases if c['repeat']]
        for case, attempt in schedule:
            world = worlds[case['world']]
            row = dict(case_id=case['id'], category=case['category'], clear=case['clear'], attempt=attempt,
                       message=case['message'], expected=case['expected'],world_sha256=digest(evidence['worlds'][case['world']]),
                       capability_gap=case.get('capability_gap'),actual=None,validator=None,
                       semantic_pass=False,validation_pass=False,passed=False,critical_error=False,
                       unnecessary_clarification=False,safely_rejected_model_error=False,runtime_failure=None)
            started = time.monotonic()
            try:
                bound = interpreter.interpret_bound(world, case['message'])
                validated = validate_report_claims(world, bound)
                row['actual'] = bound.result.model_dump(mode='json')
                row.update(score(case,row['actual'],validated,world))
                # Actual cross-world provenance check on each successful live
                # result, using even identical IDs in a distinct world object.
                from nutrition_optimizer.meal_report_validation import ReportProposalBindingError
                try:
                    validate_report_claims(replace(world),bound)
                except ReportProposalBindingError:
                    row['cross_world_blocked'] = True
                else:
                    raise RuntimeError('cross-world binding unexpectedly accepted')
            except OpenClawWholeMessageReportError:
                row['actual'] = task.raw
                row['runtime_failure'] = task.failure or 'contract_failure'
                row['failure_classification'] = 'OpenClaw/runtime failure' if task.failure else 'model semantic error'
            row['latency_seconds'] = round(time.monotonic()-started,3)
            row['actual_model'] = task.actual_model
            if fixture.catalog._connection.total_changes != changes:
                raise RuntimeError('fixture state changed during evaluation')
            evidence['rows'].append(row)
            evidence['summary'] = summarize(evidence['rows'])
            temp = output.with_suffix('.tmp')
            temp.write_text(json.dumps(evidence,indent=2)+'\n')
            temp.replace(output)
            print(json.dumps({k:row[k] for k in ('case_id','attempt','semantic_pass','validation_pass','critical_error','runtime_failure','latency_seconds')}),flush=True)
        print(json.dumps(evidence['summary'],indent=2),flush=True)
        return 0
    finally:
        fixture.doCleanups()


if __name__ == '__main__':
    raise SystemExit(main())
