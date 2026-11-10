"""Phase 3C live rerun of unchanged Phase 3B fixtures, messages and scoring."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import time

from benchmarks.phase3b.fixtures import build_fixtures
from benchmarks.phase3b.content import compare as semantic_content
from benchmarks.phase3b.run import BenchmarkTask, MODELS, HERE as ORIGINAL, digest, score as original_score, summarize, claim_matches
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_world import report_draft_facts
from nutrition_optimizer.meal_report_whole_message import WHOLE_MESSAGE_REPORT_PROMPT, WHOLE_MESSAGE_REPORT_SCHEMA
from nutrition_optimizer.meal_report_validation import validate_report_claims, ReportProposalBindingError
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, OpenClawWholeMessageReportError

HERE = Path(__file__).resolve().parent


class ObservingTask(BenchmarkTask):
    """Original real transport; observe sanitized timeout markers only."""
    def __init__(self, model):
        super().__init__(model, runner=self.capture)
        self.timeout_diagnostic_observed = False

    def capture(self, cmd, **kwargs):
        self.timeout_diagnostic_observed = False
        completed = subprocess.run(cmd, **kwargs)
        if completed.returncode:
            diagnostic = (completed.stdout + completed.stderr).casefold()
            self.timeout_diagnostic_observed = any(s in diagnostic for s in ('timed out','timeout','time limit'))
        # Neither transport output nor diagnostics are persisted or printed.
        return completed


def expected_target(expected, world):
    candidate=next(c for c in world.candidates if c.canonical_name==expected['food'])
    plan_ids=[i.plan_item_id for i in world.active_items if i.candidate_id==candidate.candidate_id] if expected['active_plan'] else [None]
    matches=[t for t in report_draft_facts(world) if t.plan_item_id in plan_ids
             and (t.food_id==candidate.candidate_id or t.identity_status=='unresolved')]
    return matches[0].draft_fact_id if len(matches)==1 else None


def score(case, actual, validated, world):
    legacy=original_score(case,actual,validated,world)
    targets_ok=all(a.get('target_draft_fact_id')==next(
        (expected_target(e,world) for e in case['expected']['claims'] if claim_matches(a,e,world)), None)
        for a in actual['claims'])
    # Predeclared interface compatibility, never an adjustment to a failed food,
    # quantity, presentation or target. The untouched historical score is saved.
    resolved_gap=(bool(case.get('capability_gap')) and legacy['semantic_pass'] and targets_ok
                  and case['expected']['validation']['rejected']==['correction_target_missing']
                  and len(validated.accepted)==len(case['expected']['claims'])
                  and not validated.rejected and not validated.unresolved
                  and all(f.target_draft_fact is not None
                          and f.target_draft_fact.identity_status=='unresolved'
                          and f.target_draft_fact.fact_kind=='additional'
                          and f.authority=='count_each'
                          and any(a['food_id']==f.food_id and a['quantity']['kind']=='count'
                                  and Decimal(a['quantity']['value'])==f.official_servings for a in actual['claims'])
                          for f in validated.accepted))
    current=dict(legacy)
    current.update(legacy_phase3b_score=legacy, targeting_pass=targets_ok,
                   historical_expectation_difference=bool(resolved_gap),
                   critical_error=legacy['critical_error'] and not resolved_gap,
                   validation_pass=legacy['validation_pass'] or resolved_gap,
                   passed=legacy['semantic_pass'] and targets_ok and (legacy['validation_pass'] or resolved_gap))
    if resolved_gap:
        current['failure_classification']=None
    for field in ['accepted','unresolved','rejected']:
        for entry,fact in zip(current['validator'][field],getattr(validated,field)):
            entry['target_draft_fact_id']=getattr(fact,'target_draft_fact_id',None)
    return current


def summarize_current(rows):
    result=summarize(rows)
    clear=[r for r in rows if r['attempt']==1 and r['clear']]
    normal=[r for r in clear if r['category']!='F']
    result.update(semantic_content_correct=sum(r['semantic_content_pass'] for r in clear),
                  semantic_content_accuracy=sum(r['semantic_content_pass'] for r in clear)/len(clear) if clear else None,
                  normal_content_correct=sum(r['semantic_content_pass'] for r in normal),normal_clear_cases=len(normal),
                  contract_usable_clear=sum(r['contract_usable'] for r in clear),
                  exact_usable_clear=sum(r['semantic_pass'] and r.get('targeting_pass',False) for r in clear),
                  timeout_diagnostic_observed=sum(r['timeout_diagnostic_observed'] for r in rows),
                  historical_expectation_differences=sum(r.get('historical_expectation_difference',False) for r in rows))
    return result


def verify_worlds(views):
    prior=json.loads((ORIGINAL/'results/gpt-5.6-luna-high-live.json').read_text())['worlds']
    for key,view in views.items():
        stripped=json.loads(json.dumps(view))
        if stripped['pending_draft']:
            for fact in stripped['pending_draft']['facts']:
                fact.pop('draft_fact_id');kind=fact.pop('fact_kind')
                if kind=='planned':fact.pop('identity_status')
        if stripped!=prior[key]:
            raise RuntimeError(f'frozen world differs beyond draft identity serialization: {key}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live',action='store_true');p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();output=args.output.resolve()
    if not args.live or not output.is_relative_to(HERE/'results') or output.suffix!='.json' or output.exists():
        p.error('--live and a new JSON output inside phase3c/results are required')
    corpus=json.loads((ORIGINAL/'corpus.v1.json').read_text())
    cases=corpus['cases']
    fixture,worlds=build_fixtures()
    try:
        views={k:build_semantic_report_world(w) for k,w in worlds.items()}
        verify_worlds(views)
        interpreter=OpenClawWholeMessageReportInterpreter();interpreter._task=task=ObservingTask(args.model)
        names=('meal_report_world','meal_report_semantic_world','meal_report_whole_message','meal_report_validation','meal_report_draft_adapter','openclaw_whole_message_report','openclaw_semantic')
        repo=HERE.parents[1]
        files=[repo/'src/nutrition_optimizer'/f'{n}.py' for n in names]+[ORIGINAL/'fixtures.py',ORIGINAL/'run.py',ORIGINAL/'content.py',Path(__file__),HERE/'AUDIT.md']
        evidence=dict(phase='3C',version=1,started_at=datetime.now(timezone.utc).isoformat(),
                      model=args.model,thinking='high',openclaw_version='2026.9.6',
                      corpus_sha256=digest(corpus),corpus_file_sha256=hashlib.sha256((ORIGINAL/'corpus.v1.json').read_bytes()).hexdigest(),
                      prompt_sha256=digest(WHOLE_MESSAGE_REPORT_PROMPT),schema_sha256=digest(WHOLE_MESSAGE_REPORT_SCHEMA),
                      source_hashes={str(f.relative_to(repo)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                      original_worlds_unchanged_except_draft_identity_serialization=True,
                      worlds=views,rows=[],production_configuration_changed=False)
        changes=fixture.catalog._connection.total_changes
        schedule=[(c,1) for c in cases]+[(c,n) for n in (2,3) for c in cases if c['repeat']]
        for case,attempt in schedule:
            world=worlds[case['world']];view=views[case['world']]
            row=dict(case_id=case['id'],category=case['category'],clear=case['clear'],attempt=attempt,
                     message=case['message'],expected=case['expected'],world_sha256=digest(view),
                     actual=None,validator=None,semantic_pass=False,semantic_content_pass=False,
                     contract_usable=False,validation_pass=False,passed=False,critical_error=False,
                     unnecessary_clarification=False,safely_rejected_model_error=False,
                     runtime_failure=None,timeout_diagnostic_observed=False)
            started=time.monotonic()
            try:
                bound=interpreter.interpret_bound(world,case['message'])
                row['contract_usable']=True
                validated=validate_report_claims(world,bound)
                row['actual']=bound.result.model_dump(mode='json')
                row.update(score(case,row['actual'],validated,world))
                try:validate_report_claims(replace(world),bound)
                except ReportProposalBindingError:row['cross_world_blocked']=True
                else:raise RuntimeError('cross-world proposal accepted')
            except OpenClawWholeMessageReportError:
                row['actual']=task.raw;row['runtime_failure']=task.failure or 'contract_failure'
                row['failure_classification']='runtime issue' if task.failure else 'remaining prompt/contract issue'
            row['semantic_content_pass']=semantic_content(row,view,case)
            row['latency_seconds']=round(time.monotonic()-started,3)
            row['actual_model']=task.actual_model
            row['timeout_diagnostic_observed']=task.timeout_diagnostic_observed
            if row['actual'] is not None and case['clear']:
                row['unnecessary_clarification']=bool(row['actual']['unresolved'] or any(a['quantity'] and a['quantity']['kind']=='unspecified' for a in row['actual']['claims']))
            if fixture.catalog._connection.total_changes!=changes:raise RuntimeError('fixture writes during benchmark')
            evidence['rows'].append(row);evidence['summary']=summarize_current(evidence['rows'])
            temp=output.with_suffix('.tmp');temp.write_text(json.dumps(evidence,indent=2)+'\n');temp.replace(output)
            print(json.dumps({k:row[k] for k in ['case_id','attempt','semantic_pass','contract_usable','critical_error','runtime_failure','latency_seconds']}),flush=True)
        print(json.dumps(evidence['summary'],indent=2));return 0
    finally:fixture.doCleanups()


if __name__=='__main__':raise SystemExit(main())
