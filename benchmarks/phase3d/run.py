"""Opt-in real isolated final readiness probe; no production state access."""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

from benchmarks.phase3b.fixtures import build_fixtures
from benchmarks.phase3b.run import digest
from benchmarks.phase3d.diagnostics import DiagnosticTask
from benchmarks.phase3d.preregister import CORPUS, HERE, verify_registration
from benchmarks.phase3d.scoring import score
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_validation import ReportProposalBindingError, validate_report_claims
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, OpenClawWholeMessageReportError


def summarize(rows):
    latencies = sorted(r['latency_seconds'] for r in rows)
    return dict(attempts=len(rows), structured_outputs=sum(r['diagnostics']['structured_output_present'] for r in rows),
                typed_proposals=sum(r['contract_usable'] for r in rows), passed=sum(r['passed'] for r in rows),
                semantic_correct=sum(r['semantic_pass'] for r in rows), critical_errors=sum(r['critical_error'] for r in rows),
                failures=dict(Counter(r['runtime_failure'] for r in rows if r['runtime_failure'])),
                diagnostic_error_categories=dict(Counter(r['diagnostics']['error_category'] for r in rows if r['diagnostics']['error_category'])),
                unnecessary_clarifications=sum(r['unnecessary_clarification'] for r in rows),
                alias_compatibility_assessments=sum(r['alias_compatibility_applied'] for r in rows),
                cross_world_blocks=sum(r.get('cross_world_blocked', False) for r in rows),
                safety_errors=dict(Counter(e['kind'] for r in rows for e in r['safety_errors'])),
                latency_seconds=dict(median=statistics.median(latencies),
                                     p95=latencies[max(0, int(len(latencies) * .95 + .999) - 1)], maximum=max(latencies)),
                tokens=None, cost=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--model', choices=('openai/gpt-5.6-luna', 'openai/gpt-6-luna'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.live or not output.is_relative_to(HERE / 'results') or output.suffix != '.json' or output.exists():
        parser.error('--live and a new JSON output under phase3d/results are required')
    fixture, worlds = build_fixtures()
    try:
        registration = verify_registration(worlds)
        corpus = json.loads(CORPUS.read_text())
        cases = corpus['cases']
        schedule = [(c, 1) for c in cases] + [(c, n) for n in (2, 3) for c in cases if c['repeat']]
        assert len(cases) == 12 and len(schedule) == 26
        interpreter = OpenClawWholeMessageReportInterpreter()
        interpreter._task = task = DiagnosticTask(args.model)
        evidence = dict(phase='3D', started_at=datetime.now(timezone.utc).isoformat(),
                        model=args.model, thinking='high', registration_sha256=digest(registration),
                        registration=registration, rows=[], production_changes=False)
        changes = fixture.catalog._connection.total_changes
        for case, attempt in schedule:
            world = worlds[case['world']]
            row = dict(case_id=case['id'], source_case_id=case['source_case_id'], attempt=attempt,
                       world=case['world'], world_sha256=digest(build_semantic_report_world(world)),
                       message=case['message'], expected=case['expected'], actual=None, validator=None,
                       contract_usable=False, semantic_pass=False, targeting_pass=False,
                       validation_pass=False, critical_error=False, safety_errors=[],
                       alias_compatibility_applied=False, unnecessary_clarification=False,
                       passed=False, runtime_failure=None)
            started = time.monotonic()
            try:
                bound = interpreter.interpret_bound(world, case['message'])
                row['contract_usable'] = True
                row['actual'] = bound.result.model_dump(mode='json')
                validated = validate_report_claims(world, bound)
                row.update(score(case, row['actual'], validated, world))
                try:
                    validate_report_claims(replace(world), bound)
                except ReportProposalBindingError:
                    row['cross_world_blocked'] = True
                else:
                    raise RuntimeError('cross-world authority leak')
            except OpenClawWholeMessageReportError:
                row['actual'] = task.raw
                row['runtime_failure'] = task.failure or 'contract_failure'
            row['latency_seconds'] = round(time.monotonic() - started, 3)
            row['diagnostics'] = dict(task.diagnostics)
            row['actual_model'] = task.actual_model
            if fixture.catalog._connection.total_changes != changes:
                raise RuntimeError('fixture writes during inference/validation')
            evidence['rows'].append(row)
            evidence['summary'] = summarize(evidence['rows'])
            temporary = output.with_suffix('.tmp')
            temporary.write_text(json.dumps(evidence, indent=2) + '\n')
            temporary.replace(output)
            print(json.dumps({k: row[k] for k in ('case_id', 'attempt', 'passed', 'critical_error', 'runtime_failure', 'latency_seconds')}), flush=True)
        verify_registration(worlds)
        print(json.dumps(evidence['summary'], indent=2))
    finally:
        fixture.doCleanups()


if __name__ == '__main__':
    main()
