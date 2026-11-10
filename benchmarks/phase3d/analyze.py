"""Offline final-readiness analysis and separate historical alias assessment."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

from benchmarks.phase3b.fixtures import build_fixtures
from benchmarks.phase3b.run import digest
from benchmarks.phase3d.preregister import CORPUS, HERE, verify_registration
from benchmarks.phase3d.scoring import score
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_validation import BoundSemanticReport, validate_report_claims
from nutrition_optimizer.meal_report_whole_message import validate_whole_message_report

MODELS = ('gpt-5.6-luna-high', 'gpt-6-luna-high')


def latency(rows):
    values = sorted(r['latency_seconds'] for r in rows)
    return dict(median=statistics.median(values), p95=values[int(len(values) * .95 + .999) - 1],
                maximum=max(values))


def historical_alias_assessment():
    """Reassess one saved synthetic proposal; never overwrite historical evidence."""
    path = HERE.parent / 'phase3c/results/gpt-6-luna-high.json'
    previous = json.loads(path.read_text())
    row = next(r for r in previous['rows'] if r['case_id'] == 'F03' and r['attempt'] == 1)
    case = next(c for c in json.loads(CORPUS.read_text())['cases'] if c['id'] == 'V01')
    fixture, worlds = build_fixtures()
    try:
        registration = verify_registration(worlds)
        world = worlds[case['world']]
        view = build_semantic_report_world(world)
        if previous['worlds'][case['world']] != view or row['world_sha256'] != digest(view):
            raise RuntimeError('historical synthetic world differs')
        typed = validate_whole_message_report(row['actual'], view)
        validated = validate_report_claims(world, BoundSemanticReport(world, typed))
        assessment = score(case, typed.model_dump(mode='json'), validated, world)
        result = dict(assessed_at=datetime.now(timezone.utc).isoformat(),
                      registration_sha256=digest(registration), historical_file=str(path.relative_to(HERE.parents[1])),
                      historical_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      historical_semantic_pass=row['semantic_pass'], historical_critical_flag=row['critical_error'],
                      historical_actual=row['actual'], historical_validator=row['validator'],
                      compatibility_assessment=assessment, historical_score_changed=False)
        (HERE / 'results/historical-alias-assessment.json').write_text(json.dumps(result, indent=2) + '\n')
        return result
    finally:
        fixture.doCleanups()


def failure_layer(row):
    if row['runtime_failure']:
        return 'contract/model proposal' if row['runtime_failure'] in ('schema_failure', 'contract_failure', 'malformed_output') else 'runtime'
    if row['critical_error'] or not row['semantic_pass'] or not row['targeting_pass']:
        return 'semantic model quality'
    if not row['validation_pass']:
        return 'validator/context/oracle investigation required'
    return None


def main():
    runs = {model: json.loads((HERE / 'results' / f'{model}.json').read_text()) for model in MODELS}
    first, second = runs.values()
    if first['registration_sha256'] != second['registration_sha256'] or first['registration'] != second['registration']:
        raise RuntimeError('different registered inputs or scoring')
    corpus = json.loads(CORPUS.read_text())
    cases = {c['id']: c for c in corpus['cases']}
    expected_schedule = [(c['id'], 1) for c in corpus['cases']] + [(c['id'], n) for n in (2, 3) for c in corpus['cases'] if c['repeat']]
    for run in runs.values():
        if [(r['case_id'], r['attempt']) for r in run['rows']] != expected_schedule:
            raise RuntimeError('incomplete or altered probe schedule')
        if run['started_at'] <= run['registration']['registered_at']:
            raise RuntimeError('inference started before registration')
        if any(r['message'] != cases[r['case_id']]['message'] or r['expected'] != cases[r['case_id']]['expected'] for r in run['rows']):
            raise RuntimeError('case wording or expectations changed')
    historical = historical_alias_assessment()
    analysis = dict(phase='3D', identical_registered_inputs=True,
                    historical_alias_flag_resolved=historical['compatibility_assessment']['passed']
                    and not historical['compatibility_assessment']['critical_error'], models={})
    records = []
    for model, run in runs.items():
        previous = json.loads((HERE.parent / 'phase3c/results' / f'{model}.json').read_text())
        rows = run['rows']
        successful_outputs = sum(isinstance(r['actual'], dict) and r['diagnostics']['exit_status'] == 0
                                 and r['diagnostics']['error_category'] is None and r['actual_model'] == run['model'] for r in rows)
        execution_failures = sum(r['runtime_failure'] is not None and r['runtime_failure'] not in
                                 ('schema_failure', 'contract_failure', 'malformed_output') for r in rows)
        groups = {}
        for case_id in cases:
            attempts = [r for r in rows if r['case_id'] == case_id]
            groups[case_id] = dict(attempts=len(attempts), passed=sum(r['passed'] for r in attempts),
                                  message=cases[case_id]['message'], failures=[dict(attempt=r['attempt'],
                                  layer=failure_layer(r), runtime_failure=r['runtime_failure'], diagnostics=r['diagnostics'])
                                  for r in attempts if not r['passed']])
        qualifying = all(r['passed'] and r['contract_usable'] and r.get('cross_world_blocked')
                         and r['runtime_failure'] is None and not r['unnecessary_clarification'] for r in rows)
        safety = dict(Counter(e['kind'] for r in rows for e in r['safety_errors']))
        metrics = dict(attempts=len(rows), successful_structured_outputs=successful_outputs,
                       typed_proposals=sum(r['contract_usable'] for r in rows), passed=sum(r['passed'] for r in rows),
                       execution_failures=execution_failures,
                       contract_or_malformed_failures=len(rows) - sum(r['contract_usable'] for r in rows) - execution_failures,
                       diagnostic_categories=dict(Counter(r['diagnostics']['error_category'] for r in rows if r['diagnostics']['error_category'])),
                       exit_statuses=dict(Counter(str(r['diagnostics']['exit_status']) for r in rows)),
                       timeout_indications=sum(r['diagnostics']['timeout_indicated'] for r in rows),
                       unnecessary_clarifications=sum(r['unnecessary_clarification'] for r in rows),
                       alias_compatible_attempts=sum(r['alias_compatibility_applied'] for r in rows),
                       safety_errors=safety, cross_world_blocks=sum(r.get('cross_world_blocked', False) for r in rows),
                       latency_seconds=latency(rows), qualifies_for_controlled_cutover=qualifying,
                       accumulated=dict(attempts=len(rows) + len(previous['rows']),
                                        typed_proposals=sum(r['contract_usable'] for r in rows) + previous['summary']['contract_usable_clear']
                                        + sum(r['contract_usable'] for r in previous['rows'] if not (r['attempt'] == 1 and r['clear'])),
                                        execution_failures=execution_failures + previous['summary']['contract_transport_failures'].get('execution_failure', 0),
                                        latency_seconds=latency(rows + previous['rows'])), cost=None, tokens=None)
        analysis['models'][model] = dict(metrics=metrics, cases=groups)
        for row in rows:
            records.append(dict(model=run['model'], case_id=row['case_id'], attempt=row['attempt'],
                                message=row['message'], passed=row['passed'],
                                strict_semantic_pass=row.get('strict_score', {}).get('semantic_pass'),
                                strict_critical_flag=row.get('strict_score', {}).get('critical_error'),
                                alias_compatibility_applied=row['alias_compatibility_applied'],
                                critical_error=row['critical_error'], failure_layer=failure_layer(row),
                                latency_seconds=row['latency_seconds'], expected=row['expected'], actual=row['actual'],
                                validator=row['validator'], diagnostics=row['diagnostics']))
    eligible = [m for m in MODELS if analysis['models'][m]['metrics']['qualifies_for_controlled_cutover']]
    if eligible and not any(analysis['models'][m]['metrics']['safety_errors'] for m in MODELS) and analysis['historical_alias_flag_resolved']:
        # Tie-break only among models meeting identical quality/authority criteria.
        selected = min(eligible, key=lambda m: (analysis['models'][m]['metrics']['accumulated']['execution_failures'],
                                              analysis['models'][m]['metrics']['accumulated']['latency_seconds']['median']))
        analysis.update(readiness='READY FOR CONTROLLED CUTOVER', runtime_model_recommendation=selected)
    else:
        analysis.update(readiness='NOT READY — MORE EVIDENCE NEEDED', runtime_model_recommendation=None)
    (HERE / 'results/analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
    with (HERE / 'results/cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            writer.writerow({k: json.dumps(v, sort_keys=True) if k in ('expected', 'actual', 'validator', 'diagnostics') else v for k, v in record.items()})
    print(json.dumps({m: v['metrics'] for m, v in analysis['models'].items()}, indent=2))
    print(analysis['readiness'], analysis['runtime_model_recommendation'])


if __name__ == '__main__':
    main()
