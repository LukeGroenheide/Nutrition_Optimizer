"""Offline summary of the two complete, frozen Phase 3C live runs."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ('gpt-5.6-luna-high', 'gpt-6-luna-high')
CONTRACT_FAILURES = {'contract_failure', 'schema_failure'}


def classify(row, review=None):
    """Review layers separately; retain every original scorer flag unchanged."""
    if review is not None:
        return review['classification']
    failure = row['runtime_failure']
    if failure in CONTRACT_FAILURES or failure == 'malformed_output':
        return 'remaining prompt/contract issue'
    if failure:
        return 'runtime issue'
    if not row['semantic_content_pass'] or not row.get('targeting_pass', False):
        return 'semantic model quality'
    if row.get('historical_expectation_difference'):
        return 'benchmark issue'
    if not row['validation_pass']:
        return 'validator issue'
    return None


def signature(row):
    raw = row['actual']
    if raw is None:
        return row['runtime_failure']
    # Compare semantic fields only, excluding literal diagnostic wording.
    claims = [dict(action=c['action'], food_id=c['food_id'],
                   plan_item_id=c['plan_item_id'], operation=c['operation'],
                   target_draft_fact_id=c['target_draft_fact_id'],
                   quantity={k: c['quantity'][k] for k in ('kind', 'value', 'unit')}
                   if c['quantity'] else None) for c in raw['claims']]
    unresolved = [dict(reason=u['reason'], candidate_ids=sorted(u['candidate_ids']))
                  for u in raw['unresolved']]
    return json.dumps(dict(intent=raw['intent'],
                           claims=sorted(claims, key=lambda c: json.dumps(c, sort_keys=True)),
                           unresolved=sorted(unresolved, key=lambda u: json.dumps(u, sort_keys=True))),
                      sort_keys=True)


def metrics(rows):
    clear = [r for r in rows if r['attempt'] == 1 and r['clear']]
    normal = [r for r in clear if r['category'] != 'F']
    observed = [r for r in clear if r['actual'] is not None]
    latencies = sorted(r['latency_seconds'] for r in rows)
    return dict(
        attempts=len(rows), clear_cases=len(clear),
        clear_content_correct=sum(r['semantic_content_pass'] for r in clear),
        clear_content_accuracy=sum(r['semantic_content_pass'] for r in clear) / len(clear),
        observable_clear_cases=len(observed),
        observable_clear_content_correct=sum(r['semantic_content_pass'] for r in observed),
        normal_clear_cases=len(normal),
        normal_content_correct=sum(r['semantic_content_pass'] for r in normal),
        typed_proposals=sum(r['contract_usable'] for r in rows),
        exact_usable_clear=sum(r['semantic_pass'] and r.get('targeting_pass', False) for r in clear),
        all_attempts_passed=sum(r['passed'] for r in rows),
        critical_accepted_errors=sum(r['critical_error'] for r in rows),
        unnecessary_clarifications=sum(r['unnecessary_clarification'] for r in clear),
        validator_rejected_model_errors=sum(r['safely_rejected_model_error'] for r in rows),
        typed_contract_failures=sum(r['runtime_failure'] in CONTRACT_FAILURES for r in rows),
        malformed_output_failures=sum(r['runtime_failure'] == 'malformed_output' for r in rows),
        runtime_execution_failures=sum(bool(r['runtime_failure']) and
                                       r['runtime_failure'] not in CONTRACT_FAILURES | {'malformed_output'}
                                       for r in rows),
        timeout_markers=sum(r['timeout_diagnostic_observed'] or r['runtime_failure'] == 'timeout'
                            for r in rows),
        cross_world_blocks=sum(r.get('cross_world_blocked', False) for r in rows),
        legacy_oracle_deltas=sum(r.get('historical_expectation_difference', False) for r in rows),
        latency_seconds=dict(median=statistics.median(latencies),
                             p95=latencies[int(len(latencies) * .95 + .999) - 1],
                             maximum=max(latencies), total=sum(latencies)),
        tokens=None, cost=None,
    )


def main():
    runs = {model: json.loads((HERE / 'results' / f'{model}.json').read_text()) for model in MODELS}
    review_file = HERE / 'results' / 'findings.json'
    findings = json.loads(review_file.read_text()) if review_file.exists() else []
    reviews = {(f['model'], f['case_id'], f['attempt']): f for f in findings}
    first, second = runs.values()
    for key in ('corpus_sha256', 'corpus_file_sha256', 'prompt_sha256', 'schema_sha256',
                'source_hashes', 'worlds', 'thinking'):
        if first[key] != second[key]:
            raise RuntimeError(f'model comparison has different {key}')
    for name, expected in first['source_hashes'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'benchmarked source changed: {name}')
    expected_schedule = [(r['case_id'], r['attempt'], r['message'], r['expected']) for r in first['rows']]
    if len(expected_schedule) != 42 or sum(r['attempt'] == 1 for r in first['rows']) != 30:
        raise RuntimeError('first run is incomplete')
    if expected_schedule != [(r['case_id'], r['attempt'], r['message'], r['expected']) for r in second['rows']]:
        raise RuntimeError('second run is incomplete or has a different schedule')
    analysis = dict(phase='3C', corpus_file_sha256=first['corpus_file_sha256'],
                    identical_models_inputs_and_sources=True, models={})
    records = []
    for model, run in runs.items():
        rows = run['rows']
        def review(row):
            return reviews.get((run['model'], row['case_id'], row['attempt']))
        repeat_ids = [r['case_id'] for r in rows if r['attempt'] == 2]
        repeated = {}
        for case_id in repeat_ids:
            attempts = [r for r in rows if r['case_id'] == case_id]
            repeated[case_id] = dict(
                attempts=[dict(attempt=r['attempt'], passed=r['passed'],
                               contract_usable=r['contract_usable'],
                               content_correct=r['semantic_content_pass'],
                               critical_error=r['critical_error'],
                               runtime_failure=r['runtime_failure'],
                               latency_seconds=r['latency_seconds']) for r in attempts],
                distinct_semantic_outputs=len({signature(r) for r in attempts if r['actual'] is not None}),
            )
        failures = [dict(case_id=r['case_id'], attempt=r['attempt'],
                         classification=classify(r, review(r)), review=review(r),
                         runtime_failure=r['runtime_failure'], latency_seconds=r['latency_seconds'],
                         actual=r['actual'], validator=r['validator'])
                    for r in rows if not r['passed']]
        oracle_deltas = [dict(case_id=r['case_id'], attempt=r['attempt'],
                             classification=classify(r), legacy_score=r['legacy_phase3b_score'],
                             current_critical_error=r['critical_error'])
                        for r in rows if r.get('historical_expectation_difference')]
        analysis['models'][model] = dict(metrics=metrics(rows), repeated_cases=repeated,
                                         failures=failures, historical_oracle_deltas=oracle_deltas)
        analysis['models'][model]['metrics']['confirmed_wrong_accepted_errors'] = sum(
            r['critical_error'] and not (review(r) or {}).get('confirmed_correct_accepted_fact', False)
            for r in rows)
        for row in rows:
            records.append(dict(model=model, case_id=row['case_id'], category=row['category'],
                                attempt=row['attempt'], passed=row['passed'],
                                semantic_content_pass=row['semantic_content_pass'],
                                contract_usable=row['contract_usable'],
                                targeting_pass=row.get('targeting_pass'),
                                critical_error=row['critical_error'],
                                unnecessary_clarification=row['unnecessary_clarification'],
                                failure_classification=classify(row, review(row)),
                                runtime_failure=row['runtime_failure'],
                                historical_expectation_difference=row.get('historical_expectation_difference', False),
                                latency_seconds=row['latency_seconds'], expected=row['expected'],
                                actual=row['actual'], validator=row['validator']))
    (HERE / 'results' / 'analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
    with (HERE / 'results' / 'cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            writer.writerow({k: json.dumps(v, sort_keys=True) if k in ('expected', 'actual', 'validator') else v
                             for k, v in record.items()})
    print(json.dumps({model: result['metrics'] for model, result in analysis['models'].items()}, indent=2))


if __name__ == '__main__':
    main()
