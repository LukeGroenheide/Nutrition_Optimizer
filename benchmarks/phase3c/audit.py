"""Enumerate all original Phase 3B typed mismatches; no inference or repairs."""
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'phase3b'


def classify(message):
    if 'count and fraction cannot include a unit' in message:
        return ['schema too permissive', 'serializer/model convention mismatch'], 'count/fraction unit'
    if 'numeric quantity needs' in message:
        return ['schema too permissive', 'prompt underspecified'], 'numeric fraction or complete visual'
    if 'skipped claim cannot have quantity' in message:
        return ['schema too permissive'], 'skipped quantity placeholder'
    if 'unsupported intent cannot contain report claims' in message:
        return ['schema too permissive', 'prompt underspecified'], 'unsupported unresolved record'
    if 'plan-relative quantity needs active plan item' in message:
        return ['schema too permissive', 'genuine semantic error'], 'missing active plan relationship'
    raise RuntimeError(f'unclassified original mismatch: {message}')


def main():
    analysis = json.loads((ORIGINAL / 'results' / 'analysis.json').read_text())
    records = []
    attempts = set()
    for model in analysis['analyses']:
        run = json.loads((ORIGINAL / 'results' / model['source']).read_text())
        rows = {(r['case_id'], r['attempt']): r for r in run['rows']}
        for failure in model['failures']:
            row = rows[failure['case_id'], failure['attempt']]
            if row['runtime_failure'] != 'contract_failure':
                continue
            attempts.add((model['model'], row['case_id'], row['attempt']))
            for error in failure['errors']:
                classification, category = classify(error['message'])
                value = row['actual']
                for part in error['location']:
                    value = value[part]
                records.append(dict(model=model['model'], case_id=row['case_id'],
                                    attempt=row['attempt'], location=error['location'],
                                    original_python_error=error['message'], observed_structure=value,
                                    category=category, classification=classification))
    if (len(attempts), len(records)) != (49, 73):
        raise RuntimeError('original audit evidence is incomplete')
    result = dict(phase='3B to 3C', original_failed_proposals=len(attempts),
                  original_typed_mismatches=len(records),
                  categories=dict(Counter(r['category'] for r in records)),
                  python_contract_unnecessarily_strict_findings=0, records=records)
    (HERE / 'results' / 'contract-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    main()
