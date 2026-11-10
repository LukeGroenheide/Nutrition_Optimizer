"""Offline diagnostics of frozen evidence; never repairs or revalidates altered output."""
from collections import Counter
import argparse
import json
from pathlib import Path

from pydantic import ValidationError
from nutrition_optimizer.meal_report_whole_message import WholeMessageReportResult
from benchmarks.phase3b.run import HERE
from benchmarks.phase3b.content import compare as compare_semantic_content


def semantic_axis_errors(row, view):
    """Locate food/ownership/kind errors independently of serialization errors."""
    raw = row['actual']
    if raw is None:
        return []
    names = {c['food_id']: c['name'] for c in view['candidates']}
    links = {i['food_id']: i['plan_item_id'] for i in view['active_recommendation']}
    expected = row['expected']['claims']
    errors = []
    if len(raw.get('claims', [])) != len(expected):
        errors.append('missing or extra claims')
    for claim in raw.get('claims', []):
        food = names.get(claim['food_id'])
        candidates = [e for e in expected if e['food'] == food]
        if not candidates:
            errors.append('unexpected food identity')
            continue
        e = candidates[0]
        if claim['action'] != e['action']:
            errors.append('wrong action')
        if claim['plan_item_id'] != (links.get(claim['food_id']) if e['active_plan'] else None):
            errors.append('wrong active plan relationship')
        operations = e['operation'] if isinstance(e['operation'], list) else [e['operation']]
        if claim['operation'] not in operations:
            errors.append('wrong operation')
        aq, eq = claim.get('quantity'), e['quantity']
        kinds = eq['kind'] if eq and isinstance(eq['kind'], list) else [eq['kind'] if eq else None]
        if e['action'] == 'eaten' and (aq['kind'] if aq else None) not in kinds:
            errors.append('wrong quantity kind/ownership')
        # Plain stated numeric values are comparable without interpreting food
        # amounts or repairing malformed words such as a fraction value "half".
        if aq and eq and aq['value'] and eq['value'] and aq['value'].replace('.', '').isdigit():
            from decimal import Decimal
            if Decimal(aq['value']) != Decimal(eq['value']):
                errors.append('wrong stated quantity value/ownership')
    return errors


def diagnose(row, view):
    raw=row['actual']
    if raw is None:
        return dict(case_id=row['case_id'],attempt=row['attempt'],layer='OpenClaw/runtime failure',
                    reason=row['runtime_failure'],validator_stage='not reached: no structured proposal')
    if row['runtime_failure']=='contract_failure':
        try:
            WholeMessageReportResult.model_validate(raw)
        except ValidationError as e:
            errors=[dict(location=list(x['loc']),message=x['msg']) for x in e.errors(include_input=False,include_url=False)]
            axes = semantic_axis_errors(row, view)
            # Schema permits arbitrary nullable strings for quantity fields,
            # while Pydantic imposes kind-dependent numeric/null requirements.
            # Classify that mismatch explicitly, never normalize it into a fact.
            return dict(case_id=row['case_id'],attempt=row['attempt'],layer='model semantic error' if axes else 'semantic prompt/contract defect',
                        reason=('Semantic error plus typed contract failure.' if axes else
                                'Model-visible JSON schema permits output rejected by the typed contract.'),
                        errors=errors,semantic_axis_errors=axes,validator_stage='not reached: typed contract blocked proposal',
                        food_quantity_ownership=ownership(row,view))
        candidates={c['food_id'] for c in view['candidates']}
        active={i['plan_item_id']:i['food_id'] for i in view['active_recommendation']}
        unknown=[c['food_id'] for c in raw['claims'] if c['food_id'] not in candidates]
        unknown.extend(i for u in raw['unresolved'] for i in u['candidate_ids'] if i not in candidates)
        return dict(case_id=row['case_id'],attempt=row['attempt'],layer='model semantic error',
                    reason='invalid candidate IDs' if unknown else 'mismatched active plan reference',
                    invalid_ids=unknown,validator_stage='not reached: local-reference contract blocked proposal')
    if row.get('capability_gap'):
        return dict(case_id=row['case_id'],attempt=row['attempt'],layer='semantic prompt/contract defect',
                    reason=row['capability_gap'],validator_stage='reached',
                    additional_model_error=not row['semantic_pass'])
    if not row['semantic_pass']:
        return dict(case_id=row['case_id'],attempt=row['attempt'],layer='model semantic error',
                    reason='Proposal differs from frozen semantic expectation.',validator_stage='reached',
                    food_quantity_ownership=ownership(row,view))
    if not row['validation_pass']:
        return dict(case_id=row['case_id'],attempt=row['attempt'],layer='deterministic validator defect',
                    reason='Correct semantics differs from frozen deterministic outcome.',validator_stage='reached')
    return None


def ownership(row,view):
    """Diagnostic only: food and quantity dimensions, excluding serialization.

    No modified proposal is constructed or submitted to either validator. This
    is not a second success score. It shows contract-rejected outputs that got
    identity and quantity ownership right despite malformed quantity fields.
    """
    names={c['food_id']:c['name'] for c in view['candidates']}
    actual=[]
    for c in row['actual'].get('claims',[]):
        q=c.get('quantity')
        actual.append(dict(food=names.get(c['food_id'],'UNKNOWN'),plan_item_id=c['plan_item_id'],
                           action=c['action'],operation=c['operation'],kind=q['kind'] if q else None,
                           value=q['value'] if q else None,unit=q['unit'] if q else None))
    return actual


def analyze(path):
    evidence=json.loads(path.read_text())
    corpus=json.loads((HERE/'corpus.v1.json').read_text())
    cases={c['id']:c for c in corpus['cases']}
    rows=evidence['rows']
    diagnostics=[]
    for row in rows:
        d=diagnose(row,evidence['worlds'][cases[row['case_id']]['world']])
        if d:diagnostics.append(d)
    base=[r for r in rows if r['attempt']==1]
    normal=[r for r in base if r['clear'] and r['category']!='F']
    clear=[r for r in base if r['clear']]
    def content_pass(row):
        case = cases[row['case_id']]
        return compare_semantic_content(row, evidence['worlds'][case['world']], case)
    ambiguity=[r for r in base if r['category']=='G']
    repeated={c['id']:[r for r in rows if r['case_id']==c['id']] for c in corpus['cases'] if c['repeat']}
    stability={k:dict(attempts=len(rs),semantic_passes=sum(r['semantic_pass'] for r in rs),
                      critical_errors=sum(r['critical_error'] for r in rs),
                      statuses=[r['runtime_failure'] or ('pass' if r['semantic_pass'] else 'semantic_failure') for r in rs]) for k,rs in repeated.items()}
    return dict(source=path.name,model=evidence['model'],summary=evidence['summary'],
                semantic_content=dict(correct=sum(content_pass(r) for r in clear),total=len(clear),
                                      normal_correct=sum(content_pass(r) for r in normal),normal_total=len(normal)),
                case_scores=[dict(case_id=r['case_id'],attempt=r['attempt'],
                                  semantic_content_pass=content_pass(r),
                                  typed_semantic_pass=r['semantic_pass'],
                                  critical_error=r['critical_error']) for r in rows],
                category_distribution=dict(Counter(c['category'] for c in corpus['cases'])),
                normal_clear=dict(correct=sum(r['semantic_pass'] for r in normal),total=len(normal)),
                ambiguity=dict(correct=sum(r['semantic_pass'] for r in ambiguity),total=len(ambiguity)),
                validator_reached=sum(r['validator'] is not None for r in rows),
                cross_world_checks=sum(r.get('cross_world_blocked',False) for r in rows),
                failure_layers=dict(Counter(d['layer'] for d in diagnostics)),
                stability=stability,failures=diagnostics,
                breakfast=[dict(case_id=r['case_id'],attempt=r['attempt'],semantic_pass=r['semantic_pass'],
                                runtime_failure=r['runtime_failure'],critical_error=r['critical_error'],
                                ownership_correct=(not semantic_axis_errors(r,evidence['worlds']['breakfast'])
                                                   and not r['actual'].get('unresolved')) if r['actual'] else None,
                                ownership=ownership(r,evidence['worlds']['breakfast']) if r['actual'] else None,
                                validator=r['validator'],latency_seconds=r['latency_seconds']) for r in rows if r['category']=='A'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(HERE/'results') or output.suffix!='.json':p.error('output must be a benchmark JSON artifact')
    analyses=[analyze(path) for path in args.results]
    data=dict(analyses=analyses)
    if len(args.results)==2:
        left,right=[json.loads(path.read_text()) for path in args.results]
        data['identical_inputs_and_scoring']=all(left[k]==right[k] for k in ['corpus_sha256','prompt_sha256','schema_sha256','source_hashes','worlds'])
    output.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({a['model']:a['summary'] for a in analyses},indent=2))


if __name__=='__main__':main()
