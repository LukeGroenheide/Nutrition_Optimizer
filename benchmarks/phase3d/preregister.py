"""Freeze the protocol, corpus and existing authority metadata before inference."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from benchmarks.phase3b.fixtures import build_fixtures
from benchmarks.phase3b.run import digest
from benchmarks.phase3c.run import expected_target
from nutrition_optimizer.meal_report_semantic_world import build_semantic_report_world
from nutrition_optimizer.meal_report_whole_message import (
    WHOLE_MESSAGE_REPORT_PROMPT, WHOLE_MESSAGE_REPORT_SCHEMA, validate_whole_message_report,
)
from nutrition_optimizer.meal_report_validation import BoundSemanticReport, validate_report_claims

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REGISTRATION = HERE / 'registration.json'
CORPUS = HERE / 'corpus.v1.json'


def oracle_proposal(case, world):
    ids = {c.canonical_name: c.candidate_id for c in world.candidates}
    links = {i.candidate_id: i.plan_item_id for i in world.active_items}
    claims = []
    for expected in case['expected']['claims']:
        quantity = deepcopy(expected['quantity'])
        if quantity:
            for field in ('kind', 'unit'):
                if isinstance(quantity[field], list):
                    quantity[field] = quantity[field][0]
            quantity['text'] = None
        claims.append(dict(action=expected['action'], food_id=ids[expected['food']],
                           plan_item_id=links[ids[expected['food']]] if expected['active_plan'] else None,
                           target_draft_fact_id=expected_target(expected, world),
                           reference_text='offline oracle', operation=expected['operation'], quantity=quantity))
    return dict(intent=case['expected']['intent'], report_scope='unknown', claims=claims, unresolved=[])


def source_hashes():
    names = ('missing_catalog', 'meal_report_world', 'meal_report_semantic_world', 'meal_report_whole_message',
             'meal_report_validation', 'meal_report_draft_adapter', 'openclaw_whole_message_report',
             'openclaw_semantic', 'serving_presentation', 'presentation_binding')
    files = [ROOT / 'src/nutrition_optimizer' / f'{n}.py' for n in names]
    files += [HERE.parent / 'phase3b' / n for n in ('fixtures.py', 'run.py')]
    files += [HERE.parent / 'phase3c' / 'run.py']
    files += [HERE / n for n in ('PROTOCOL.md', 'scoring.py', 'diagnostics.py', 'preregister.py', 'run.py')]
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def metadata(world):
    return [dict(plan_item_id=i.plan_item_id, food_id=i.candidate_id,
                 kind=i.presentation_kind.value if i.presentation_kind else None,
                 binding_sha256=hashlib.sha256(i.presentation_binding.to_json().encode()).hexdigest()
                 if i.presentation_binding else None,
                 presentation_aliases=list(i.presentation_binding.calibration.presentation_aliases)
                 if i.presentation_binding and i.presentation_binding.calibration else [],
                 whole_item_aliases=list(i.presentation_binding.calibration.whole_item_aliases)
                 if i.presentation_binding and i.presentation_binding.calibration else [])
            for i in world.active_items]


def verify_registration(worlds):
    registered = json.loads(REGISTRATION.read_text())
    if registered['source_hashes'] != source_hashes():
        raise RuntimeError('registered source/protocol changed')
    if registered['corpus_file_sha256'] != hashlib.sha256(CORPUS.read_bytes()).hexdigest():
        raise RuntimeError('registered corpus changed')
    if registered['worlds'] != {k: build_semantic_report_world(w) for k, w in worlds.items()}:
        raise RuntimeError('registered semantic worlds changed')
    if registered['presentation_metadata'] != {k: metadata(w) for k, w in worlds.items()}:
        raise RuntimeError('registered presentation bindings changed')
    return registered


def main():
    if REGISTRATION.exists() or CORPUS.exists():
        raise RuntimeError('registration and corpus must be new; existing evidence cannot be overwritten')
    original = json.loads((HERE.parent / 'phase3b' / 'corpus.v1.json').read_text())
    old = {c['id']: c for c in original['cases']}
    selections = [('P01', 'B03', True), ('P03', 'B01', False),
                  ('V01', 'F03', True), ('D01', 'F01', True), ('D02', 'F02', False),
                  ('N01', 'D01', True), ('N02', 'E01', False),
                  ('R01', 'A01', True), ('R02', 'C01', True), ('R03', 'I01', True)]
    cases = []
    for case_id, source, repeat in selections:
        case = deepcopy(old[source])
        case.update(id=case_id, source_case_id=source, repeat=repeat)
        cases.append(case)
    quarter = deepcopy(cases[0])
    quarter.update(id='P02', source_case_id=None, message='I ate a quarter of the eggs', repeat=False)
    quarter['expected']['claims'][0]['quantity']['value'] = '0.25'
    cases.insert(1, quarter)
    alias = deepcopy(next(c for c in cases if c['id'] == 'V01'))
    alias.update(id='V02', source_case_id=None, message='I ate 2 quarter pieces of sweet potato', repeat=False)
    cases.insert(5, alias)
    fixture, worlds = build_fixtures()
    try:
        prior = json.loads((HERE.parent / 'phase3c/results/gpt-5.6-luna-high.json').read_text())
        views = {k: build_semantic_report_world(w) for k, w in worlds.items()}
        if views != prior['worlds'] or digest(WHOLE_MESSAGE_REPORT_PROMPT) != prior['prompt_sha256'] or digest(WHOLE_MESSAGE_REPORT_SCHEMA) != prior['schema_sha256']:
            raise RuntimeError('Phase 3C prompt/schema/worlds changed')
        for case in cases:
            world = worlds[case['world']]
            proposal = validate_whole_message_report(oracle_proposal(case, world), views[case['world']])
            validated = validate_report_claims(world, BoundSemanticReport(world, proposal))
            case['expected']['authority_facts'] = [dict(food=f.candidate.canonical_name, authority=f.authority,
                                                       official_servings=str(f.official_servings) if f.official_servings is not None else None)
                                                    for f in validated.accepted]
        corpus = dict(version=1, phase='3D', repetitions=3, cases=cases)
        CORPUS.write_text(json.dumps(corpus, indent=2) + '\n')
        registration = dict(registered_at=datetime.now(timezone.utc).isoformat(),
                            alias_comparison_version=1, protocol_file='PROTOCOL.md',
                            corpus_file_sha256=hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
                            prompt_sha256=digest(WHOLE_MESSAGE_REPORT_PROMPT), schema_sha256=digest(WHOLE_MESSAGE_REPORT_SCHEMA),
                            source_hashes=source_hashes(), worlds=views,
                            presentation_metadata={k: metadata(w) for k, w in worlds.items()},
                            models=['openai/gpt-5.6-luna', 'openai/gpt-6-luna'], thinking='high',
                            openclaw_version='2026.9.6', cases=12, attempts_per_model=26, production_changes=False)
        REGISTRATION.write_text(json.dumps(registration, indent=2) + '\n')
        print(json.dumps({k: v for k, v in registration.items() if k not in ('source_hashes', 'worlds', 'presentation_metadata')}, indent=2))
    finally:
        fixture.doCleanups()


if __name__ == '__main__':
    main()
