"""Read-only codec preflight; SQL schema alone is not a reader contract."""
import argparse
import json
import sqlite3
from pathlib import Path


SUPPORTED_FORMATS = {
    'binding': frozenset({1,2,3}),
    'proposal': frozenset({1}),
    'quantity_evidence': frozenset({1,2}),
    'quantity_display': frozenset({'legacy','reportable_units_v2','quantity_evidence_v3','quantity_evidence_mixed_v4'}),
    'consumption_kind': frozenset({'meal','shake'}),
    'calibration_scope': frozenset({1,2}),
}


class UnsupportedDurableFormatError(ValueError):
    pass


def inventory(connection):
    found={family:set() for family in SUPPORTED_FORMATS}
    tables={row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    def binding(text):
        value=json.loads(text)['payload']
        found['binding'].add(value['format_version'])
        calibration=value.get('calibration')
        if calibration:
            found['calibration_scope'].add(2 if 'scope_policy' in calibration else 1)
    def evidence(text):
        if text is not None:
            found['quantity_evidence'].add(json.loads(text)['version'])
    if 'meal_plan_item_presentation_bindings' in tables:
        for row in connection.execute('SELECT binding_json FROM meal_plan_item_presentation_bindings'):
            binding(row[0])
    if 'meal_report_proposals' in tables:
        for row in connection.execute('SELECT payload_json FROM meal_report_proposals'):
            value=json.loads(row[0]);found['proposal'].add(value['version'])
            found['quantity_display'].add(value.get('quantity_display_policy') or 'legacy')
            found['consumption_kind'].add(value.get('consumption_kind','meal'))
            for text in value.get('presentation_bindings',{}).values():
                if text is not None:binding(text)
            for fact in value.get('planned',[])+value.get('additional',[]):
                evidence(fact.get('quantity_evidence_json'))
    for table in ('meal_report_draft_planned_items','meal_report_draft_unplanned_items',
                  'meal_report_draft_planned_item_history','meal_report_draft_unplanned_item_history',
                  'accepted_intake_entries'):
        if table in tables and 'quantity_evidence_json' in {r[1] for r in connection.execute(f'PRAGMA table_info({table})')}:
            for row in connection.execute(f'SELECT DISTINCT quantity_evidence_json FROM {table} WHERE quantity_evidence_json IS NOT NULL'):
                evidence(row[0])
    return found


def preflight(connection, supported=None):
    supported=SUPPORTED_FORMATS if supported is None else supported
    try:
        found=inventory(connection)
        missing={family:sorted(versions-set(supported.get(family,())),key=str)
                 for family,versions in found.items() if versions-set(supported.get(family,()))}
    except (KeyError,TypeError,ValueError) as error:
        raise UnsupportedDurableFormatError('durable-format preflight: malformed codec envelope') from error
    if missing:
        raise UnsupportedDurableFormatError('durable-format preflight: unsupported reader capabilities '+json.dumps(missing,sort_keys=True))
    return {family:sorted(versions,key=str) for family,versions in found.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog',type=Path)
    args=parser.parse_args()
    with sqlite3.connect(args.catalog.resolve().as_uri()+'?mode=ro',uri=True) as connection:
        print(json.dumps(dict(schema=connection.execute('PRAGMA user_version').fetchone()[0],formats=preflight(connection)),sort_keys=True))


if __name__=='__main__':
    main()
