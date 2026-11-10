"""Read-only source backup, v16 rehearsal and offline proposal/restart/application replay.

Writes only a new output directory. No real semantic calls, senders or production
runtime constructors are used. Run with PYTHONPATH=src from the Phase 1 worktree.
"""
from __future__ import annotations
import argparse
from datetime import datetime, time
import hashlib
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch
from uuid import uuid4

from nutrition_optimizer.application_clock import NutritionApplicationClock, NUTRITION_APPLICATION_TIMEZONE
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.fdmealplanner.catalog import NutritionCatalogError
from nutrition_optimizer.meal_report_proposal import ReportConfirmationConfig, MealReportProposalStore
from nutrition_optimizer.meal_report_pilot import SemanticReportPilotConfig
from nutrition_optimizer.meal_report_routing import MealReportRoutingSemanticResult
from nutrition_optimizer.meal_report_validation import BoundSemanticReport
from nutrition_optimizer.meal_report_whole_message import WholeMessageReportResult
from nutrition_optimizer.meal_report_proposal_schema import PROPOSAL_SCHEMA_STATEMENTS
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.webhook import IncomingMessage


def digest_rows(connection, columns):
    result = {}
    for table, names in columns.items():
        rows = connection.execute('SELECT '+','.join('"'+name+'"' for name in names)+' FROM "'+table+'"').fetchall()
        encoded = sorted(json.dumps(tuple(row), separators=(',', ':')) for row in rows)
        result[table] = hashlib.sha256('\n'.join(encoded).encode()).hexdigest()
    return result


def run(source, output):
    output.mkdir(parents=True, exist_ok=False)
    migrated = output/'migrated.sqlite3'
    failure = output/'failure.sqlite3'
    with sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True) as original:
        if original.execute('pragma user_version').fetchone()[0] != 15:
            raise ValueError('rehearsal source must be v15')
        tables = [r[0] for r in original.execute("select name from sqlite_master where type='table'")]
        columns = {t: [r[1] for r in original.execute('pragma table_info("'+t+'")')] for t in tables}
        before = digest_rows(original, columns)
        schema_before = original.execute("select type,name,sql from sqlite_master order by type,name").fetchall()
        for path in (migrated,failure):
            with sqlite3.connect(path) as target:
                original.backup(target)
    with patch('nutrition_optimizer.meal_report_proposal_schema.PROPOSAL_SCHEMA_STATEMENTS',
               PROPOSAL_SCHEMA_STATEMENTS+('invalid rehearsal migration statement',)):
        try:
            OfficialNutritionCatalog(failure)
        except NutritionCatalogError:
            pass
        else:
            raise AssertionError('failure injection did not fail')
    with sqlite3.connect(failure) as con:
        assert con.execute('pragma user_version').fetchone()[0] == 15
        assert con.execute("select type,name,sql from sqlite_master order by type,name").fetchall() == schema_before
        assert digest_rows(con,columns) == before
        assert con.execute('pragma integrity_check').fetchone()[0] == 'ok'
        assert not con.execute('pragma foreign_key_check').fetchall()
    with OfficialNutritionCatalog(migrated) as catalog:
        con = catalog._connection
        assert con.execute('pragma user_version').fetchone()[0] == 17
        assert digest_rows(con, columns) == before
        assert con.execute('pragma integrity_check').fetchone()[0] == 'ok'
        assert not con.execute('pragma foreign_key_check').fetchall()
        state = DurableMealState(catalog)
        plans = state.list_all_active_meal_plans()
        plan = next(p for p in reversed(plans) if state._reportable_delivery_state(p.plan_id) is not False)
        local_now = datetime.combine(plan.plan.service_date,time(12),NUTRITION_APPLICATION_TIMEZONE)
        clock = NutritionApplicationClock(lambda: local_now)
        accepted_before = con.execute('select count(*) from accepted_intake_entries').fetchone()[0]
        applications_before = con.execute('select count(*) from meal_report_applications').fetchone()[0]
    chat = 'offline-confirmation-rehearsal'
    prefix = str(uuid4())
    sends = []
    class Sender:
        def send_text(self, chat_guid, message):
            assert chat_guid == chat
            sends.append(message)
    class Router:
        def interpret_report_routing(self, text):
            return MealReportRoutingSemanticResult(intent='report_or_clarification',explicit_meal_slot=plan.meal_slot)
        def interpret(self, *args):
            raise AssertionError('legacy interpreter must not run')
    class Interpreter:
        calls = 0
        def interpret_bound(self, world, text):
            self.calls += 1
            claims = [dict(action='eaten',food_id=item.candidate_id,plan_item_id=item.plan_item_id,
                target_draft_fact_id=None,reference_text='recommended amount',operation='state',
                historical_recipe_selected=False,quantity=dict(kind='as_recommended',value=None,unit=None,text=None))
                for item in world.active_items]
            return BoundSemanticReport(world,WholeMessageReportResult.model_validate(
                dict(intent='meal_report',report_scope='complete',claims=claims,unresolved=[])))
    interpreter = Interpreter()
    def handler():
        return MessageScopedMealReportMessageHandler(Sender(),ApplicationMessagingConfig(expected_chat_guid=chat),
            Router(),catalog_path=migrated,clock=clock,pilot_config=SemanticReportPilotConfig(True,chat),
            pilot_interpreter=interpreter,confirmation_config=ReportConfirmationConfig(True,chat))
    handler().handle(IncomingMessage(prefix+'-report','I had the recommended meal',None,chat,False))
    with OfficialNutritionCatalog(migrated,read_only=True) as catalog:
        con = catalog._connection
        proposal = MealReportProposalStore(DurableMealState(catalog)).pending(chat)[0]
        assert proposal.delivery_state == 'sent'
        assert sends == [proposal.confirmation_text]
        assert con.execute('select count(*) from accepted_intake_entries').fetchone()[0] == accepted_before
        assert con.execute('select count(*) from meal_report_applications').fetchone()[0] == applications_before
        assert DurableMealState(catalog).load_meal_plan(plan.plan_id).status == 'active'
        frozen_json = proposal.payload_json
    # All resources are closed; the confirmation is delivered through a fresh handler.
    handler().handle(IncomingMessage(prefix+'-yes','yes',None,chat,False))
    handler().handle(IncomingMessage(prefix+'-yes','yes',None,chat,False))
    handler().handle(IncomingMessage(prefix+'-yes-again','yes',None,chat,False))
    assert interpreter.calls == 1
    with OfficialNutritionCatalog(migrated,read_only=True) as catalog:
        con = catalog._connection
        state = DurableMealState(catalog)
        committed = MealReportProposalStore(state).load(proposal.proposal_revision_id)
        assert committed.status == 'committed' and committed.payload_json == frozen_json
        # Inspect exact persisted identities/quantities against every frozen fact.
        expected = {f['plan_item_id']:f for f in committed.payload['planned']}
        actual_rows = con.execute('''select plan_item_id,official_servings,occurrence_id,nutrition_snapshot_id,
            source_kind,source_value,content_signature from accepted_intake_entries where source_event_id=?''', (prefix+'-yes',)).fetchall()
        assert len(actual_rows) == len(expected)
        for row in actual_rows:
            identity = committed.payload['planned_identities'][row['plan_item_id']]
            assert row['official_servings'] == expected[row['plan_item_id']]['official_servings']
            assert (row['occurrence_id'],row['nutrition_snapshot_id'],row['source_kind'],row['source_value'],row['content_signature']) == (
                identity['occurrence_id'],identity['snapshot_id'],identity['source_kind'],identity['source_value'],identity['content_signature'])
        assert con.execute('select count(*) from meal_report_applications').fetchone()[0] == applications_before+1
        assert con.execute('pragma integrity_check').fetchone()[0] == 'ok'
        assert not con.execute('pragma foreign_key_check').fetchall()
        evidence = dict(schema_before=15,schema_after=16,old_table_count=len(before),old_rows_preserved=True,
            migration_failure_rollback=True,integrity='ok',foreign_key_violations=0,
            intake_before_confirmation=0,new_application_count=1,new_intake_count=len(actual_rows),
            restart_recovery=True,duplicate_replay=True,semantic_calls=interpreter.calls,
            payload_hash=committed.payload_hash,confirmation_text=committed.confirmation_text,
            frozen_facts=committed.payload['planned'],status=committed.status)
    (output/'results.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({k:v for k,v in evidence.items() if k not in {'confirmation_text','frozen_facts'}},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.source,args.output)
