"""Copied-state migration, incident replay and opt-in GPT-6 Luna/high acceptance.

The source is opened mode=ro and backed up. All handlers use copies and an
in-memory sender. This script never constructs a production runtime or sender.
"""
from __future__ import annotations

from tests.catalog_plan_fixture import pin_fixture_plan

import argparse
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys
import subprocess
from unittest.mock import patch

from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.fdmealplanner.catalog import NutritionCatalogError
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore, ReportConfirmationConfig
from nutrition_optimizer.meal_report_pilot import SemanticReportPilotConfig
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, PILOT_MODEL_REF
from nutrition_optimizer.semantic_continuation import SemanticContinuationConfig
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_semantic_continuation import Runner, context, food, target, turn, initial
from tests.test_whole_message_report import report, claim


CHAT='offline-shared-continuation-acceptance'
NOW=datetime.fromisoformat('2026-10-15T15:40:00+00:00')
MESSAGES=['I had the recommended amount of eggs and 2 sausages',
          'what is availability', 'what are the options', 'what is available',
          'which ones are there', 'what did you mean', 'what sausage options do you have',
          'it was turkey sausage I think', 'I checked, it was the vegan patties',
          'Actually I only had half the recommended eggs']


def snapshot(con):
    return {t:([r[1] for r in con.execute('pragma table_info("'+t+'")')],
        sorted([tuple(r) for r in con.execute('select * from "'+t+'"')],key=repr))
        for (t,) in con.execute("select name from sqlite_master where type='table'")}


def backup(source,destination):
    with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(destination) as dest:
        src.backup(dest)


def replay(path,live=False,at=NOW):
    sends=[]
    clock=NutritionApplicationClock(lambda:at)
    runner=Runner(initial)
    def capture_runner(command, **kwargs):
        result = subprocess.run(command, **kwargs)
        params = json.loads(command[-1])['args']
        try:
            envelope = json.loads(result.stdout)
            details = envelope.get('output', {}).get('details', {})
        except (ValueError, AttributeError):
            details = {}
        with (path.parent/'synthetic-model-output.jsonl').open('a') as output:
            output.write(json.dumps({'user_message':json.loads(params['input'])['user_message'],
                'returncode':result.returncode,'model':details.get('model'), 'provider':details.get('provider'),
                'decision':details.get('json')}, ensure_ascii=False)+'\n')
        return result
    delegate=(OpenClawWholeMessageReportInterpreter.from_env(model_ref=PILOT_MODEL_REF,runner=capture_runner) if live
              else OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=runner,model_ref=PILOT_MODEL_REF))
    class Interpreter:
        calls=0
        def interpret_bound(self,*args):raise AssertionError('old pilot reached')
        def interpret_continuation(self,world,text):
            self.calls+=1
            if not live:
                c=context(world.semantic)
                if self.calls==1:runner.payload=initial
                elif self.calls<=7:
                    runner.payload=lambda w:turn('information',context(w),target=target(context(w),'sausages'),candidates=[food(context(w),n)['food_id'] for n in ('Chicken Breakfast Sausage','Vegan Sausage Patties')])
                elif self.calls==8:
                    r=report(unresolved=[dict(reference_text='turkey sausage',reason='unrecognized_reference',candidate_ids=[],quantity=None,target_draft_fact_id=target(c,'sausages'))])
                    runner.payload=turn('clarification',c,r)
                elif self.calls==9:
                    r=report(claim(food(c,'Vegan Sausage Patties')['food_id'],'vegan patties','count',value='2',text='2 sausages',target_draft_fact_id=target(c,'turkey sausage'),operation='correction'))
                    runner.payload=turn('correction',c,r)
                else:
                    r=report(claim(food(c,'Scrambled Eggs')['food_id'],'eggs','fraction_of_recommended',value='0.5',plan_item_id='item_3',operation='correction',target_draft_fact_id=target(c,'Scrambled Eggs')))
                    runner.payload=turn('proposal_revision',c,r,proposal=c['proposal_id'])
            return delegate.interpret_continuation(world,text)
    interpreter=Interpreter()
    class Legacy:
        def interpret_report_routing(self,*args):raise AssertionError('narrow routing reached')
        def interpret(self,*args):raise AssertionError('legacy interpretation reached')
    class Sender:
        def send_text(self,chat,message):
            assert chat==CHAT
            sends.append(message)
    results=[]
    with OfficialNutritionCatalog(path) as cat:
        baseline=cat._connection.execute('select count(*) from accepted_intake_entries').fetchone()[0]
    def send(text,guid):
        handler=MessageScopedMealReportMessageHandler(Sender(),ApplicationMessagingConfig(expected_chat_guid=CHAT),Legacy(),
            catalog_path=path,clock=clock,pilot_config=SemanticReportPilotConfig(True,CHAT),pilot_interpreter=interpreter,
            confirmation_config=ReportConfirmationConfig(True,CHAT),continuation_config=SemanticContinuationConfig(True,CHAT))
        handler.handle(IncomingMessage(guid,text,None,CHAT,False))
    stable=None
    original_quantity=None
    for i,text in enumerate(MESSAGES):
        send(text,f'acceptance-{i}')
        with OfficialNutritionCatalog(path,read_only=True) as cat:
            state=DurableMealState(cat);drafts=state.list_active_meal_report_drafts(CHAT)
            entry=dict(index=i,user=text,reply=sends[-1],drafts=[dict(id=d.draft_id,revision=d.revision,scope=d.report_scope,
                facts=[dict(id=f.fact_id,reference=f.food_text,quantity=f.quantity_text,identity=f.identity_status) for f in d.unplanned_items],
                questions=[q.reason for q in d.clarifications]) for d in drafts],proposals=[dict(id=p.proposal_revision_id,revision=p.revision,text=p.confirmation_text) for p in MealReportProposalStore(state).pending(CHAT)])
            results.append(entry)
            assert cat._connection.execute('select count(*) from accepted_intake_entries').fetchone()[0]==baseline,entry
            if i==0:
                d=next(d for d in drafts if d.persisted_plan.meal_slot=='breakfast')
                stable=d.unplanned_items[0].fact_id
                original_quantity=d.unplanned_items[0].quantity_text
                assert d.report_scope=='complete' and d.planned_items[0].official_servings==2,entry
            if 1<=i<=6:
                assert 'Chicken Breakfast Sausage' in sends[-1] and 'Vegan Sausage Patties' in sends[-1],entry
                assert 'Anything else' not in sends[-1],entry
            if i==7:
                d=next(d for d in drafts if d.persisted_plan.meal_slot=='breakfast')
                assert len(d.unplanned_items)==1 and d.unplanned_items[0].fact_id==stable,entry
                assert 'turkey' in d.unplanned_items[0].food_text.lower() and d.unplanned_items[0].quantity_text==original_quantity,entry
                assert len(d.clarifications)==1 and d.report_scope=='complete',entry
                assert not entry['proposals'] and 'not in' in sends[-1] and 'Anything else' not in sends[-1],entry
            if i==8:assert len(entry['proposals'])==1,entry
            if i==9:assert entry['proposals'][0]['revision']==1 and '4 oz Scrambled Eggs' in sends[-1],entry
    calls=interpreter.calls
    send('yes','acceptance-yes')
    send('yes','acceptance-yes')
    with OfficialNutritionCatalog(path,read_only=True) as cat:
        state=DurableMealState(cat);application=state.load_applied_meal_report('acceptance-yes')
        assert application is not None
        rows=cat._connection.execute("select official_servings from accepted_intake_entries where source_event_id='acceptance-yes'").fetchall()
        assert sorted(r[0] for r in rows)==['1.000','2'] or sorted(__import__('decimal').Decimal(r[0]) for r in rows)==[1,2]
        assert len(rows)==2 and interpreter.calls==calls
        assert not cat._connection.execute('pragma foreign_key_check').fetchall()
        assert cat._connection.execute('pragma integrity_check').fetchone()[0]=='ok'
        receipts=[dict(r) for r in cat._connection.execute('select * from meal_report_continuation_events')]
    return dict(passed=True,live=live,model=PILOT_MODEL_REF,thinking='high',semantic_calls=calls,turns=results,
        no_model_on_yes=True,intake_only_after_yes=True,exact_intake_rows=len(rows),receipts=receipts,sends=sends)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--synthetic-live',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.synthetic_live:
        # Build from repository-owned synthetic fixtures only. No production data
        # or production copy is opened, read, or supplied to the live model.
        from tests.test_meal_report_world import MealReportWorldTests, DAY, T0, menu_food
        from tests.test_food_resolution import mapped, menu_day
        from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
        from decimal import Decimal
        fixture=MealReportWorldTests();fixture.setUp()
        try:
            fixture.catalog.synchronize_fd_refresh(mapped(
                menu_day(DAY,1,'Breakfast',((menu_food(101,'Cinnamon Rolls'),'Bakery'),
                    (menu_food(102,'Scrambled Eggs',quantity='4',unit='Ounce'),'Grill'),
                    (menu_food(103,'Sweet Potato Tater Tots',quantity='3',unit='Ounce'),'Grill'),
                    (menu_food(104,'Chicken Breakfast Sausage',quantity='3',unit='Ounce'),'Grill'),
                    (menu_food(106,'Vegan Sausage Patties'),'Plant Based'))),
                menu_day(DAY,2,'Lunch',((menu_food(201,'Lunch Rice'),'Lunch'),))),
                requested_start=DAY,requested_end=DAY,observed_at=T0)
            fixture.state.save_meal_plan(pin_fixture_plan(fixture.state, MealPlan(DAY,1,tuple(PlannedMealItem(fixture.resolved(name),Decimal('2'),display)
                for name,display in [('Cinnamon Rolls','2 cinnamon rolls'),('Sweet Potato Tater Tots','about 2 fist-sized portions'),('Scrambled Eggs','about 2 baseball-sized portions')]))),created_at=T0)
            fixture.state.save_meal_plan(pin_fixture_plan(fixture.state, MealPlan(DAY,2,(PlannedMealItem(fixture.resolved('Lunch Rice',meal=2),Decimal('1'),'1 rice'),))),created_at=T0)
            synthetic=args.output/'synthetic-live.sqlite3';backup(fixture.catalog.path,synthetic)
        finally:fixture.doCleanups()
        output={}
        try:output['synthetic_live']=replay(synthetic,live=True,at=T0+__import__('datetime').timedelta(hours=1))
        finally:(args.output/'results.json').write_text(json.dumps(output,indent=2,default=str))
        print(json.dumps({'synthetic_live':{k:v for k,v in output['synthetic_live'].items() if k not in {'turns','receipts','sends'}}},indent=2))
        return
    if args.source is None:
        parser.error('--source is required for local copied-state rehearsal')
    migrated=args.output/'migrated.sqlite3';failure=args.output/'migration-failure.sqlite3' 
    backup(args.source,migrated);backup(args.source,failure)
    with sqlite3.connect(migrated) as con:before=snapshot(con);version=con.execute('pragma user_version').fetchone()[0]
    assert version in (16,17)
    import nutrition_optimizer.continuation_schema as availability
    original=availability.migrate_continuity_v18
    def fail(con):
        original(con)
        raise sqlite3.IntegrityError('injected v17 migration failure')
    with patch.object(availability,'migrate_continuity_v18',side_effect=fail):
        try:OfficialNutritionCatalog(failure)
        except NutritionCatalogError:pass
        else:raise AssertionError('migration failure did not fire')
    with sqlite3.connect(failure) as con:
        assert con.execute('pragma user_version').fetchone()[0]==version and snapshot(con)==before
    with OfficialNutritionCatalog(migrated) as cat:
        con=cat._connection
        for t,(columns,rows) in before.items():
            actual=sorted([tuple(r) for r in con.execute('select '+','.join('"'+c+'"' for c in columns)+' from "'+t+'"')],key=repr)
            assert actual==rows,t
        assert con.execute('pragma user_version').fetchone()[0]==18
        assert con.execute('pragma integrity_check').fetchone()[0]=='ok' and not con.execute('pragma foreign_key_check').fetchall()
    output=dict(migration=dict(from_version=version,to_version=18,old_tables_preserved=len(before),failure_rollback=True))
    try:
        copied=args.output/'deterministic-replay.sqlite3';backup(migrated,copied)
        output['deterministic']=replay(copied)
    finally:
        (args.output/'results.json').write_text(json.dumps(output,indent=2,default=str))
    print(json.dumps({k:({j:v for j,v in value.items() if j not in {'turns','receipts','sends'}}) for k,value in output.items()},indent=2))


if __name__=='__main__':main()
