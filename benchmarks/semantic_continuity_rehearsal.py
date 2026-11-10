"""v18 copied-state rehearsal and opt-in Luna/high acceptance on synthetic state.

These modes cannot combine. Production-derived state never reaches a model.
Every sender records text in memory. No service or production runtime is used.
"""
from __future__ import annotations

from tests.catalog_plan_fixture import pin_fixture_plan

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.fdmealplanner.catalog import NutritionCatalogError
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, PILOT_MODEL_REF
from nutrition_optimizer.meal_report import MealPlan, PlannedMealItem
from tests.test_semantic_continuity import ContinuityFixture,CATEGORIES
from tests.test_meal_report_world import CHAT,DAY,T0,menu_food
from tests.test_food_resolution import mapped,menu_day
import semantic_continuation_rehearsal as previous


def synthetic_turn(fixture,text,guid,output,recoveries):
    """Observe failures, prove no business mutation, then simulate one user retry."""
    bookkeeping={'meal_report_message_events','meal_report_continuation_events',
                 'meal_report_continuation_admissions','meal_report_continuation_diagnostics','confirmation_ingress'}
    def business():
        return {t:v for t,v in previous.snapshot(fixture.f.catalog._connection).items() if t not in bookkeeping}
    for attempt in range(2):
        source=guid if attempt==0 else guid+'-explicit-retry'
        before=business();reply=fixture.send(text,source)
        diagnostic=fixture.f.catalog._connection.execute(
            'SELECT category,error_code FROM meal_report_continuation_diagnostics WHERE source_event_id=?',(source,)).fetchone()
        if diagnostic is None:
            receipt=fixture.f.catalog._connection.execute('SELECT decision_json FROM meal_report_continuation_events WHERE source_event_id=?',(source,)).fetchone()
            assert receipt is not None,'no successful typed receipt for acceptance turn'
            assert json.loads(receipt[0])['decision']['intent']!='unresolved','clear acceptance turn was not interpreted'
            return reply
        assert diagnostic[0]=='model_not_completed',('semantic acceptance rejected',source,tuple(diagnostic))
        assert business()==before,'runtime failure changed business state'
        assert not fixture.f.catalog._connection.execute('SELECT 1 FROM meal_report_continuation_admissions').fetchone()
        record={'source_event_id':source,'category':diagnostic[0],'code':diagnostic[1],
                'reply':reply,'business_state_unchanged':True,'explicit_new_guid_retry':attempt==0}
        recoveries.append(record)
        with (output/'runtime-recoveries.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
    raise AssertionError('two consecutive upstream failures; semantic acceptance incomplete')


def copied(source, output):
    import nutrition_optimizer.continuation_schema as schema
    migrated=output/'migrated.sqlite3';failure=output/'migration-failure.sqlite3'
    previous.backup(source,migrated);previous.backup(source,failure)
    with sqlite3.connect(migrated) as con:
        before=previous.snapshot(con);version=con.execute('pragma user_version').fetchone()[0]
    assert version in (16,17)
    original=schema.migrate_continuity_v18
    def fail(con):
        original(con)
        raise sqlite3.IntegrityError('injected v18 failure')
    with patch.object(schema,'migrate_continuity_v18',side_effect=fail):
        try:OfficialNutritionCatalog(failure)
        except NutritionCatalogError:pass
        else:raise AssertionError('migration should fail')
    with sqlite3.connect(failure) as con:
        assert con.execute('pragma user_version').fetchone()[0]==version and previous.snapshot(con)==before
    with OfficialNutritionCatalog(migrated) as cat:
        con=cat._connection
        for table,(columns,rows) in before.items():
            actual=sorted([tuple(r) for r in con.execute('SELECT '+','.join('"'+c+'"' for c in columns)+' FROM "'+table+'"')],key=repr)
            assert actual==rows,table
        assert con.execute('pragma user_version').fetchone()[0]==18
        assert con.execute('pragma integrity_check').fetchone()[0]=='ok' and not con.execute('pragma foreign_key_check').fetchall()
    replay=output/'copied-replay.sqlite3';previous.backup(migrated,replay)
    # Explicit forensic case, never a production sole-draft selection policy.
    with sqlite3.connect(replay) as con:
        row=con.execute("SELECT chat_guid FROM meal_report_drafts WHERE draft_id='0501602c-2a48-4cd5-b58d-299cfe7bc236'").fetchone()
        if row:previous.CHAT=row[0]
    result=previous.replay(replay)
    return dict(migration=dict(from_version=version,to_version=18,old_tables_preserved=len(before),failure_rollback=True),
                replay={k:v for k,v in result.items() if k!='receipts'})


def live(output):
    fixture=ContinuityFixture();fixture.setUp()
    calls=[];turns=[];recoveries=[]
    original_run=subprocess.run
    def capture(command,**kwargs):
        result=original_run(command,**kwargs)
        params=json.loads(command[-1])['args']
        try:envelope=json.loads(result.stdout)
        except ValueError:envelope={'unparseable':True}
        record={'input':json.loads(params['input']),'output':envelope,'returncode':result.returncode}
        with (output/'synthetic-model-output.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        calls.append(record)
        return result
    fixture.interpreter=OpenClawWholeMessageReportInterpreter(runner=capture,model_ref=PILOT_MODEL_REF)
    def send(text,guid):
        reply=synthetic_turn(fixture,text,guid,output,recoveries)
        drafts=fixture.state.list_active_meal_report_drafts(CHAT)
        proposals=fixture.store.pending(CHAT)
        record={'guid':guid,'user':text,'reply':reply,'drafts':[dict(id=d.draft_id,revision=d.revision,
            facts=[dict(id=f.fact_id,wording=f.food_text,quantity=f.quantity_text,identity=f.identity_status,amount=f.quantity_status) for f in d.unplanned_items],
            questions=[dict(fact=q.fact_key,dimension=q.dimension,choices=len(q.candidate_keys)) for q in d.clarifications]) for d in drafts],
            'proposals':[dict(id=p.proposal_revision_id,revision=p.revision,text=p.confirmation_text) for p in proposals]}
        turns.append(record)
        (output/'synthetic-turns.json').write_text(json.dumps(turns,indent=2)+'\n')
        assert not fixture.f.intake(),'intake before confirmation'
        return reply,drafts,proposals
    try:
        labels={'sausage':'sausages','bread':'bread rolls','soup':'soups','potatoes':'potato portions',
                'chicken':'chicken pieces','vegetables':'vegetable portions','beverages':'juices'}
        initial='For breakfast I had the recommended amount of eggs, '+', '.join('2 '+v for v in labels.values())+'. That is my whole report.'
        reply,drafts,proposals=send(initial,'live-initial')
        assert len(drafts)==1 and not proposals
        draft=drafts[0];assert len(draft.unplanned_items)==7 and len(draft.clarifications)==7
        assert all(f.identity_status=='unresolved' for f in draft.unplanned_items)
        assert all(len(q.candidate_keys)==2 for q in draft.clarifications)
        keys={f.fact_id for f in draft.unplanned_items}
        before=draft
        reply,drafts,_=send('what is available for breakfast','live-broad')
        assert drafts[0]==before
        for names in CATEGORIES.values():
            for name in names:assert name in reply
        assert 'Scrambled Eggs' in reply
        for label,names in CATEGORIES.items():
            reply,drafts,_=send('Which '+labels[label]+' were available?','live-narrow-'+label)
            assert drafts[0]==before
            for name in names:assert name in reply
            for other,other_names in CATEGORIES.items():
                if other!=label:
                    for name in other_names:assert name not in reply,(label,reply)
        reply,drafts,_=send(initial,'live-restatement')
        assert {f.fact_id for f in drafts[0].unplanned_items}==keys
        assert len(drafts[0].clarifications)==7 and 'Anything else' not in reply
        # Each absent food form is deliberately outside the synthetic menu.
        absent=['turkey sausage','rye toast','mushroom soup','potato pancakes','fried chicken','raw celery','grape juice']
        correction='Correction to those same seven foods: '+', '.join(f'the {labels[k]} were {name}' for k,name in zip(CATEGORIES,absent))+'. Keep all amounts.'
        reply,drafts,_=send(correction,'live-zero-matches')
        assert {f.fact_id for f in drafts[0].unplanned_items}==keys
        assert all(f.identity_status=='unresolved' for f in drafts[0].unplanned_items)
        assert all(not q.candidate_keys for q in drafts[0].clarifications)
        identify='I checked those same seven foods. '+', '.join(f'the {labels[k]} were {names[0]}' for k,names in CATEGORIES.items())+'. Still two of each, with the same reported amounts.'
        reply,drafts,_=send(identify,'live-unique-quantity-unsupported')
        assert {f.fact_id for f in drafts[0].unplanned_items}==keys
        assert all(f.identity_status=='resolved' and f.quantity_status=='unresolved' for f in drafts[0].unplanned_items)
        assert all(q.dimension=='quantity' for q in drafts[0].clarifications)
        amounts='Correction: I ate exactly 3 ounces of each: '+', '.join(names[0] for names in CATEGORIES.values())+'. Keep the recommended eggs. That is the complete breakfast report.'
        reply,_,proposals=send(amounts,'live-quantity-correction')
        assert len(proposals)==1
        p=proposals[0];assert len(p.payload['additional'])==7
        assert all(Decimal(f['official_servings'])==1 for f in p.payload['additional'])
        addition='Add these additional foods to that proposed breakfast report: '+', '.join('one '+names[1] for names in CATEGORIES.values())+'. Keep everything already reported. That is all.'
        reply,_,proposals=send(addition,'live-additions')
        assert len(proposals)==1 and proposals[0].revision==p.revision+1
        assert len(proposals[0].payload['additional'])==14
        count=len(calls)
        fixture.send('yes','live-yes');fixture.send('yes','live-yes')
        assert len(calls)==count and len(fixture.f.intake())==15
        assert not fixture.f.catalog._connection.execute('pragma foreign_key_check').fetchall()
        return dict(passed=True,model=PILOT_MODEL_REF,thinking='high',semantic_calls=len(calls),
            categories=list(CATEGORIES),scenario_coverage=['multiple','broad','narrow','restatement','zero','unique','quantity_unresolved','correction','addition','nonrecommended'],
            stable_fact_ids_preserved=True,no_intake_before_confirmation=True,no_model_on_yes=True,exact_intake_rows=15,
            observed_runtime_failures=recoveries,turns=turns)
    finally:
        previous.backup(fixture.f.catalog.path,output/'synthetic.sqlite3')
        fixture.doCleanups()


def exact_oct15_live(output):
    """Same two live sentences, with the legacy draft and full eight-food world."""
    fixture=ContinuityFixture();fixture.setUp();calls=[];turns=[];recoveries=[]
    foods=[(menu_food(301,'Cinnamon Rolls'),'Bakery'),
        (menu_food(302,'Sweet Potato Tater Tots',quantity='3',unit='Ounce'),'Grill'),
        (menu_food(303,'Scrambled Eggs',quantity='4',unit='Ounce'),'Grill'),
        (menu_food(304,'Chicken Breakfast Sausage',quantity='3',unit='Ounce'),'Grill'),
        (menu_food(305,'Vegan Sausage Patties'),'Plant'),
        (menu_food(306,'Biscuits and Gravy',quantity='10',unit='Ounce'),'Grill'),
        (menu_food(307,"Vegan Scrambled 'Eggs'",quantity='3',unit='Ounce'),'Plant')]
    fixture.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',tuple(foods)),
        menu_day(DAY,2,'Lunch',((menu_food(401,'Lunch Rice'),'Lunch'),))),requested_start=DAY,requested_end=DAY,observed_at=T0)
    resolve=fixture.f.fixture.resolved
    fixture.f.save(PlannedMealItem(resolve('Cinnamon Rolls'),Decimal('2'),'2 cinnamon rolls'),
        PlannedMealItem(resolve('Sweet Potato Tater Tots'),Decimal('2'),'about 2 fist-sized portions'),fixture.f.eggs())
    fixture.state.save_meal_plan(pin_fixture_plan(fixture.state, MealPlan(DAY,2,(PlannedMealItem(resolve('Lunch Rice',meal=2),Decimal('1'),'1 rice'),))),created_at=T0)
    # Seed the exact item_3 egg fact and legacy clarification shape.
    before=fixture.seed_oct15();fid=before.unplanned_items[0].fact_id
    def capture(command,**kwargs):
        result=subprocess.run(command,**kwargs);params=json.loads(command[-1])['args']
        try:envelope=json.loads(result.stdout)
        except ValueError:envelope={'unparseable':True}
        record={'input':json.loads(params['input']),'output':envelope,'returncode':result.returncode}
        calls.append(record)
        with (output/'oct15-model-output.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        return result
    fixture.interpreter=OpenClawWholeMessageReportInterpreter(runner=capture,model_ref=PILOT_MODEL_REF)
    try:
        texts=['what is available for breakfast','I had recommended amount of eggs for breakfast and 2 sausages',
               'what sausage options are there','it was turkey sausage I think',
               'I checked: it was 2 chicken sausages','Actually it was exactly 3 ounces of Chicken Breakfast Sausage. Keep the recommended eggs. That is all.']
        for index,text in enumerate(texts):
            reply=synthetic_turn(fixture,text,'oct15-live-'+str(index),output,recoveries);drafts=fixture.state.list_active_meal_report_drafts(CHAT)
            proposals=fixture.store.pending(CHAT)
            turns.append(dict(user=text,reply=reply,proposal_count=len(proposals)))
            (output/'oct15-turns.json').write_text(json.dumps(turns,indent=2)+'\n')
            assert not fixture.f.intake()
            if index==0:
                assert drafts[0]==before
                for name in ['Cinnamon Rolls','Sweet Potato Tater Tots','Scrambled Eggs','Chicken Breakfast Sausage',
                             'Vegan Sausage Patties','Biscuits and Gravy',"Vegan Scrambled 'Eggs'",'Biscuit']:
                    assert name in reply,name
                assert len(calls[-1]['input']['conversation_world']['contexts'][0]['candidates'])==8
            if 1<=index<=4:
                d=drafts[0];assert len(d.unplanned_items)==1 and d.unplanned_items[0].fact_id==fid
                assert len(d.planned_items)==1 and d.planned_items[0].official_servings==2
                assert len(d.clarifications)==1 and 'Anything else' not in reply
                assert not proposals
            if index==1:
                assert d.unplanned_items[0].quantity_text=='2 sausages'
                assert len(d.clarifications[0].candidate_keys)==2
                assert 'Chicken Breakfast Sausage' in reply and 'Vegan Sausage Patties' in reply
            if index==3:assert d.unplanned_items[0].identity_status=='unresolved' and 'turkey' in d.unplanned_items[0].food_text.lower()
            if index==4:assert d.unplanned_items[0].identity_status=='resolved' and d.unplanned_items[0].quantity_status=='unresolved'
            if index==5:
                assert len(proposals)==1
                assert Decimal(proposals[0].payload['additional'][0]['official_servings'])==1
        count=len(calls);fixture.send('yes','oct15-live-yes');fixture.send('yes','oct15-live-yes')
        assert len(calls)==count and len(fixture.f.intake())==2
        return dict(passed=True,semantic_calls=count,full_breakfast_candidates=8,stable_fact_preserved=True,
            no_duplicate_clarifications=True,no_intake_before_yes=True,no_model_on_yes=True,observed_runtime_failures=recoveries,turns=turns)
    finally:
        previous.backup(fixture.f.catalog.path,output/'oct15-synthetic.sqlite3');fixture.doCleanups()


def main():
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source',type=Path);mode.add_argument('--synthetic-live',action='store_true')
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(cross_food=live(args.output),oct15=exact_oct15_live(args.output)) if args.synthetic_live else copied(args.source,args.output)
    (args.output/'results.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in {'turns','replay'}},indent=2))


if __name__=='__main__':main()
