"""Offline copied-state replay OR real Luna/high on synthetic state; never mix."""
import argparse,json,sqlite3,sys,subprocess
from pathlib import Path
from datetime import datetime,timezone
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.fdmealplanner.catalog import NutritionCatalogError
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.historical_retrieval import retrieve
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter,PILOT_MODEL_REF
from tests import test_historical_retrieval as fixtures


def snapshot(path,columns=None):
 with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as c:
  names=[r[0] for r in c.execute("select name from sqlite_master where type='table' order by name")]
  fields={t:[r[1] for r in c.execute('pragma table_info("'+t+'")')] for t in names}
  rows={t:sorted(c.execute('select '+','.join('"'+k+'"' for k in cols)+' from "'+t+'"').fetchall(),key=repr) for t,cols in (columns or fields).items()}
  return c.execute('pragma user_version').fetchone()[0],fields,rows


def backup(source,target):
 with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True) as src,sqlite3.connect(target) as dest:src.backup(dest)
 target.chmod(0o600)


def copied(source,out):
 path=out/'migrated.sqlite3';fail=out/'migration-failure.sqlite3';backup(source,path);backup(source,fail)
 before,columns,rows=snapshot(path);assert before==18
 import nutrition_optimizer.confirmation_binding as migration
 original=migration.migrate_confirmation_v19
 def inject(con):original(con);raise sqlite3.IntegrityError('injected migration failure')
 with patch.object(migration,'migrate_confirmation_v19',side_effect=inject):
  try:OfficialNutritionCatalog(fail)
  except NutritionCatalogError:pass
  else:raise AssertionError('migration failure did not roll back')
 assert snapshot(fail)==(before,columns,rows)
 with OfficialNutritionCatalog(path) as cat:
  after_rows=snapshot(path,columns)[2]
  for table,original_rows in rows.items():
   if table=='sqlite_sequence':
    assert [r for r in after_rows[table] if r[0]!='meal_report_presentations']==original_rows
    assert [r for r in after_rows[table] if r[0]=='meal_report_presentations']==[('meal_report_presentations',1)]
   else:assert after_rows[table]==original_rows,table
  c=cat._connection;assert c.execute('pragma user_version').fetchone()[0]==19
  assert c.execute('pragma integrity_check').fetchone()[0]=='ok' and not c.execute('pragma foreign_key_check').fetchall()
  state=DurableMealState(cat);store=MealReportProposalStore(state)
  p=store.load('e3a84f4d-b281-4545-83d5-c580819cc624');assert p and p.status=='awaiting_confirmation'
  old=state.load_meal_report_draft('0501602c-2a48-4cd5-b58d-299cfe7bc236')
  now=datetime.fromisoformat('2026-10-16T14:31:00+00:00');clock=NutritionApplicationClock(lambda:now)
  assert retrieve(cat,'coffee cake',now.date(),now)==()
  binding=c.execute("select receipt_source,transport_guid from meal_report_presentations where proposal_revision_id=?",(p.proposal_revision_id,)).fetchone()
  assert tuple(binding)==('legacy_binding',None),'existing exact v18 binding was not preserved'
  baseline=c.execute('select count(*) from accepted_intake_entries').fetchone()[0]
  result=store.respond(chat_guid=p.chat_guid,user_text='yes',source_event_id='copied-oct16-yes',clock=clock,calendar=None)
  assert result.application is not None
  assert store.load(p.proposal_revision_id).payload_json==p.payload_json
  assert state.load_meal_report_draft(old.draft_id)==old
  store.respond(chat_guid=p.chat_guid,user_text='yes',source_event_id='copied-oct16-yes',clock=clock,calendar=None)
  assert c.execute('select count(*) from accepted_intake_entries').fetchone()[0]==baseline+2
  assert not c.execute('pragma foreign_key_check').fetchall()
 return dict(passed=True,migration=dict(before=before,after=19,old_tables_preserved=len(rows),failure_rollback=True),
  exact_oct16_yes_commits_once=True,old_oct15_draft_untouched=True,payload_unchanged=True,
  coffee_cake_historical_matches=0,live_messages=0,real_model_calls=0,legacy_presentation_preserved=True,intentional_migration_metadata=['one exact legacy presentation binding','its SQLite sequence entry'])


def synthetic(out):
 results=[];calls=[];recoveries=[];original_run=subprocess.run
 from semantic_continuity_rehearsal import synthetic_turn
 def semantic_send(f,text,guid):return synthetic_turn(f,text,guid,out,recoveries)
 def capture(command,**kwargs):
  result=original_run(command,**kwargs)
  params=json.loads(command[-1])['args'];inputs=json.loads(params['input'])
  record=dict(input=inputs,returncode=result.returncode)
  try:record['output']=json.loads(result.stdout)
  except ValueError:record['output']={'invalid_json':True}
  calls.append(record)
  with (out/'synthetic-model-output.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
  return result
 for label,(_,first,second) in fixtures.CATEGORIES.items():
  for mode in ['unique','multiple']:
   f=fixtures.HistoricalFixture();f.setUp()
   try:
    f.interpreter=OpenClawWholeMessageReportInterpreter.from_env(model_ref=PILOT_MODEL_REF,runner=capture)
    assert f.interpreter._task.thinking=='high'
    before=len(calls);term=first if mode=='unique' else fixtures.CATEGORIES[label][0]
    text=f'I had the recommended amount of eggs and 2 {term}. That is all.'
    reply=semantic_send(f,text,f'{label}-{mode}-initial')
    if mode=='multiple':
     draft=f.draft();fact=draft.unplanned_items[0]
     assert fact.identity_status=='unresolved' and {c.name for c in fact.historical_offer.choices}=={first,second},reply
     assert len(draft.clarifications)==1
     reply=semantic_send(f,f'It was {first}. I had 2 of them; use that historical recipe for nutrition.',f'{label}-{mode}-select')
    pending=f.store.pending(fixtures.CHAT)
    if not pending:
     draft=f.draft()
     assert len(draft.clarifications)==1 and draft.clarifications[0].reason=='completion_required',reply
     assert all(x.quantity_status=='resolved' for x in draft.planned_items)
     assert all(x.identity_status=='resolved' and x.quantity_status=='resolved' for x in draft.unplanned_items)
     reply=semantic_send(f,"that's all",f'{label}-{mode}-complete')
     pending=f.store.pending(fixtures.CHAT)
    assert len(pending)==1,reply
    p=pending[0];assert not f.f.intake();assert len(p.payload['additional'])==1
    assert p.payload['planned'][0]['official_servings']=='2' or float(p.payload['planned'][0]['official_servings'])==2
    assert float(p.payload['additional'][0]['official_servings'])==2
    selected=json.loads(p.payload['additional'][0]['historical_offer']);assert selected['selected_snapshot_id'] is not None
    count=len(calls);f.send('yes',f'{label}-{mode}-yes');f.send('yes',f'{label}-{mode}-yes')
    assert len(calls)==count and len(f.f.intake())==2
    item=next(i for i in f.f.intake() if i.record.name==first)
    assert item.service_date==fixtures.DAY and item.occurrence.service_date==f.past
    assert item.meal=='breakfast' and item.occurrence.meal_period_name=='Lunch' and item.official_servings==2
    backup(f.f.catalog.path,out/f'{label}-{mode}-synthetic.sqlite3')
    row=dict(category=label,mode=mode,passed=True,semantic_calls=len(calls)-before,identity=first,official_servings=str(item.official_servings),consumption_meal=item.meal,historical_meal=item.occurrence.meal_period_name,zero_model_on_yes=True)
    results.append(row);print(json.dumps(row),flush=True)
    (out/'progress.json').write_text(json.dumps(results,indent=2)+'\n')
   finally:f.doCleanups()
 # No coffee-cake record is introduced into synthetic or copied authoritative state.
 f=fixtures.HistoricalFixture();f.setUp()
 try:
  f.interpreter=OpenClawWholeMessageReportInterpreter.from_env(model_ref=PILOT_MODEL_REF,runner=capture)
  reply=semantic_send(f,'I had the recommended amount of eggs and 1 piece of coffee cake','coffee-cake')
  fact=f.draft().unplanned_items[0];assert fact.food_text.lower()=='coffee cake' and fact.quantity_text and '1' in fact.quantity_text
  assert fact.food is None and fact.official_servings is None and not fact.historical_offer.choices
  assert not f.store.pending(fixtures.CHAT) and not f.f.intake()
  results.append(dict(category='coffee-cake-zero',passed=True))
 finally:f.doCleanups()
 f=fixtures.HistoricalFixture();f.setUp()
 try:
  f.interpreter=OpenClawWholeMessageReportInterpreter.from_env(model_ref=PILOT_MODEL_REF,runner=capture)
  reply=semantic_send(f,'I had the recommended amount of eggs and 2 Roasted Carrots. That is all.','quantity-initial')
  draft=f.draft();fact=draft.unplanned_items[0]
  assert fact.identity_status=='resolved' and fact.quantity_status=='unresolved',reply
  assert len(draft.clarifications)==1 and draft.clarifications[0].dimension=='quantity'
  assert 'Anything else' not in reply and not f.store.pending(fixtures.CHAT) and not f.f.intake()
  reply=semantic_send(f,'3 oz of those carrots','quantity-answer')
  pending=f.store.pending(fixtures.CHAT)
  if not pending:
   draft=f.draft();assert len(draft.clarifications)==1 and draft.clarifications[0].reason=='completion_required',reply
   semantic_send(f,"that's all",'quantity-complete');pending=f.store.pending(fixtures.CHAT)
  assert len(pending)==1 and float(pending[0].payload['additional'][0]['official_servings'])==1
  count=len(calls);f.send('yes','quantity-yes');assert len(calls)==count
  item=next(i for i in f.f.intake() if i.record.name=='Roasted Carrots');assert item.official_servings==1 and item.service_date==fixtures.DAY and item.meal=='breakfast'
  backup(f.f.catalog.path,out/'quantity-synthetic.sqlite3')
  results.append(dict(category='identity_quantity_independent',passed=True,zero_model_on_yes=True))
 finally:f.doCleanups()
 return dict(passed=True,model=PILOT_MODEL_REF,thinking='high',real_calls=len(calls),results=results,runtime_recoveries=recoveries)


def main():
 p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True);m.add_argument('--source',type=Path);m.add_argument('--synthetic-live',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False,mode=0o700)
 result=synthetic(a.output) if a.synthetic_live else copied(a.source,a.output)
 (a.output/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
