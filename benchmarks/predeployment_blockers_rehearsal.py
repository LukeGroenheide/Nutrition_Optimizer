"""Synthetic-only legacy proposal and post-release state recovery evidence."""
import argparse
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
from datetime import datetime

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
from nutrition_optimizer.durable_formats import preflight


def archival_proposal(out):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    old=out/'ac067f9';old.mkdir(mode=0o700)
    repository=Path(__file__).resolve().parents[1]
    data=subprocess.check_output(['git','-C',str(repository),'archive','ac067f9','src','tests'])
    with tarfile.open(fileobj=io.BytesIO(data)) as files:files.extractall(old,filter='data')
    destination=out/'archival-frozen.sqlite3'
    code='''import json,sqlite3,sys
from tests.test_meal_report_proposal import ProposalTests
f=ProposalTests();f.setUp()
try:
 f.send('report','old-report')
 proposal=f.proposal()
 with sqlite3.connect(sys.argv[1]) as target:f.f.catalog._connection.backup(target)
 print(json.dumps(dict(revision=proposal.proposal_revision_id,chat=proposal.chat_guid,clock=f.f.clock.now().isoformat(),payload=proposal.payload_json,text=proposal.confirmation_text)))
finally:f.doCleanups()
'''
    result=json.loads(subprocess.check_output([sys.executable,'-B','-c',code,str(destination)],cwd='/tmp',
        env=dict(os.environ,PYTHONPATH=str(old/'src')+os.pathsep+str(old)),text=True))
    with OfficialNutritionCatalog(destination) as cat:
        state=DurableMealState(cat);store=MealReportProposalStore(state)
        proposal=store.load(result['revision'])
        assert proposal.payload_json==result['payload'] and proposal.confirmation_text==result['text']
        clock=NutritionApplicationClock(lambda:datetime.fromisoformat(result['clock']))
        response=store.respond(chat_guid=result['chat'],user_text='yes',source_event_id='new-reader-approval',clock=clock,calendar=None)
        assert response.application is not None and len(response.application.accepted_intake_entries)==1
        store.respond(chat_guid=result['chat'],user_text='yes',source_event_id='new-reader-approval',clock=clock,calendar=None)
        assert store.load(proposal.proposal_revision_id).payload_json==result['payload']
        assert store.load(proposal.proposal_revision_id).confirmation_text==result['text']
        assert len(state.get_daily_intake(clock.now().date()))==1
        assert not cat._connection.execute('PRAGMA foreign_key_check').fetchall()
        evidence=dict(passed=True,created_by='ac067f9',read_and_confirmed_by='candidate',
            old_payload_and_text_unchanged=True,old_yes_commits_once=True,semantic_calls_on_yes=0,
            formats=preflight(cat._connection),schema=cat._connection.execute('PRAGMA user_version').fetchone()[0],
            real_model_calls=0,live_messages=0,all_inputs_synthetic=True)
    (out/'results.json').write_text(json.dumps(evidence,indent=2)+'\n')
    return evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(archival_proposal(args.output),indent=2))
