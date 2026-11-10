"""Copied production replay OR real Luna/high on synthetic state; never mix."""

from tests.catalog_plan_fixture import pin_fixture_plan
import argparse,json,sqlite3,subprocess,sys
import io,tarfile
from dataclasses import replace
from pathlib import Path
from datetime import datetime,timedelta
from decimal import Decimal
from fractions import Fraction
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.fdmealplanner.catalog import CATALOG_SCHEMA_VERSION
from nutrition_optimizer.durable_formats import preflight, SUPPORTED_FORMATS, UnsupportedDurableFormatError
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore,_plan_dependency,_draft_dependency,fingerprint,render_confirmation
from nutrition_optimizer.presentation_binding import PresentationBinding,freeze_presentation
from nutrition_optimizer.application_clock import NutritionApplicationClock
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter,PILOT_MODEL_REF
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.webhook import IncomingMessage,parse_webhook_event
from nutrition_optimizer.messaging.polling import parse_message_query_payload
from nutrition_optimizer.meal_report_pilot import SemanticReportPilotConfig
from nutrition_optimizer.meal_report_proposal import ReportConfirmationConfig
from nutrition_optimizer.semantic_continuation import SemanticContinuationConfig
from nutrition_optimizer.quantity_units import authoritative_decimal
from tests.test_semantic_continuation import Runner,context,turn
from tests.test_semantic_continuity import reference,decision,stable,quantity
from tests.test_meal_report_conversation import RecordingSender
from tests.test_semantic_report_pilot import LegacyInterpreter
from tests.test_reportable_quantity import QuantityFixture,UNITS,RELATIVE
from confirmation_history_rehearsal import snapshot,backup


def copied(source,out):
    copy=out/'copied-state.sqlite3';backup(source,copy);before=snapshot(copy)
    previous=out/'previous-source';previous.mkdir(mode=0o700)
    repository=Path(__file__).resolve().parents[1]
    archive=subprocess.check_output(['git','-C',str(repository),'archive','ac067f9c34b19fcc26d3836bf11aec321ca07dfd','src'])
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:files.extractall(previous,filter='data')
    # Compare old/new authority dependencies on the same copy. An already stale
    # old proposal must remain stale, not be rewritten or declared fresh.
    legacy_code="""import json,sys
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.meal_report_proposal import MealReportProposalStore,_plan_dependency,_draft_dependency,fingerprint
with OfficialNutritionCatalog(sys.argv[1],read_only=True) as cat:
 state=DurableMealState(cat);store=MealReportProposalStore(state)
 print(json.dumps({r[0]:[fingerprint(_plan_dependency(state.load_meal_plan(store.load(r[0]).plan_id))),fingerprint(_draft_dependency(state.load_active_meal_report_draft(store.load(r[0]).chat_guid,plan_id=store.load(r[0]).plan_id)))] for r in cat._connection.execute('SELECT proposal_revision_id FROM meal_report_proposals')}))
"""
    import os
    legacy=json.loads(subprocess.check_output([sys.executable,'-c',legacy_code,str(copy)],cwd='/tmp',env=dict(os.environ,PYTHONPATH=str(previous/'src')),text=True))
    with OfficialNutritionCatalog(copy) as cat:
        state=DurableMealState(cat);store=MealReportProposalStore(state)
        for row in cat._connection.execute('SELECT plan_id FROM meal_plans'):
            state.load_meal_plan(row[0])
        for row in cat._connection.execute('SELECT binding_json FROM meal_plan_item_presentation_bindings'):
            assert PresentationBinding.from_json(row[0]).to_json()==row[0]
        for row in cat._connection.execute('SELECT proposal_revision_id FROM meal_report_proposals'):
            p=store.load(row[0]);planned,additional=store._facts(p)
            plan=state.load_meal_plan(p.plan_id)
            draft=state.load_active_meal_report_draft(p.chat_guid,plan_id=p.plan_id)
            assert render_confirmation(plan,planned,additional,quantity_display_policy=p.payload.get('quantity_display_policy'))==p.confirmation_text
            assert [fingerprint(_plan_dependency(plan)),fingerprint(_draft_dependency(draft))]==legacy[p.proposal_revision_id]
    assert snapshot(copy,before[1])[2]==before[2],'Additive migration rewrote existing field values'
    assert snapshot(copy)[0]==CATALOG_SCHEMA_VERSION
    guid='2C43E0C6-2962-4478-9052-C873D46D08D6';draft='7663abea-cd71-410d-91dd-55708dbcb9e4'
    with sqlite3.connect(copy) as c:
        c.row_factory=sqlite3.Row
        event=dict(c.execute('SELECT * FROM meal_report_message_events WHERE source_event_id=?',(guid,)).fetchone())
        receipt=json.loads(c.execute('SELECT decision_json FROM meal_report_continuation_events WHERE source_event_id=?',(guid,)).fetchone()[0])
        c.execute('DELETE FROM meal_report_continuation_events WHERE source_event_id=?',(guid,))
        c.execute('DELETE FROM meal_report_message_events WHERE source_event_id=?',(guid,))
        for t in ['meal_report_draft_planned_items','meal_report_draft_unplanned_items','meal_report_draft_clarifications']:
            c.execute('DELETE FROM '+t+' WHERE draft_id=?',(draft,))
        c.execute('DELETE FROM meal_report_drafts WHERE draft_id=?',(draft,))
        c.execute('UPDATE meal_report_presentations SET interrupted_by_source_event_id=NULL WHERE interrupted_by_source_event_id=?',(guid,))
    chat=event['chat_guid'];sender=RecordingSender();legacy=LegacyInterpreter();runner=Runner(receipt['decision'])
    interpreter=OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=runner,model_ref=PILOT_MODEL_REF)
    now=[datetime.fromisoformat(event['processed_at'])]
    clock=NutritionApplicationClock(lambda:now[0])
    observed=json.loads((repository/'tests/fixtures/bluebubbles_inbound_metadata.json').read_text())['data'][0]
    def send(text,key):
        now[0]+=timedelta(seconds=1)
        wire=dict(observed,guid=key,text=text,chats=[dict(guid=chat)],replyToGuid=None,
            dateCreated=int(clock.now().timestamp()*1000))
        message=parse_webhook_event(dict(type='new-message',data=wire))
        assert message==parse_message_query_payload(dict(data=[wire]))[0].message
        handler=MessageScopedMealReportMessageHandler(sender,ApplicationMessagingConfig(expected_chat_guid=chat),legacy,
            catalog_path=copy,clock=clock,pilot_config=SemanticReportPilotConfig(True,chat),pilot_interpreter=interpreter,
            continuation_config=SemanticContinuationConfig(True,chat),confirmation_config=ReportConfirmationConfig(True,chat))
        with patch.object(legacy,'interpret_report_routing',side_effect=AssertionError('legacy routing')):
            handler.handle(message)
        return sender.calls[-1][1]
    baseline=snapshot(copy)[2]
    reply=send(receipt['user_message'],guid)
    with OfficialNutritionCatalog(copy) as cat:
        state=DurableMealState(cat);d=state.list_active_meal_report_drafts(chat)
        d=next(d for d in d if d.persisted_plan.plan_id==event['plan_id'])
        facts={f.plan_item_id:f for f in d.planned_items}
        assert facts['item_1'].official_servings==authoritative_decimal(Fraction(2,3))
        assert facts['item_3'].original_quantity_text=='3 baseball sized amounts'
        assert facts['item_3'].quantity_status=='unresolved' and len(d.clarifications)==2
        assert len(d.unplanned_items)==1 and d.unplanned_items[0].food_text=='sauged'
        assert reply.count('I need a little clarification before I log that:')==1
    after=snapshot(copy)[2]
    for t in ['accepted_intake_entries','meal_report_applications','meal_report_proposals','shake_intake']:
        assert after[t]==baseline[t],t
    def clarified(w):
        c=context(w)
        return decision(c,[reference(c,['Scrambled Eggs'],existing=stable(c,'Scrambled Eggs'),planned='item_3',wording='eggs',operation='correction',
                    q=quantity('recommendation_relative','3/2',None,'1.5 times recommended')),
                reference(c,['Pork Sausage Patties'],existing=stable(c,'sauged'),wording='pork sausage patties',q=quantity('count','2',None,'2'))],intent='clarification',scope='complete')
    runner.payload=clarified
    send('I meant 1.5 times the recommended eggs and 2 pork sausage patties. That is all.','copy-clarified')
    with OfficialNutritionCatalog(copy) as cat:
        state=DurableMealState(cat);store=MealReportProposalStore(state)
        p=next(p for p in store.pending(chat) if p.plan_id==event['plan_id'])
        assert len(cat._connection.execute('SELECT * FROM accepted_intake_entries').fetchall())==len(baseline['accepted_intake_entries'])
        frozen=p.payload_json;revision=p.proposal_revision_id
        assert {f['plan_item_id']:Decimal(f['official_servings']) for f in p.payload['planned']}=={'item_1':authoritative_decimal(Fraction(2,3)),'item_3':Decimal('2.625')}
        old_drafts=tuple(d for d in state.list_active_meal_report_drafts(chat) if d.persisted_plan.plan_id!=event['plan_id'])
    calls=len(runner.calls);send('yes','copy-yes');send('yes','copy-yes');assert len(runner.calls)==calls
    with OfficialNutritionCatalog(copy) as cat:
        p=MealReportProposalStore(DurableMealState(cat)).load(revision)
        assert p.status=='committed' and p.payload_json==frozen
        assert cat._connection.execute('SELECT count(*) FROM accepted_intake_entries').fetchone()[0]==len(baseline['accepted_intake_entries'])+3
        assert not cat._connection.execute('PRAGMA foreign_key_check').fetchall()
        assert cat._connection.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        state=DurableMealState(cat)
        assert all(state.load_meal_report_draft(d.draft_id)==d for d in old_drafts)
        before_shake=state.load_actual_daily_nutrients(clock.now().date())
        assert state.load_shake(clock.now().date(),'breakfast_shake')['status']=='pending'
    runner.payload=lambda w:turn('shake_confirmation',shake=w['pending_shakes'][0]['shake_id'])
    send('I had the shake','copy-shake-report')
    with OfficialNutritionCatalog(copy) as cat:
        state=DurableMealState(cat);store=MealReportProposalStore(state)
        shake=next(p for p in store.pending(chat) if p.payload.get('consumption_kind')=='shake')
        shake_revision=shake.proposal_revision_id
        assert state.load_actual_daily_nutrients(clock.now().date())==before_shake
    calls=len(runner.calls);send('yes','copy-shake-yes');send('yes','copy-shake-yes');assert len(runner.calls)==calls
    with OfficialNutritionCatalog(copy) as cat:
        state=DurableMealState(cat);store=MealReportProposalStore(state)
        assert store.load(shake_revision).status=='committed'
        assert state.load_actual_daily_nutrients(clock.now().date()).calories_kcal==before_shake.calories_kcal+Decimal(580)
        assert state.load_shake(clock.now().date(),'breakfast_shake')['status']=='confirmed'
        assert set(baseline['shake_intake']).issubset(set(snapshot(copy)[2]['shake_intake']))
        for key in ('copy-yes','copy-shake-yes'):
            ingress=cat._connection.execute('SELECT sent_at,reply_to_guid,reason_code FROM confirmation_ingress WHERE source_event_id=?',(key,)).fetchone()
            assert ingress['sent_at'] is not None and ingress['reply_to_guid'] is None and ingress['reason_code'] is None
    # A source-only rollback cannot read the new state contract. Prove closed
    # failure and a clean restore of the original v19 state, using copies only.
    version_probe=out/'format-rollback-probe.sqlite3';backup(source,version_probe)
    with OfficialNutritionCatalog(version_probe) as cat:
        state=DurableMealState(cat);plan=state.load_meal_plan(event['plan_id']).plan
        items=tuple(replace(i,presentation_binding=freeze_presentation(i.food,i.recommended_official_servings,
            i.natural_quantity_text,i.presentation_binding.kind,i.presentation_binding.calibration)) for i in plan.items)
        state.save_meal_plan(pin_fixture_plan(state, replace(plan,items=items)),plan_id='isolated-v2-rollback-probe',created_at=clock.now())
    probe_code="""import sys
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
with OfficialNutritionCatalog(sys.argv[1],read_only=True) as cat:
 DurableMealState(cat).load_meal_plan(sys.argv[2])
"""
    unchanged=snapshot(version_probe)
    old_env=dict(os.environ,PYTHONPATH=str(previous/'src'))
    refusal=subprocess.run([sys.executable,'-c',probe_code,str(version_probe),'isolated-v2-rollback-probe'],cwd='/tmp',env=old_env,capture_output=True,text=True)
    assert refusal.returncode!=0 and ('schema version' in refusal.stderr.lower() or 'newer than supported version' in refusal.stderr.lower())
    assert snapshot(version_probe)==unchanged
    restored=out/'restored-legacy.sqlite3';backup(source,restored)
    subprocess.run([sys.executable,'-c',probe_code,str(restored),event['plan_id']],cwd='/tmp',env=old_env,capture_output=True,check=True)
    assert snapshot(restored)==before
    # Recover with a compatible reader and the complete post-release state.
    # A pre-release restore is only a legacy-readability demonstration; it is
    # not a way to discard subsequent consumption or idempotency evidence.
    post=out/'post-release-recovered.sqlite3';backup(copy,post)
    recovery_before=snapshot(post)
    with OfficialNutritionCatalog(post) as cat:
        state=DurableMealState(cat);store=MealReportProposalStore(state)
        assert store.load(revision).payload_json==frozen
        assert store.load(revision).status=='committed'
        assert state.load_meal_report_message_event('copy-yes') is not None
        intake_before=state.get_daily_intake(clock.now().date())
        actual_before=state.load_actual_daily_nutrients(clock.now().date())
        store.respond(chat_guid=chat,user_text='yes',source_event_id='copy-yes',clock=clock,calendar=None)
        store.respond(chat_guid=chat,user_text='yes',source_event_id='copy-shake-yes',clock=clock,calendar=None)
        assert state.get_daily_intake(clock.now().date())==intake_before
        assert state.load_actual_daily_nutrients(clock.now().date())==actual_before
        assert store.load(shake_revision).status=='committed'
        assert snapshot(post)==recovery_before
        formats=preflight(cat._connection)
        try:preflight(cat._connection,dict(SUPPORTED_FORMATS,quantity_evidence=frozenset({1})))
        except UnsupportedDurableFormatError:pass
        else:raise AssertionError('unsupported reader accepted exact evidence')
    assert snapshot(source)==before,'source snapshot changed'
    return dict(passed=True,schema_before=before[0],schema_after=CATALOG_SCHEMA_VERSION,sql_migration_required=True,
        post_release_recovery_preserves_intake_guids_and_presentations=True,unsupported_reader_preflight=True,
        durable_formats=formats,
        existing_rows_preserved_on_open=True,old_bindings_and_proposals_compatible=True,
        exact_oct17_two_blockers_one_header=True,toast_official_servings='2/3',eggs_not_guessed=True,
        proposal_after_explicit_clarification=True,zero_intake_before_confirmation=True,
        ordinary_unquoted_meal_yes=True,ordinary_unquoted_shake_yes=True,unrelated_old_drafts_preserved=True,
        old_pending_shakes_preserved=True,transport_metadata_webhook_poll_equivalent=True,
        exact_yes_commits_once=True,semantic_calls_on_yes=0,old_source_refuses_new_state_without_writes=True,
        legacy_restore_verified=True,live_messages=0,real_model_calls=0)


def synthetic(out):
    calls=[];results=[];recoveries=[]
    from semantic_continuity_rehearsal import synthetic_turn
    def send(f,text,guid):
        return synthetic_turn(f,text,guid,out,recoveries)
    def capture(command,**kwargs):
        result=subprocess.run(command,**kwargs)
        inputs=json.loads(json.loads(command[-1])['args']['input'])
        record=dict(input=inputs,returncode=result.returncode)
        try:record['output']=json.loads(result.stdout)
        except ValueError:record['output']={'invalid_json':True}
        calls.append(record)
        with (out/'synthetic-model-output.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        return result
    def fixture():
        f=QuantityFixture();f.setUp()
        f.interpreter=OpenClawWholeMessageReportInterpreter.from_env(model_ref=PILOT_MODEL_REF,runner=capture)
        assert f.interpreter._task.thinking=='high'
        return f
    def confirm(f,label,expected):
        pending=f.store.pending('report-world-chat')
        assert len(pending)==1, f.f.sender.calls[-1][1]
        p=pending[0]
        assert Decimal(p.payload['planned'][0]['official_servings'])==expected,p.confirmation_text
        assert not f.f.intake()
        frozen=p.payload_json;before=len(calls)
        f.send('yes',label+'-yes');f.send('yes',label+'-yes')
        assert len(calls)==before and len(f.f.intake())==1
        assert f.store.load(p.proposal_revision_id).payload_json==frozen
        backup(f.f.catalog.path,out/(label+'-synthetic.sqlite3'))
        results.append(dict(scenario=label,passed=True,official_servings=str(expected),deterministic_yes=True))
        (out/'progress.json').write_text(json.dumps(dict(passed_scenarios=len(results),real_calls=len(calls))))
    for label,(name,serving,unit) in UNITS.items():
        f=fixture()
        try:
            f.save(name)
            value='1' if label=='fractional_each' else '2'
            wording=label.replace('_',' ') if label not in {'weight','fractional_each','whole_items'} else unit
            send(f,f'I ate {value} {wording} of {name}. That is all.',label+'-report')
            confirm(f,label,authoritative_decimal(Fraction(value)/Fraction(Decimal(serving))))
        finally:f.doCleanups()
    for label,(value,factor) in RELATIVE.items():
        f=fixture()
        try:
            f.save('Scrambled Eggs','1.75',descriptive='about 2 baseball-sized portions')
            wording={'recommended':'the recommended amount','half':'half the recommended amount','third':'one third of the recommended amount',
                'quarter':'a quarter of the recommended amount','one_and_half':'1.5 times the recommended amount','twice':'twice the recommended amount',
                'percent_more':'25% more than the recommended amount','percent_less':'25% less than the recommended amount'}[label]
            send(f,f'I ate {wording} of Scrambled Eggs. That is all.',label+'-report')
            confirm(f,label,authoritative_decimal(Fraction(Decimal('1.75'))*factor))
        finally:f.doCleanups()
    f=fixture()
    try:
        f.save('Scrambled Eggs','1.75',descriptive='about 2 baseball-sized portions')
        reply=send(f,'I ate 3 baseball-sized portions of Scrambled Eggs. That is all.','descriptive')
        assert not f.store.pending('report-world-chat') and not f.f.intake()
        assert len(f.draft().clarifications)==1 and 'recommended amount' in reply and 'ounce' not in reply.lower()
        send(f,'It was 1.5 times the recommended amount. That is all.','descriptive-answer')
        confirm(f,'descriptive-answer',Decimal('2.625'))
    finally:f.doCleanups()
    f=fixture()
    try:
        from dataclasses import replace
        from nutrition_optimizer.meal_optimizer import RecommendedMealItem
        from nutrition_optimizer.recommendation_rendering import render_meal_recommendation,RecommendedPortionRenderer
        from tests.test_recommendation_rendering import recommendation
        food=f.f.fixture.resolved(UNITS['sticks'][0]);amount=authoritative_decimal(Fraction(1,3))
        rec=replace(recommendation(RecommendedMealItem(food.occurrence,food.record,amount)),meal=1)
        plan=render_meal_recommendation(rec,RecommendedPortionRenderer()).meal_plan
        assert plan.items[0].presentation_binding.units[0].recommended_quantity==Fraction(1)
        f.f.save(*plan.items)
        send(f,'I ate one stick of Toasted Grain Sticks. That is all.','fractional-recommendation')
        confirm(f,'fractional-recommendation',amount)
    finally:f.doCleanups()
    f=fixture()
    try:
        from nutrition_optimizer.serving_presentation import ServingPresentationCalibration
        food=f.f.fixture.resolved('Observed Grain Bowl')
        calibration=ServingPresentationCalibration('synthetic-measured-bowl',1,'Synthetic measured observation: two marked portions per serving',
            food.source_identifier,Decimal(5),'Ounce',food.record.name,Decimal(2),'marked portion','marked portions',('marked portion','marked portions'),scope_content_signature=food.content_signature,scope_station_name=food.occurrence.station_name,scope_station_concept_id=food.occurrence.station_concept_id)
        f.save(food.record.name,calibration=calibration)
        send(f,'I ate 3 marked portions of Observed Grain Bowl. That is all.','calibrated')
        confirm(f,'calibrated',Decimal('1.5'))
    finally:f.doCleanups()
    f=fixture()
    try:
        f.f.save(f.item('French Toast Sticks'),f.item("Potatoes O'Brien",descriptive='about 2 fist-sized portions'),f.item('Scrambled Eggs','1.75',descriptive='about 2 baseball-sized portions'))
        reply=send(f,'for breakfast I had 3 baseball sized amounts of eggs, 2 sticks of french toast, and 2 sauged','oct17')
        d=f.draft();facts={x.plan_item_id:x for x in d.planned_items}
        assert facts['item_1'].official_servings==authoritative_decimal(Fraction(2,3)),reply
        assert len(d.clarifications)==2 and len(d.unplanned_items)==1 and not f.store.pending('report-world-chat') and not f.f.intake(),reply
        assert reply.count('I need a little clarification before I log that:')==1
        backup(f.f.catalog.path,out/'oct17-synthetic.sqlite3')
        results.append(dict(scenario='exact-oct17',passed=True,blockers=2,headers=1))
    finally:f.doCleanups()
    return dict(passed=True,model=PILOT_MODEL_REF,thinking='high',real_calls=len(calls),scenarios=results,
                runtime_recoveries=recoveries,production_data_exported=False,live_messages=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source',type=Path);mode.add_argument('--synthetic-live',action='store_true')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    result=synthetic(args.output) if args.synthetic_live else copied(args.source,args.output)
    (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for f in args.output.iterdir():
        if f.is_file():f.chmod(0o600)
    print(json.dumps(result,indent=2))
