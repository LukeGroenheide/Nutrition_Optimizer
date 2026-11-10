"""Opt-in Luna/high checks of bounded blockers; all inputs are synthetic."""
import argparse
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nutrition_optimizer.confirmation_binding import admit_confirmation
from nutrition_optimizer.meal_report_proposal import ReportConfirmationConfig
from nutrition_optimizer.messaging.application import ApplicationMessagingConfig
from nutrition_optimizer.messaging.meal_workflow import MessageScopedMealReportMessageHandler
from nutrition_optimizer.messaging.webhook import IncomingMessage
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter, PILOT_MODEL_REF
from nutrition_optimizer.openclaw_meal_report import OpenClawMealReportInterpreter
from nutrition_optimizer.phelps_service_calendar import DEFAULT_PHELPS_SERVICE_CALENDAR
from nutrition_optimizer.nutrition import DailyTargets
from nutrition_optimizer.quantity_units import authoritative_decimal
from nutrition_optimizer.semantic_continuation import SemanticContinuationConfig
from tests.test_reportable_quantity import QuantityFixture, UNITS
from tests.test_meal_report_world import CHAT, DAY, T0, menu_food
from tests.test_food_resolution import mapped, menu_day
from semantic_continuity_rehearsal import synthetic_turn


class Sender:
    def __init__(self):self.calls=[]
    def send_text(self,chat,text,**kwargs):
        self.calls.append((chat,text))
        return SimpleNamespace(payload={'data':{'guid':f'synthetic-out-{len(self.calls)}'}})


def synthetic(out):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    calls=[];recoveries=[];results=[]
    def capture(command,**kwargs):
        params=json.loads(command[-1])['args']
        assert params['model']==PILOT_MODEL_REF and params['thinking']=='high'
        result=subprocess.run(command,**kwargs)
        try:response=json.loads(result.stdout)
        except ValueError:response={'malformed':True}
        calls.append(dict(input=json.loads(params['input']),output=response,returncode=result.returncode))
        with (out/'model-output.jsonl').open('a') as stream:stream.write(json.dumps(calls[-1])+'\n')
        return result
    def fixture():
        f=QuantityFixture();f.setUp();f.f.sender=Sender()
        f.interpreter=OpenClawWholeMessageReportInterpreter.from_env(model_ref=PILOT_MODEL_REF,runner=capture)
        return f
    def send(f,text,guid):return synthetic_turn(f,text,guid,out,recoveries)
    def record(name):
        results.append(dict(scenario=name,passed=True))
        (out/'progress.json').write_text(json.dumps(dict(results=results,real_calls=len(calls))))
    def approve(f,guid):
        row=f.f.catalog._connection.execute('SELECT transport_guid FROM meal_report_presentations ORDER BY presentation_id DESC LIMIT 1').fetchone()
        before=len(calls)
        admit_confirmation(f.f.catalog._connection,IncomingMessage(guid,'yes',None,CHAT,False,f.f.clock.now(),row[0]),f.f.clock.now())
        f.send('yes',guid);f.send('yes',guid)
        assert len(calls)==before

    f=fixture()
    try:
        f.save('Scrambled Eggs')
        send(f,'So far I had 2 Toasted Grain Sticks. I am still figuring out the rest.','identity-seed')
        send(f,'Correction: the food was Tomato Soup. Keep the amount I already reported; I have not given a new amount.','identity-change')
        fact=f.draft().unplanned_items[0]
        assert fact.food.record.name=='Tomato Soup' and fact.official_servings is None
        assert fact.quantity_status=='unresolved' and not f.f.intake() and not f.store.pending(CHAT)
        record('incompatible_identity_preserves_expression_without_transfer')
    finally:f.doCleanups()
    f=fixture()
    try:
        foods=[(menu_food(31000+i,n,quantity=q,unit=u),'Unit Station') for i,(n,q,u) in enumerate(UNITS.values())]
        foods += [(menu_food(34000,'Another Soup',quantity='1',unit='Cup'),'Unit Station'),(menu_food(34001,'Scrambled Eggs',quantity='4',unit='Ounce'),'Grill')]
        f.f.catalog.synchronize_fd_refresh(mapped(menu_day(DAY,1,'Breakfast',tuple(foods))),requested_start=DAY,requested_end=DAY,observed_at=T0)
        f.save('Scrambled Eggs')
        send(f,'So far I had one cup of Tomato Soup. I am still figuring out the rest.','cup-seed')
        send(f,'Actually it was Another Soup instead of Tomato Soup. The one cup amount was unchanged. That is all.','cup-change')
        p=f.store.pending(CHAT)[0];fact=p.payload['additional'][0]
        assert Decimal(fact['official_servings'])==Decimal(1) and fact['food_text']
        assert not f.f.intake();approve(f,'cup-yes')
        assert f.f.intake()[0].record.name=='Another Soup' and f.f.intake()[0].exact_official_servings==Fraction(1)
        record('compatible_cup_revalidates_new_serving_definition')
    finally:f.doCleanups()
    f=fixture()
    try:
        f.save('Scrambled Eggs')
        send(f,'I had one piece of Mystery Pastry. I will report the rest later.','offer-seed')
        assert f.draft().unplanned_items[0].historical_offer.choices==()
        send(f,'Correction: it was one cup of Tomato Soup, not Mystery Pastry. That is all.','offer-change')
        fact=f.store.pending(CHAT)[0].payload['additional'][0]
        assert fact['historical_offer'] is None and Decimal(fact['official_servings'])==2
        assert not f.f.intake();approve(f,'offer-yes');assert len(f.f.intake())==1
        record('empty_historical_offer_retires_for_current_identity')
    finally:f.doCleanups()
    f=fixture()
    try:
        f.save(UNITS['sticks'][0],amount=str(authoritative_decimal(Fraction(1,3))))
        send(f,'I ate three times the recommended amount of Toasted Grain Sticks. That is all.','relative-third')
        p=f.store.pending(CHAT)[0]
        assert p.payload['planned'][0]['official_servings']=='1' and '3 ×' in p.confirmation_text
        approve(f,'relative-yes');assert f.f.intake()[0].exact_official_servings==1
        record('exact_third_recommendation_times_three')
    finally:f.doCleanups()
    f=fixture()
    try:
        f.save(UNITS['sticks'][0]);f.output(UNITS['sticks'][0],f.unit_quantity('2'))
        # Deterministic fixture setup creates the meal origin; only the shake
        # language below reaches the real interpreter.
        interpreter=f.interpreter
        f.interpreter=OpenClawWholeMessageReportInterpreter('/test/openclaw',runner=f.runner,model_ref=PILOT_MODEL_REF)
        f.send('2 sticks','shake-origin');approve(f,'meal-origin-yes')
        f.interpreter=interpreter
        before=f.state.load_actual_daily_nutrients(DAY)
        send(f,'I had the breakfast shake.','shake-report')
        p=f.store.pending(CHAT)[0]
        assert p.payload['consumption_kind']=='shake' and f.state.load_actual_daily_nutrients(DAY)==before
        approve(f,'shake-yes')
        assert f.state.load_actual_daily_nutrients(DAY).calories_kcal-before.calories_kcal==580
        record('natural_shake_zero_nutrition_before_exact_approval')
    finally:f.doCleanups()
    f=fixture()
    try:
        legacy=OpenClawMealReportInterpreter.from_env(runner=capture)
        legacy._task.model=PILOT_MODEL_REF;legacy._task.thinking='high'
        handler=MessageScopedMealReportMessageHandler(f.f.sender,ApplicationMessagingConfig(expected_chat_guid=CHAT),legacy,
            catalog_path=f.f.catalog.path,clock=f.f.clock,service_calendar=DEFAULT_PHELPS_SERVICE_CALENDAR,
            replacement_target_loader=lambda:DailyTargets(Decimal(3000),Decimal(150),Decimal(400),Decimal(100)),
            pilot_config=f.f.config,pilot_interpreter=f.interpreter,
            confirmation_config=ReportConfirmationConfig(True,CHAT),continuation_config=SemanticContinuationConfig(True,CHAT))
        handler.handle(IncomingMessage('no-plan','Please recommend breakfast.',None,CHAT,False))
        dispatch=f.state.load_immediate_meal_request_dispatch('no-plan')
        assert dispatch is not None and dispatch.status=='delivered'
        assert not f.f.intake() and not f.f.catalog._connection.execute('SELECT 1 FROM meal_report_continuation_diagnostics').fetchone()
        record('no_plan_request_reaches_supported_recommendation_handler')
    finally:f.doCleanups()
    result=dict(passed=True,model=PILOT_MODEL_REF,thinking='high',real_calls=len(calls),scenarios=results,
        runtime_recoveries=recoveries,production_data_exported=False,live_messages=0)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--synthetic-live',action='store_true',required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    print(json.dumps(synthetic(args.output),indent=2))
