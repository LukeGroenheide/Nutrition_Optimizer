"""Exercise every OpenClaw helper with one frozen, real field-lab meal world.

No intake/draft/confirmation writes: these are adapter results, not E2E evidence.
"""
from dataclasses import asdict
import json
from pathlib import Path
import time
from portion_model_evaluation import BudgetRunner
from nutrition_optimizer.field_lab import Lab,encoded,private_json
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.durable_state import DurableMealState
from nutrition_optimizer.semantic_continuation import build_conversation_world
from nutrition_optimizer.phelps_service_calendar import DEFAULT_PHELPS_SERVICE_CALENDAR
from nutrition_optimizer.openclaw_semantic import OpenClawSemanticInterpreter
from nutrition_optimizer.openclaw_meal_report import OpenClawMealReportInterpreter
from nutrition_optimizer.openclaw_food_resolution import OpenClawFoodSemanticMatcher
from nutrition_optimizer.openclaw_portion_interpretation import OpenClawPortionSemanticMatcher
from nutrition_optimizer.openclaw_whole_message_report import OpenClawWholeMessageReportInterpreter
from nutrition_optimizer.food_resolution import LocalFDFoodResolver,FoodResolutionRequest
from nutrition_optimizer.portion_interpretation import PortionInterpretationRequest
from nutrition_optimizer.historical_retrieval import retrieve,candidate_view
from nutrition_optimizer.meal_report_proposal import fingerprint

def main():
 lab=Lab(Path('.field-lab/new-day'))
 profile=json.loads(Path('.field-lab/evaluation-profile.json').read_text())
 runner=BudgetRunner(profile,Path('.field-lab/calls'))
 results=[]
 with OfficialNutritionCatalog(lab.db) as cat:
  state=DurableMealState(cat,clock=lab.clock)
  cw=build_conversation_world(state,lab.manifest['chat'],lab.clock,DEFAULT_PHELPS_SERVICE_CALENDAR)
  context=cw.contexts[0];plan=context.world.active_plan.plan
  resolver=LocalFDFoodResolver(cat)
  request=FoodResolutionRequest('Italian Flank Steak',plan.service_date,meal=2)
  candidates=resolver.list_current_candidates(request)
  steak=next(i for i in plan.items if 'Flank' in i.record.name)
  choices=retrieve(cat,'Scrambled Eggs',plan.service_date,lab.clock.now())
  hw=dict(report_date=plan.service_date.isoformat(),meal_slot='lunch',retrievals=[dict(fact_id='fact_test',reference_text='Scrambled Eggs',quantity_text='the menu serving',structured_quantity=None,candidates=[candidate_view(cat,c,plan.service_date) for c in choices])])
  hw['retrieval_fingerprint']=fingerprint(hw)
  for name in ('luna-high','sol-medium'):
   env={'NUTRITION_OPTIMIZER_OPENCLAW_PROFILE':name}
   narrow=OpenClawSemanticInterpreter.from_env(env,runner=runner)
   legacy=OpenClawMealReportInterpreter.from_env(env,runner=runner)
   foods=OpenClawFoodSemanticMatcher.from_env(env,runner=runner)
   portions=OpenClawPortionSemanticMatcher.from_env(env,runner=runner)
   whole=OpenClawWholeMessageReportInterpreter.from_env(env,runner=runner)
   jobs=[('narrow_intake',lambda:narrow.interpret('I ate two servings of Italian Flank Steak with Balsamic Roasted Tomatoes.')),
         ('known_meal_report',lambda:legacy.interpret(plan,'I ate the recommended amount of steak.')),
         ('report_routing',lambda:legacy.interpret_report_routing('For lunch I ate the recommended steak.')),
         ('meal_request',lambda:legacy.interpret_meal_request('For lunch replace the steak with something else.')),
         ('food_match',lambda:foods.decide(request,candidates)),
         ('portion_interpretation',lambda:portions.decide(PortionInterpretationRequest(steak.food,'5 oz cooked',steak.presentation_binding,steak.recommended_official_servings))),
         ('whole_message_report',lambda:whole.interpret(context.world,'I ate the recommended steak and nothing else. That is everything I ate.')),
         ('historical_retrieval',lambda:whole.interpret_historical(hw,'I ate the Scrambled Eggs from the menu.')),
         ('purpose_explanation',lambda:whole.explain_recommendation([dict(name=steak.display_name,nutrients_per_official_serving=encoded(asdict(steak.record.nutrients)),recommended_official_servings=str(steak.recommended_official_servings))],'Why is the steak in this meal?'))]
   for job,action in jobs:
    start=time.monotonic()
    try: result=encoded(action());error=None
    except Exception as e: result=None;error=type(e).__name__
    row=dict(profile=name,job=job,result=result,error=error,elapsed=time.monotonic()-start)
    results.append(row);private_json(Path('.field-lab/evaluation/helpers.json'),results);print(json.dumps(row),flush=True)
if __name__=='__main__':main()
