"""Live, serial OpenClaw evaluation; writes private evidence only in an isolated lab.

Use --profile to select an already-enrolled field-lab gateway profile, not credentials.
Every attempted invocation is charged before dispatch; recordings are not live evidence.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import time
from nutrition_optimizer.field_lab import TaskRunner, private_json, source_info, encoded
from nutrition_optimizer.field_lab_safety import writable_path
from nutrition_optimizer.openclaw_semantic import RuntimeProfile, RUNTIME_PROFILES, _OpenClawStructuredTaskInvoker
from nutrition_optimizer.openclaw_recommendation_rendering import OpenClawRecommendedPortionRenderer
from nutrition_optimizer.recommendation_rendering import RecommendedPortionRenderer, RecommendedPortionRenderRequest
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.semantic_continuation import CONTINUATION_PROMPT, ContinuationDecision
from decimal import Decimal

# Reviewer-selected real foods; labels are sampling metadata, never runtime classification.
CATALOG_CASES = [
 ('Italian Flank Steak with Balsamic Roasted Tomatoes','flat/mixed'),('Scrambled Eggs','loose'),
 ('Corn Spaghetti','pasta'),('Bacon','count'),('Chicken Noodle Soup','liquid'),('Garlic Bread','bread'),
 ('Ham','sliced'),('Pancakes','flat'),('Blackened Honey Salmon','flat'),('Cavatappi','pasta'),
 ('Bone-In Chicken Wings','bone-in'),('Roasted Tomato Asiago Focaccia','bread/weight'),
 ('Chicken Parmesan','breaded'),('Mashed Potatoes','mound'),('Chili','thick liquid'),
 ('Bokkeumbap','unusual'),('Vegan Mapo Tofu','mixed'),('Lox Everything Bagel','unknown unit'),
 ('Bosco Sticks','unknown unit'),('Anchor Wrap','count'),('Cheesy Tots','count'),
 ('Tomato Basil Soup','source volume'),('Sliced Italian Sausage','sliced'),('Dashi Spiced Tea-Soaked Eggs','count'),
 ('Beef Stroganoff with Gluten Free Pasta','mixed'),('Harissa Roasted Carrots & Zucchini with Couscous','mixed'),
 ('Dahi Yogurt Sauce','sauce'),('Vegan Spicy Pakora','unusual/fried'),('Puri','unusual/flat'),
 ('Gochujang Mayonnaise','condiment'),('Toasted Sesame Seeds','source spoon'),
 ('Cauliflower Steaks with Plant Based Chorizo','adversarial name'),('Popcorn Chicken Bowl','adversarial name'),
 ('Jackfruit BBQ','adversarial name'),('Miso Sauced Vegetable Rice Bowl','mixed'),('Clam Chowder','liquid')]

class BudgetRunner:
 def __init__(self, profile, folder):
  self.folder=writable_path(folder); self.folder.mkdir(parents=True,exist_ok=True,mode=0o700)
  self.profile=profile
  self.source=source_info()
 def __call__(self,command,**kwargs):
  # All campaign artifacts live below this one checkout. Include pre-plumbing requests and lab calls.
  root=self.folder.parent
  prior=sum(len(json.loads(p.read_text())) for p in (root/'evaluation').glob('compatibility.json'))
  prior+=sum(len(json.loads(p.read_text())) for p in (root/'evaluation').glob('baseline.json'))
  prior+=sum(json.loads(p.read_text()).get('model_calls',0) for p in root.glob('*/traces/*.json'))
  prior+=sum(len(json.loads(p.read_text())) for p in (root/"isolated-openclaw").glob("compatibility.json"))
  prior+=len(list(self.folder.glob('call-*.json')))
  if prior>=150: raise RuntimeError('150-call campaign ceiling reached')
  index=len(list(self.folder.glob('call-*.json')))+1
  path=self.folder/f'call-{index:03}.json'
  record=dict(source=self.source,attempt=index,started=time.time())
  private_json(path,record)
  events=[]; runner=TaskRunner(self.profile,'portion-evaluation',events)
  try:
   return runner(command,**kwargs)
  finally:
   record['events']=events;private_json(path,record)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('mode',choices=['catalog','panel'])
 p.add_argument('--profile',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--runtime-profile',choices=tuple(RUNTIME_PROFILES),default='luna-high')
 p.add_argument('--database',type=Path)
 p.add_argument('--input-trace',type=Path)
 p.add_argument('--limit',type=int,default=36)
 p.add_argument('--include',action='append',default=[],help='exact catalog name; repeat for targeted reruns')
 args=p.parse_args(); folder=writable_path(args.output); folder.mkdir(parents=True,exist_ok=True,mode=0o700)
 profile=json.loads(args.profile.read_text()); runner=BudgetRunner(profile,folder.parent/'calls')
 runtime=RuntimeProfile(*RUNTIME_PROFILES[args.runtime_profile]); task=_OpenClawStructuredTaskInvoker(profile['verification']['executable'],runner=runner,runtime_profile=runtime)
 results=[]
 def save(row):
  row=encoded(row);results.append(row);private_json(folder/'results.json',results);print(json.dumps(row,default=str),flush=True)
 if args.mode=='panel':
  trace=json.loads(args.input_trace.read_text()); original=next(e['request']['args'] for e in trace['events'] if e['stage']=='openclaw')
  world=json.loads(original['input'])['conversation_world']
  cases=[('i dont know how much 5 oz steak is bro','portion'),('What does that amount of steak look like on my plate?','portion'),('Why is the steak in this lunch?','purpose'),('I do not want that steak. Can I swap it?','legacy_request'),('I ate the recommended steak and nothing else. That is everything I ate.','report'),('I ate a palm-sized bit of steak, not the whole recommendation.','report'),('sure','unresolved'),('What foods are available for lunch?','availability')]
  for text,expected in cases:
   start=time.monotonic()
   try:
    data=task.invoke(prompt=CONTINUATION_PROMPT,input_text=json.dumps(dict(user_message=text,conversation_world=world)),schema=ContinuationDecision.model_json_schema())
    result=ContinuationDecision.model_validate(data)
    save(dict(text=text,expected=expected,decision=result.model_dump(),elapsed=time.monotonic()-start,model=runtime.model,thinking=runtime.thinking))
   except Exception as e: save(dict(text=text,error=type(e).__name__,elapsed=time.monotonic()-start))
 else:
  if not args.database: p.error('--database required')
  with OfficialNutritionCatalog(args.database) as cat:
   manifest=[]
   selected=[(i,c) for i,c in enumerate(CATALOG_CASES) if not args.include or c[0] in args.include][:args.limit]
   for index,(name,category) in selected:
    row=cat._connection.execute("SELECT o.*,s.snapshot_json,s.provider AS snapshot_provider,s.content_signature AS snapshot_content_signature FROM fd_menu_occurrences o JOIN nutrition_snapshots s ON s.snapshot_id=o.nutrition_snapshot_id WHERE json_extract(s.snapshot_json,'$.name')=? ORDER BY o.occurrence_id LIMIT 1",(name,)).fetchone()
    if row is None: raise RuntimeError('missing catalog case '+name)
    occurrence=cat._cached_occurrence_from_row(row); record=occurrence.nutrition_record
    multiplier=Decimal('1') if index%3==0 else Decimal('1.5') if record.serving.unit not in {'Each','Count','Piece','Portion'} else Decimal('2')
    req=RecommendedPortionRenderRequest(record.name,record.serving,multiplier,source_identifier=occurrence.source_identifier,content_signature=occurrence.content_signature,station_name=occurrence.station_name,station_concept_id=occurrence.station_concept_id,ingredients=record.ingredients)
    renderer=RecommendedPortionRenderer(OpenClawRecommendedPortionRenderer(profile['verification']['executable'],runner=runner,runtime_profile=runtime))
    start=time.monotonic(); result=renderer.render(req)
    save(dict(name=name,category=category,serving=asdict(record.serving),multiplier=str(multiplier),quantity=str(req.physical_quantity.amount),source=asdict(occurrence.source_identifier),signature=occurrence.content_signature,descriptor=result.natural_quantity_text,disposition=result.semantic_descriptor_disposition,elapsed=time.monotonic()-start,model=runtime.model,thinking=runtime.thinking))
if __name__=='__main__': main()
