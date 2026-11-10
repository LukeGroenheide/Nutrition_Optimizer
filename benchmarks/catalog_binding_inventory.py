"""Offline authority check of every retained FD recipe revision; never invokes AI."""
import argparse,json
from decimal import Decimal
from collections import Counter
from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
from nutrition_optimizer.meal_optimizer import RecommendedMealItem
from nutrition_optimizer.physical_quantity import PhysicalQuantityError
from nutrition_optimizer.recommendation_rendering import RecommendedPortionRenderer, _render_request_for_item, _validate_final_rendering, _freeze_rendering

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--database',required=True);args=p.parse_args()
 supported=0;excluded=0;units=Counter()
 with OfficialNutritionCatalog(args.database) as cat:
  ids=[r[0] for r in cat._connection.execute("SELECT MIN(occurrence_id) FROM fd_menu_occurrences WHERE provider='FDMealPlanner' GROUP BY nutrition_snapshot_id")]
  for ident in ids:
   occurrence=cat.get_occurrence_by_id(ident);record=occurrence.nutrition_record;units[record.serving.unit]+=1
   for n in range(1,9):
    amount=Decimal(n)/4
    try:
     item=RecommendedMealItem(occurrence,record,amount)
     request=_render_request_for_item(item)
    except PhysicalQuantityError:
     excluded+=1;continue
    rendering=RecommendedPortionRenderer().render(request)
    _validate_final_rendering(rendering,request)
    binding=_freeze_rendering(item,rendering)
    assert binding.official_servings==amount
    assert binding.official_serving==record.serving
    assert binding.content_signature==occurrence.content_signature
    assert rendering.physical_quantity==item.physical_quantity
    supported+=1
 print(json.dumps(dict(recipe_revisions=len(ids),supported_grid_cases=supported,excluded_fractional_count_cases=excluded,units=units),indent=2))
if __name__=='__main__':main()
