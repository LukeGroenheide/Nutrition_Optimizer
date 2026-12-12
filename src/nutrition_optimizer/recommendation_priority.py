"""Relative meal priorities from the optimizer's existing nutritional objective."""
from dataclasses import fields

from .meal_optimizer import _objective,_zero_nutrients,_nutrient_objective_terms
from .nutrition import NutrientProfile,add_nutrients,calculate_daily_balance


def priorities(recommendation):
    return tuple((label,score) for label,score,_ in priority_details(recommendation))


def priority_details(recommendation):
    policy=recommendation.objective_policy
    if policy is None:
        return ((None,None,None),)*len(recommendation.items)  # Legacy/custom results lack scoring policy.
    meal=recommendation.projected_meal_nutrition
    total=recommendation.projected_daily_total
    consumed=NutrientProfile(**{f.name:(getattr(total,f.name)-getattr(meal,f.name)
        if getattr(total,f.name) is not None and getattr(meal,f.name) is not None else None)
        for f in fields(NutrientProfile)})
    targets=recommendation.projected_balance.targets
    balance=calculate_daily_balance(targets,consumed)
    stage=recommendation.diagnostics.stage_fraction
    # Complexity is not nutritional value and must not affect eating priority.
    baseline=_objective(meal,balance,targets,stage,policy,item_count=0)
    terms=dict(_nutrient_objective_terms(meal,balance,targets,stage,policy))
    scores=[]
    impacts=[]
    for index in range(len(recommendation.items)):
        remaining=add_nutrients(_zero_nutrients(),*(item.nutrition_contribution
            for i,item in enumerate(recommendation.items) if i!=index))
        scores.append(_objective(remaining,balance,targets,stage,policy,item_count=0)-baseline)
        impacts.append({name:value-terms[name] for name,value in
            _nutrient_objective_terms(remaining,balance,targets,stage,policy)})
    unique=sorted(set(scores),reverse=True)
    def label(score):
        if score<=0:return 'low'
        rank=unique.index(score)
        return 'high' if rank==0 else ('low' if rank==len(unique)-1 and rank>=2 else 'medium')
    def reason(score,impact):
        if score<=0:return "less helpful for this meal's target fit"
        if label(score)=='low':return "smaller impact on this meal's target fit"
        names=dict(calories_kcal='calorie',protein_g='protein',carbohydrates_g='carb',
                   fat_g='fat',dietary_fiber_g='fiber')
        helpful=[name for name,value in impact.items() if value>0]
        if not helpful:return "helps balance this meal against today's food targets"
        nutrient=max(helpful,key=impact.get)
        return f"helps close today's {names[nutrient]} gap"
    return tuple((label(score),score,reason(score,impact)) for score,impact in zip(scores,impacts))
