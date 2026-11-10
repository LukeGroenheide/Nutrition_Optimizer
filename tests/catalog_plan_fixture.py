"""Explicit selection for hand-written plans in isolated legacy test fixtures.

Selection happens before the real persistence call. It never repairs stale food
identities, changes membership, or runs in application code. Guard regression
modules deliberately call the real boundary without this fixture adapter.
"""
from dataclasses import replace
from pathlib import Path


def pin_fixture_plan(state, plan):
    if plan.catalog_generation is not None or plan.catalog_generation_required:
        return plan
    catalog = state._catalog
    if catalog.path.resolve() == Path('/home/luke/Nutrition_Optimizer/data/state/nutrition.sqlite3'):
        raise AssertionError('test fixture cannot use production')
    selection = catalog.select_current_meal(plan.service_date, plan.meal)
    return replace(plan, catalog_generation=selection.generation, catalog_generation_required=True)


def visual_renderer(text):
    """Controlled presentation result for authority/persistence regressions."""
    from types import SimpleNamespace
    from nutrition_optimizer.recommendation_rendering import RecommendedPortionRenderer, RecommendedPortionSemanticResult
    return RecommendedPortionRenderer(SimpleNamespace(render=lambda request: RecommendedPortionSemanticResult(text)))
