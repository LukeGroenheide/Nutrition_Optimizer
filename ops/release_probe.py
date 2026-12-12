"""Credential-free application checks, executed as the service user in isolation."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def inspect_database(path):
    from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
    from nutrition_optimizer.durable_state import DurableMealState
    from nutrition_optimizer.fdmealplanner.menu_cache import menu_coverage_status
    from nutrition_optimizer.messaging.recommendation_scheduler import scheduler_status
    with OfficialNutritionCatalog(path, read_only=True) as catalog:
        from nutrition_optimizer.meal_report_proposal import MealReportProposalStore
        state = DurableMealState(catalog)
        store = MealReportProposalStore(state)
        for row in catalog._connection.execute('SELECT proposal_revision_id FROM meal_report_proposals'):
            store.load(row[0])
        for row in catalog._connection.execute('SELECT plan_id FROM meal_plans'):
            state.load_meal_plan(row[0])
    coverage = menu_coverage_status(catalog_path=path)
    due = scheduler_status(catalog_path=path)
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        latest = db.execute('SELECT refresh_id,status FROM fd_refresh_runs ORDER BY refresh_id DESC LIMIT 1').fetchone()
        counts = dict(db.execute('SELECT state,count(*) FROM fd_meal_coverage WHERE refresh_id=? GROUP BY state',
                                 (latest[0],))) if latest else {}
    return {
        'refresh': dict(id=latest[0], status=latest[1], scopes=counts) if latest else None,
        'coverage': [dict(date=str(x.service_date), meal=x.meal_context,
                          expected=x.expected, publication=x.publication_state,
                          occurrences=x.occurrence_count) for x in coverage.items],
        'pending_recoveries': len(due.unresolved_recoveries),
        'schedule': [dict(meal=x.opportunity.label, status=x.timing,
                          dispatch=x.dispatch_status) for x in due.items],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('inspect', 'migrate', 'test'))
    parser.add_argument('database', nargs='?', type=Path)
    args = parser.parse_args()
    if args.action == 'test':
        import unittest
        # One bounded offline acceptance pass, including real SQLite integration.
        modules = ('test_release', 'test_fd_catalog', 'test_meal_scoped_ingestion',
                   'test_delivery_ownership', 'test_predeployment_approval',
                   'test_predeployment_exact_formats', 'test_messaging_polling',
                   'test_menu_cache_maintenance', 'test_recommendation_recovery_migration',
                   'test_daily_summary', 'test_dinner_shake_followup', 'test_ai_portions',
                   'test_semantic_continuation', 'test_semantic_continuity',
                   'test_typed_recommendation_changes', 'test_recommendation_scheduler',
                   'test_clarification_recovery', 'test_shake_intake_v14', 'test_sunday_shakes',
                   'test_quantity_unit_contract', 'test_recommendation_priority', 'test_rejection_chain',
                   'test_completion_fact_contract',
                   'test_uncertain_food_reports',
                   'test_current_question_targets',
                   'test_priority_explanations',
                   'test_physical_quantity_clarification', 'test_standard_volume_reports', 'test_optimizer_shake_budget')
        suite = unittest.defaultTestLoader.loadTestsFromNames(['tests.' + m for m in modules])
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    if args.database is None or not args.database.is_file():
        parser.error('an existing explicit database is required')
    if args.action == 'migrate':
        from nutrition_optimizer.fdmealplanner import OfficialNutritionCatalog
        # Use the application-owned migration once, only at this explicit boundary.
        from nutrition_optimizer.fdmealplanner.catalog import CATALOG_SCHEMA_VERSION
        with closing(sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            version = db.execute('PRAGMA user_version').fetchone()[0]
        if version != CATALOG_SCHEMA_VERSION:
            with OfficialNutritionCatalog(args.database):
                pass
    print(json.dumps(inspect_database(args.database), sort_keys=True))


if __name__ == '__main__':
    main()
