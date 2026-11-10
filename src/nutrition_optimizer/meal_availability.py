"""Frozen published menu membership; not an exhaustive account of actual service."""
from __future__ import annotations

import json
import sqlite3


def freeze_plan_availability(connection, plan_id, *, generation=None):
    if connection.execute('SELECT 1 FROM meal_plan_availability WHERE plan_id=?', (plan_id,)).fetchone():
        return
    plan = connection.execute('SELECT * FROM meal_plans WHERE plan_id=?', (plan_id,)).fetchone()
    if generation is not None:
        # The common persistence boundary validated this token under its write
        # lock. Never re-select latest (or select by created_at) here.
        connection.execute('INSERT INTO meal_plan_availability VALUES (?,?,?,?)',
            (plan_id, generation.refresh_id, json.dumps(generation.occurrence_ids, separators=(',', ':')),
             plan['created_at']))
        return
    from .meal_identity import canonical_meal_id, canonical_meal_name
    meal_id = canonical_meal_id(plan['meal'])
    meal_name = canonical_meal_name(plan['meal'])
    if connection.execute("SELECT 1 FROM sqlite_master WHERE name='fd_meal_coverage'").fetchone():
        from .fdmealplanner.meal_coverage import coverage
        scope=coverage(connection,plan['service_date'],meal_id,as_of=plan['created_at'])
        refresh=(scope.refresh_id,) if scope.state=='published' else None
    else:
        # Only the historical v17 migration runs before the v23 table exists.
        if connection.execute('PRAGMA user_version').fetchone()[0]>=23:
            raise sqlite3.IntegrityError('meal coverage schema missing')
        refresh = connection.execute('''SELECT refresh_id FROM fd_refresh_runs
        WHERE status='complete' AND requested_start_date<=? AND requested_end_date>=?
        AND julianday(completed_at)<=julianday(?) ORDER BY julianday(completed_at) DESC,refresh_id DESC LIMIT 1''',
            (plan['service_date'],plan['service_date'],plan['created_at'])).fetchone()
    ids = [] if refresh is None else [row[0] for row in connection.execute('''
        SELECT o.occurrence_id FROM fd_refresh_occurrences m
        JOIN fd_menu_occurrences o ON o.occurrence_id=m.occurrence_id
        WHERE m.refresh_id=? AND o.service_date=?
        AND (o.meal_period_id=? OR lower(o.meal_period_name)=lower(?)) ORDER BY o.occurrence_id''',
        (refresh[0], plan['service_date'], str(meal_id) if meal_id is not None else plan['meal'], meal_name or plan['meal']))]
    connection.execute('INSERT INTO meal_plan_availability VALUES (?,?,?,?)',
        (plan_id, refresh[0] if refresh else None, json.dumps(ids, separators=(',', ':')), plan['created_at']))


def migrate_continuation_v17(connection):
    connection.execute('''CREATE TABLE IF NOT EXISTS meal_plan_availability (
        plan_id TEXT PRIMARY KEY REFERENCES meal_plans(plan_id),
        refresh_id INTEGER REFERENCES fd_refresh_runs(refresh_id),
        occurrence_ids_json TEXT NOT NULL CHECK(json_valid(occurrence_ids_json)),
        captured_at TEXT NOT NULL)''')
    for plan in connection.execute('SELECT plan_id FROM meal_plans').fetchall():
        freeze_plan_availability(connection, plan[0])
    for operation in ('UPDATE', 'DELETE'):
        connection.execute(f'''CREATE TRIGGER IF NOT EXISTS meal_availability_no_{operation.lower()}
            BEFORE {operation} ON meal_plan_availability BEGIN
            SELECT RAISE(ABORT,'meal availability is immutable'); END''')
    if "report_scope" not in {r[1] for r in connection.execute("PRAGMA table_info(meal_report_drafts)")}:
        connection.execute("ALTER TABLE meal_report_drafts ADD COLUMN report_scope TEXT NOT NULL DEFAULT 'unknown' CHECK(report_scope IN ('complete','partial','unknown'))")
    connection.execute('''CREATE TABLE IF NOT EXISTS meal_report_continuation_events (
        source_event_id TEXT PRIMARY KEY REFERENCES meal_report_message_events(source_event_id) DEFERRABLE INITIALLY DEFERRED,
        world_fingerprint TEXT NOT NULL, decision_json TEXT NOT NULL CHECK(json_valid(decision_json)))''')
    connection.execute('''CREATE TABLE IF NOT EXISTS meal_report_continuation_admissions (
        chat_guid TEXT PRIMARY KEY, source_event_id TEXT NOT NULL UNIQUE,
        expires_at TEXT NOT NULL)''')
    if connection.execute('PRAGMA foreign_key_check').fetchone():
        raise sqlite3.IntegrityError('continuation migration foreign-key violation')
