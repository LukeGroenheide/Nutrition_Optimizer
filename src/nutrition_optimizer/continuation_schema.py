"""Additive v18 state; never rewrites existing business facts or proposals."""


def migrate_continuity_v18(connection):
    for column, definition in (
        ('fact_key','TEXT'),
        ('dimension',"TEXT CHECK(dimension IN ('identity','quantity'))"),
        ('candidate_keys_json',"TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(candidate_keys_json))"),
    ):
        if column not in {r[1] for r in connection.execute('PRAGMA table_info(meal_report_draft_clarifications)')}:
            connection.execute(f'ALTER TABLE meal_report_draft_clarifications ADD COLUMN {column} {definition}')
    connection.execute('''CREATE UNIQUE INDEX IF NOT EXISTS one_fact_dimension_clarification
        ON meal_report_draft_clarifications(draft_id,fact_key,dimension) WHERE fact_key IS NOT NULL''')
    connection.execute('''CREATE TABLE IF NOT EXISTS meal_report_continuation_diagnostics (
        source_event_id TEXT PRIMARY KEY REFERENCES meal_report_message_events(source_event_id) DEFERRABLE INITIALLY DEFERRED,
        stage TEXT NOT NULL, category TEXT NOT NULL, error_code TEXT NOT NULL,
        details_json TEXT NOT NULL CHECK(json_valid(details_json)), world_fingerprint TEXT,
        occurred_at TEXT NOT NULL, proposal_ids_json TEXT NOT NULL CHECK(json_valid(proposal_ids_json)),
        approval_released_at TEXT)''')
