"""Additive v16 durable approval boundary; no legacy table rebuild."""

PROPOSAL_SCHEMA_STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS meal_report_proposals (
        proposal_revision_id TEXT PRIMARY KEY,
        proposal_id TEXT NOT NULL,
        revision INTEGER NOT NULL CHECK(revision >= 0),
        previous_revision_id TEXT REFERENCES meal_report_proposals(proposal_revision_id),
        chat_guid TEXT NOT NULL,
        local_date TEXT NOT NULL,
        meal_slot TEXT NOT NULL CHECK(meal_slot IN ('breakfast','brunch','lunch','dinner')),
        plan_id TEXT NOT NULL REFERENCES meal_plans(plan_id),
        draft_id TEXT REFERENCES meal_report_drafts(draft_id),
        draft_revision INTEGER,
        payload_json TEXT NOT NULL CHECK(json_valid(payload_json)),
        payload_hash TEXT NOT NULL,
        state_fingerprint TEXT NOT NULL,
        confirmation_text TEXT NOT NULL,
        renderer_version INTEGER NOT NULL CHECK(renderer_version=1),
        display_hash TEXT NOT NULL,
        creation_source_event_id TEXT NOT NULL UNIQUE
            REFERENCES meal_report_message_events(source_event_id) DEFERRABLE INITIALLY DEFERRED,
        status TEXT NOT NULL CHECK(status IN
            ('awaiting_confirmation','superseded','cancelled','stale','committed')),
        delivery_state TEXT NOT NULL CHECK(delivery_state IN ('pending','sent','uncertain')),
        binding_valid INTEGER NOT NULL DEFAULT 0 CHECK(binding_valid IN (0,1)),
        delivery_generation INTEGER NOT NULL DEFAULT 0 CHECK(delivery_generation >= 0),
        created_at TEXT NOT NULL,
        presented_at TEXT,
        expires_at TEXT NOT NULL,
        resolved_at TEXT,
        confirmation_source_event_id TEXT UNIQUE
            REFERENCES meal_report_message_events(source_event_id) DEFERRABLE INITIALLY DEFERRED,
        application_source_event_id TEXT UNIQUE
            REFERENCES meal_report_applications(source_event_id) DEFERRABLE INITIALLY DEFERRED,
        UNIQUE(proposal_id, revision),
        CHECK((draft_id IS NULL AND draft_revision IS NULL)
           OR (draft_id IS NOT NULL AND draft_revision IS NOT NULL)),
        CHECK((status='committed' AND confirmation_source_event_id IS NOT NULL
            AND application_source_event_id=confirmation_source_event_id AND resolved_at IS NOT NULL)
           OR (status!='committed' AND confirmation_source_event_id IS NULL
            AND application_source_event_id IS NULL))
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS meal_report_proposals_one_pending_context
        ON meal_report_proposals(chat_guid, local_date, meal_slot)
        WHERE status='awaiting_confirmation'""",
    """CREATE UNIQUE INDEX IF NOT EXISTS meal_report_proposals_one_pending_revision
        ON meal_report_proposals(proposal_id) WHERE status='awaiting_confirmation'""",
    """ALTER TABLE meal_report_message_events ADD COLUMN proposal_revision_id TEXT
        REFERENCES meal_report_proposals(proposal_revision_id) DEFERRABLE INITIALLY DEFERRED""",
    """ALTER TABLE meal_report_message_events ADD COLUMN proposal_outcome TEXT
        CHECK(proposal_outcome IN ('proposal_created','proposal_revised','proposal_cancelled',
            'proposal_stale','proposal_confirmed','proposal_blocked','proposal_replayed'))""",
    """CREATE TRIGGER IF NOT EXISTS meal_report_proposals_immutable
        BEFORE UPDATE ON meal_report_proposals
        WHEN NEW.proposal_revision_id IS NOT OLD.proposal_revision_id
          OR NEW.proposal_id IS NOT OLD.proposal_id OR NEW.revision IS NOT OLD.revision
          OR NEW.previous_revision_id IS NOT OLD.previous_revision_id
          OR NEW.chat_guid IS NOT OLD.chat_guid OR NEW.local_date IS NOT OLD.local_date
          OR NEW.meal_slot IS NOT OLD.meal_slot OR NEW.plan_id IS NOT OLD.plan_id
          OR NEW.draft_id IS NOT OLD.draft_id OR NEW.draft_revision IS NOT OLD.draft_revision
          OR NEW.payload_json IS NOT OLD.payload_json OR NEW.payload_hash IS NOT OLD.payload_hash
          OR NEW.state_fingerprint IS NOT OLD.state_fingerprint
          OR NEW.confirmation_text IS NOT OLD.confirmation_text
          OR NEW.renderer_version IS NOT OLD.renderer_version OR NEW.display_hash IS NOT OLD.display_hash
          OR NEW.creation_source_event_id IS NOT OLD.creation_source_event_id
          OR NEW.created_at IS NOT OLD.created_at OR NEW.expires_at IS NOT OLD.expires_at
        BEGIN SELECT RAISE(ABORT, 'immutable meal report proposal'); END""",
    """CREATE TRIGGER IF NOT EXISTS meal_report_proposals_terminal
        BEFORE UPDATE ON meal_report_proposals WHEN OLD.status!='awaiting_confirmation'
        BEGIN SELECT RAISE(ABORT, 'terminal meal report proposal'); END""",
    """CREATE TRIGGER IF NOT EXISTS meal_report_proposals_no_delete BEFORE DELETE ON meal_report_proposals
        BEGIN SELECT RAISE(ABORT, 'meal report proposal audit must be retained'); END""",
    """CREATE TRIGGER IF NOT EXISTS meal_report_proposals_block_legacy_application
        BEFORE INSERT ON meal_report_applications WHEN EXISTS (
            SELECT 1 FROM meal_report_proposals p JOIN meal_plans m ON m.plan_id=NEW.plan_id
            WHERE p.status='awaiting_confirmation' AND p.local_date=m.service_date
              AND p.meal_slot=m.meal_slot)
        BEGIN SELECT RAISE(ABORT, 'meal report proposal requires confirmation'); END""",
    """CREATE TRIGGER IF NOT EXISTS meal_report_proposals_block_draft_insert
        BEFORE INSERT ON meal_report_drafts WHEN EXISTS (
            SELECT 1 FROM meal_report_proposals WHERE status='awaiting_confirmation'
              AND chat_guid=NEW.chat_guid AND plan_id=NEW.plan_id)
        BEGIN SELECT RAISE(ABORT, 'pending proposal owns report draft'); END""",
    """CREATE TRIGGER IF NOT EXISTS meal_report_proposals_block_draft_update
        BEFORE UPDATE ON meal_report_drafts WHEN EXISTS (
            SELECT 1 FROM meal_report_proposals WHERE status='awaiting_confirmation'
              AND chat_guid=OLD.chat_guid AND plan_id=OLD.plan_id)
        BEGIN SELECT RAISE(ABORT, 'pending proposal owns report draft'); END""",
)
