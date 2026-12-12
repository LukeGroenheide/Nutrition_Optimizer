"""Durable confirmation-channel presentations; never infer a target from a draft."""
import hashlib,json,sqlite3
from contextlib import nullcontext
from datetime import datetime


def migrate_confirmation_v19(con):
    con.execute('''CREATE TABLE IF NOT EXISTS meal_report_presentations (
        presentation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        chat_guid TEXT NOT NULL,
        proposal_revision_id TEXT NOT NULL REFERENCES meal_report_proposals(proposal_revision_id),
        delivery_generation INTEGER NOT NULL,
        payload_hash TEXT NOT NULL, display_hash TEXT NOT NULL,
        started_at TEXT NOT NULL, presented_at TEXT, transport_guid TEXT,
        interrupted_by_source_event_id TEXT, conflict_reason TEXT,
        receipt_source TEXT NOT NULL DEFAULT 'transport',
        UNIQUE(proposal_revision_id, delivery_generation))''')
    con.execute('''CREATE INDEX IF NOT EXISTS meal_report_presentations_chat
        ON meal_report_presentations(chat_guid,presentation_id DESC)''')
    con.execute('''CREATE TABLE IF NOT EXISTS meal_report_confirmation_decisions (
        source_event_id TEXT PRIMARY KEY, chat_guid TEXT NOT NULL,
        proposal_revision_id TEXT REFERENCES meal_report_proposals(proposal_revision_id),
        presentation_id INTEGER REFERENCES meal_report_presentations(presentation_id),
        reason_code TEXT NOT NULL, details_json TEXT NOT NULL CHECK(json_valid(details_json)),
        occurred_at TEXT NOT NULL)''')
    # Preserve a sole valid v18 binding, not a guessed newest proposal. Unknown
    # transport GUID stays NULL. Ambiguous or invalid old state is not imported.
    rows=con.execute("""SELECT p.* FROM meal_report_proposals p WHERE p.status='awaiting_confirmation'
        AND p.delivery_state='sent' AND p.binding_valid=1 AND p.presented_at IS NOT NULL
        AND p.renderer_version=1 AND (SELECT count(*) FROM meal_report_proposals x
            WHERE x.chat_guid=p.chat_guid AND x.status='awaiting_confirmation')=1
        AND NOT EXISTS(SELECT 1 FROM meal_report_presentations x WHERE x.chat_guid=p.chat_guid)""").fetchall()
    for row in rows:
        payload=json.dumps(json.loads(row['payload_json']),sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
        if hashlib.sha256(payload.encode()).hexdigest()!=row['payload_hash'] or hashlib.sha256(row['confirmation_text'].encode()).hexdigest()!=row['display_hash']:
            raise sqlite3.IntegrityError('legacy proposal checksum mismatch')
        interruption=con.execute("""SELECT source_event_id FROM meal_report_message_events
            WHERE chat_guid=? AND outcome_type='draft_update' AND julianday(processed_at)>julianday(?)
            ORDER BY julianday(processed_at) DESC LIMIT 1""",(row['chat_guid'],row['presented_at'])).fetchone()
        con.execute("""INSERT INTO meal_report_presentations
            (chat_guid,proposal_revision_id,delivery_generation,payload_hash,display_hash,started_at,presented_at,interrupted_by_source_event_id,receipt_source)
            VALUES(?,?,?,?,?,?,?,?,'legacy_binding')""",(row['chat_guid'],row['proposal_revision_id'],row['delivery_generation'],
            row['payload_hash'],row['display_hash'],row['presented_at'],row['presented_at'],interruption[0] if interruption else None))



def latest_presentation(con, chat):
    return con.execute('''SELECT * FROM meal_report_presentations WHERE chat_guid=?
        ORDER BY presentation_id DESC LIMIT 1''',(chat,)).fetchone()


def binding_reasons(con, proposal, presentation, now, *, explicit_target=False):
    reasons=[]
    if presentation is None:
        reasons.append('presentation_receipt_missing')
    elif presentation['proposal_revision_id'] != proposal.proposal_revision_id:
        reasons.append('newer_competing_presentation')
    else:
        if presentation['conflict_reason']:reasons.append(presentation['conflict_reason'])
        if presentation['interrupted_by_source_event_id']:
            reasons.append('intervening_report_prompt')
        if presentation['delivery_generation'] != proposal.delivery_generation:
            reasons.append('presentation_generation_changed')
        if presentation['payload_hash'] != proposal.payload_hash or presentation['display_hash'] != proposal.display_hash:
            reasons.append('presentation_hash_mismatch')
        if presentation['presented_at'] is None:
            reasons.append('presentation_not_completed')
    if proposal.delivery_state != 'sent' or proposal.presented_at is None or not proposal.binding_valid:
        reasons.append('proposal_not_bound')
    # A shake prompt that appeared after this confirmation can own the same yes/no
    # channel. Merely retaining an earlier pending action is not a new conflict.
    if proposal.presented_at and not proposal.payload.get('shake_day') and not (proposal.payload.get('consumption_kind') == 'shake' and explicit_target):
        own_shake = proposal.payload.get('shake_slot') if proposal.payload.get('consumption_kind') == 'shake' else None
        conflict=con.execute('''SELECT 1 FROM shake_intake WHERE chat_guid=? AND local_date=?
            AND status='pending' AND julianday(COALESCE(reminder_delivered_at,reminder_claimed_at))
                >=julianday(?) AND (? IS NULL OR shake_slot!=?) LIMIT 1''',
            (proposal.chat_guid,now.date().isoformat(),proposal.presented_at,own_shake,own_shake)).fetchone()
        if conflict:reasons.append('competing_shake_presentation')
    # A scheduled shake question also competes with older yes/no opportunities.
    # Uncertain delivery is held conservatively; explicit review creates a newer display.
    if proposal.presented_at and con.execute("SELECT 1 FROM sqlite_master WHERE name='dinner_shake_followups'").fetchone():
        question = con.execute('''SELECT 1 FROM dinner_shake_followups WHERE chat_guid=?
            AND local_date=? AND proposal_revision_id IS NULL AND status IN ('sending','delivered')
            AND julianday(COALESCE(delivered_at,started_at))>=julianday(?)''',
            (proposal.chat_guid,now.date().isoformat(),proposal.presented_at)).fetchone()
        if question:
            reasons.append('competing_shake_presentation')
    return reasons


def record_decision(con,guid,chat,proposal,reason,now,details=None):
    ingress=con.execute('SELECT presentation_id FROM confirmation_ingress WHERE source_event_id=?',(guid,)).fetchone()
    presentation=(con.execute('SELECT * FROM meal_report_presentations WHERE presentation_id=?',(ingress[0],)).fetchone() if ingress else latest_presentation(con,chat))
    con.execute('''INSERT OR IGNORE INTO meal_report_confirmation_decisions
        VALUES (?,?,?,?,?,?,?)''',(guid,chat,proposal.proposal_revision_id if proposal else None,
        presentation['presentation_id'] if presentation else None,reason,
        json.dumps(details or {},sort_keys=True),now.isoformat()))


def interrupt_for_report_prompt(con,chat,guid, *, in_transaction=False):
    """A new question replaces the prior yes/no opportunity."""
    if in_transaction and not con.in_transaction:
        raise ValueError('prompt interruption requires caller transaction')
    with (nullcontext() if in_transaction else con):
        con.execute("""UPDATE meal_report_presentations SET interrupted_by_source_event_id=?
            WHERE presentation_id=(SELECT max(presentation_id) FROM meal_report_presentations WHERE chat_guid=?)
            AND EXISTS (SELECT 1 FROM meal_report_proposals p WHERE p.proposal_revision_id=meal_report_presentations.proposal_revision_id
                AND p.status='awaiting_confirmation')""",(guid,chat))


def complete_presentation(con,proposal,generation,transport_guid,now):
    """Record physical completion once, including an obsolete attempt.

    Overlapping deliveries have no reliable visible order. An older first
    completion after a newer completed display requires fresh review; duplicate
    acknowledgements do not create another presentation or conflict.
    """
    completed=con.execute("""UPDATE meal_report_presentations SET presented_at=?,transport_guid=?
        WHERE proposal_revision_id=? AND delivery_generation=? AND presented_at IS NULL
        RETURNING presentation_id""",(now.isoformat(),transport_guid,proposal.proposal_revision_id,generation)).fetchone()
    latest=latest_presentation(con,proposal.chat_guid)
    if completed and latest and completed[0]<latest['presentation_id'] and latest['presented_at'] is not None:
        con.execute("UPDATE meal_report_presentations SET conflict_reason='out_of_order_delivery' WHERE presentation_id=?",(latest['presentation_id'],))


def admit_confirmation(con, message, now):
    """Freeze target evidence on first receipt. Never retarget a replay.

    A quote names one transport receipt. Unquoted approval needs a unique
    actionable target on the current channel, or a timestamped explicit review.
    History is retained, but is not an active competitor. Without source time,
    a prior completed display is evidence of possible delayed-reply ambiguity.
    Chronology rules out replies sent before a display; it never selects among
    multiple actionable subjects. Commit rechecks all authority/freshness guards.
    """
    if not message.message_guid or not message.chat_guid:
        return
    with con:
        con.execute('BEGIN IMMEDIATE')
        old=con.execute('SELECT chat_guid FROM confirmation_ingress WHERE source_event_id=?',(message.message_guid,)).fetchone()
        if old is not None:
            if old[0]!=message.chat_guid:
                from .durable_state import MealReportApplicationError
                raise MealReportApplicationError('inbound GUID belongs to another chat')
            return
        latest=latest_presentation(con,message.chat_guid)
        selected=latest
        reason=message.confirmation_metadata_error
        if message.reply_to_guid:
            matches=con.execute('SELECT * FROM meal_report_presentations WHERE chat_guid=? AND transport_guid=?',
                (message.chat_guid,message.reply_to_guid)).fetchall()
            selected=matches[0] if len(matches)==1 else None
            if selected is None:
                reason=reason or 'quoted_presentation_unknown'
        elif latest is not None:
            if message.sent_at is not None and latest['presented_at'] is not None and message.sent_at < datetime.fromisoformat(latest['presented_at']):
                reason='inbound_predates_latest_presentation'
            active = actionable_presentations(con, message.chat_guid, now)
            reviewed=(latest['receipt_source']=='explicit_review' and latest['presented_at'] is not None
                and message.sent_at is not None and message.sent_at>=datetime.fromisoformat(latest['presented_at']))
            if len(active)>1 and not reviewed and reason is None:
                reason='multiple_visible_proposals_require_target'
            prior=con.execute('''SELECT 1 FROM meal_report_presentations WHERE chat_guid=?
                AND presented_at IS NOT NULL AND presentation_id<?
                UNION ALL SELECT 1 FROM meal_report_proposals WHERE chat_guid=?
                AND proposal_revision_id!=? AND presented_at IS NOT NULL LIMIT 1''',
                (message.chat_guid,latest['presentation_id'],message.chat_guid,latest['proposal_revision_id'])).fetchone()
            if prior and latest['presented_at'] is not None and reason is None and (
                message.sent_at is None or message.sent_at<=datetime.fromisoformat(latest['presented_at'])):
                reason='source_chronology_required'
        if selected is not None:
            reason=reason or selected['conflict_reason']
        if selected is not None and selected['presented_at'] is None:
            reason=reason or 'presentation_not_completed'
        if selected is not None and message.sent_at is not None and selected['presented_at'] is not None and message.sent_at < datetime.fromisoformat(selected['presented_at']):
            reason=reason or 'inbound_predates_target_presentation'
        if message.sent_at is not None and message.sent_at>now:
            reason='inbound_timestamp_after_ingress'
        con.execute('INSERT INTO confirmation_ingress VALUES (?,?,?,?,?,?,?,?)',
            (message.message_guid,message.chat_guid,message.sent_at.isoformat() if message.sent_at else None,
             now.isoformat(),message.reply_to_guid,message.source_order,
             selected['presentation_id'] if selected else None,reason))


def actionable_presentations(con, chat, now):
    """Current bound opportunities, not an expiry/cleanup mutation of history.

    These are admission candidates only. Full frozen-fact and freshness checks
    still run in respond() under its write transaction immediately before commit.
    Never fall back from the latest channel receipt to an older candidate.
    """
    return con.execute('''SELECT r.* FROM meal_report_presentations r
        JOIN meal_report_proposals p ON p.proposal_revision_id=r.proposal_revision_id
        JOIN meal_plans m ON m.plan_id=p.plan_id
        WHERE r.chat_guid=? AND p.status='awaiting_confirmation'
        AND julianday(p.expires_at)>julianday(?)
        AND r.delivery_generation=p.delivery_generation
        AND r.presented_at IS NOT NULL AND p.presented_at IS NOT NULL
        AND p.delivery_state='sent' AND p.binding_valid=1
        AND r.payload_hash=p.payload_hash AND r.display_hash=p.display_hash
        AND r.conflict_reason IS NULL AND r.interrupted_by_source_event_id IS NULL
        AND ((COALESCE(json_extract(p.payload_json,'$.consumption_kind'),'meal')='meal' AND m.status='active')
          OR (json_extract(p.payload_json,'$.consumption_kind')='shake' AND (json_extract(p.payload_json,'$.shake_day')=1 OR EXISTS (
            SELECT 1 FROM shake_intake s WHERE s.chat_guid=p.chat_guid AND s.local_date=p.local_date
              AND ((s.shake_slot=json_extract(p.payload_json,'$.shake_slot') AND s.status='pending')
                OR json_extract(p.payload_json,'$.shake_day')=1)))))''',
        (chat,now.isoformat())).fetchall()
