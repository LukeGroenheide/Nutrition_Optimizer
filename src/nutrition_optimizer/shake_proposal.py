"""Fixed shake consumption uses the shared immutable proposal/approval boundary."""
from datetime import datetime, time, timedelta
from uuid import uuid4

from .application_clock import NUTRITION_APPLICATION_TIMEZONE
from .durable_state import MealReportApplicationError

# Existing approved definition, unchanged. Frozen into each consumption proposal.
SHAKE_DEFINITION = dict(product_name='Serious Mass Chocolate shake', calories_kcal='580',
                        protein_g='23', carbohydrates_g='116', fat_g='3')


def freeze_shake(store, *, chat_guid, shake_slot, source_event_id, clock, check=None, service_date=None):
    from .meal_report_proposal import canonical, fingerprint, _text_hash, ProposalTurn
    now=clock.now(); con=store.connection
    day = service_date or now.date()
    try:
        con.execute('BEGIN IMMEDIATE')
        replay=store._replay(source_event_id,chat_guid)
        if replay:
            con.rollback(); return replay
        if check:
            check()
        if day != now.date():
            from .daily_summary import deferred_dinner_shakes
            if not any(r['local_date']==day.isoformat() and r['shake_slot']==shake_slot
                       for r in deferred_dinner_shakes(store.state,chat_guid,now.date())):
                raise MealReportApplicationError('prior-day shake has no summary context')
        subject=store.state.load_shake(day,shake_slot)
        if subject is None or subject['chat_guid']!=chat_guid or subject['status']!='pending':
            raise MealReportApplicationError('shake is not pending for this chat and day')
        slot=shake_slot.removesuffix('_shake')
        con.execute("""UPDATE meal_report_proposals SET status='stale',resolved_at=?
            WHERE chat_guid=? AND local_date=? AND meal_slot=? AND status='awaiting_confirmation'
            AND julianday(expires_at)<=julianday(?)""", (now.isoformat(),chat_guid,day.isoformat(),slot,now.isoformat()))
        pending=[p for p in store.pending(chat_guid) if p.payload['local_date']==day.isoformat() and p.payload['meal_slot']==slot]
        if pending:
            proposal=pending[0]
            reply=proposal.confirmation_text if proposal.payload.get('consumption_kind')=='shake' else 'Finish or cancel the pending meal report before reporting this shake.'
            event=store._event(source_event_id,chat_guid,proposal,reply,'proposal_blocked',now)
            con.commit(); return ProposalTurn(event,proposal)
        origin=con.execute("SELECT plan_id FROM meal_plans WHERE service_date=? AND meal_slot=? AND status='applied' ORDER BY created_at,plan_id LIMIT 1",(day.isoformat(),slot)).fetchone()
        if origin is None:
            raise MealReportApplicationError('pending shake lacks its applied meal origin')
        revision=str(uuid4()); subject_hash=fingerprint(dict(local_date=day,shake_slot=shake_slot,chat_guid=chat_guid,definition=SHAKE_DEFINITION))
        payload=dict(version=1,consumption_kind='shake',definition_version=1,definition=SHAKE_DEFINITION,
            chat_guid=chat_guid,local_date=day.isoformat(),meal_slot=slot,plan_id=origin[0],
            draft_id=None,draft_revision=None,state_fingerprint=subject_hash,shake_slot=shake_slot,
            planned=[],additional=[],source_guids=[source_event_id])
        text=render_shake(slot,day.isoformat())
        expires=datetime.combine(now.date()+timedelta(days=1),time.min,NUTRITION_APPLICATION_TIMEZONE)
        con.execute('''INSERT INTO meal_report_proposals
            (proposal_revision_id,proposal_id,revision,chat_guid,local_date,meal_slot,plan_id,
             payload_json,payload_hash,state_fingerprint,confirmation_text,renderer_version,
             display_hash,creation_source_event_id,status,delivery_state,created_at,expires_at)
            VALUES(?,?,0,?,?,?,?,?,?,?,?,1,?,?,'awaiting_confirmation','pending',?,?)''',
            (revision,str(uuid4()),chat_guid,day.isoformat(),slot,origin[0],canonical(payload),fingerprint(payload),subject_hash,text,
             _text_hash(text),source_event_id,now.isoformat(),expires.isoformat()))
        proposal=store.load(revision)
        event=store._event(source_event_id,chat_guid,proposal,text,'proposal_created',now)
        con.commit(); return ProposalTurn(event,proposal)
    except BaseException:
        con.rollback(); raise


def render_shake(slot, day):
    return (f'Confirm your {slot} shake for {day}:\n'
        '- Serious Mass Chocolate shake: 580 kcal, 23 g protein, 116 g carbohydrates, 3 g fat.\n'
        'Is that right? Reply yes to confirm or no to cancel.')


def commit_shake(store, proposal, guid, now):
    """Caller owns BEGIN IMMEDIATE; all writes roll back together."""
    data=proposal.payload; con=store.connection
    if (data.get('definition_version')!=1 or data.get('definition')!=SHAKE_DEFINITION
        or proposal.confirmation_text != render_shake(data['meal_slot'],data['local_date'])):
        raise MealReportApplicationError('unsupported frozen shake definition')
    if con.execute('''UPDATE shake_intake SET status='confirmed',resolved_at=?,resolution_source_event_id=?,
            product_name=?,calories_kcal=?,protein_g=?,carbohydrates_g=?,fat_g=?
            WHERE local_date=? AND shake_slot=? AND chat_guid=? AND status='pending' ''',
            (now.isoformat(),guid,*(data['definition'][k] for k in ('product_name','calories_kcal','protein_g','carbohydrates_g','fat_g')),
             data['local_date'],data['shake_slot'],proposal.chat_guid)).rowcount!=1:
        raise MealReportApplicationError('shake is no longer pending')
    con.execute("UPDATE meal_report_proposals SET status='committed',resolved_at=?,confirmation_source_event_id=?,application_source_event_id=? WHERE proposal_revision_id=? AND status='awaiting_confirmation'",(now.isoformat(),guid,guid,proposal.proposal_revision_id))
    con.execute("INSERT INTO meal_report_applications(source_event_id,plan_id,applied_at,application_kind) VALUES(?,?,?,'shake')",(guid,proposal.plan_id,now.isoformat()))
