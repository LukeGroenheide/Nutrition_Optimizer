"""Sunday's two independent shakes, reviewed together at the shared approval boundary."""
from datetime import date, datetime, time, timedelta
from uuid import uuid4

from .application_clock import NUTRITION_APPLICATION_TIMEZONE
from .durable_state import MealReportApplicationError
from .shake_proposal import SHAKE_DEFINITION

SLOTS = ('breakfast_shake', 'dinner_shake')
QUESTION = ('Did you have both shakes today — one in the morning before brunch and one tonight? '
            'Tell me if you had both, just one (morning or night), or neither. '
            'Unconfirmed shakes will be excluded from the summary at 11 PM.')


def subjects(state, day, chat):
    rows = [state.load_shake(day, slot) for slot in SLOTS]
    if any(r is not None and r['chat_guid'] != chat for r in rows):
        raise MealReportApplicationError('shake day belongs to another chat')
    return [dict(r) if r is not None else None for r in rows]


def render(slots, day):
    when = {'breakfast_shake':'morning (before brunch)', 'dinner_shake':'night'}
    details = ', '.join(when[s] for s in slots) if slots else 'neither morning nor night'
    from decimal import Decimal
    macros = ', '.join(f'{Decimal(SHAKE_DEFINITION[k])*len(slots):g} {unit}'
        for k,unit in [('calories_kcal','kcal'),('protein_g','g protein'),
                       ('carbohydrates_g','g carbohydrates'),('fat_g','g fat')])
    return (f'Confirm your Sunday shakes for {day}:\n'
        f'- {len(slots)} shakes total: {details}.\n'
        f'- Serious Mass Chocolate shake totals: {macros}.\n'
        'This is your total for the day, including any shake already logged. '
        'Reply yes to confirm, or tell me what to correct.')


def fresh(state, proposal):
    from .meal_report_proposal import fingerprint
    p=proposal.payload
    return fingerprint(subjects(state,date.fromisoformat(p['local_date']),proposal.chat_guid)) == p['shake_day_baseline']


def freeze(store, *, chat_guid, day, slots, source_event_id, clock, check=None):
    from .meal_report_proposal import canonical, fingerprint, _text_hash, ProposalTurn
    now=clock.now(); con=store.connection
    if len(set(slots))!=len(slots) or any(s not in SLOTS for s in slots):
        raise MealReportApplicationError('invalid daily shake slots')
    slots=[s for s in SLOTS if s in slots]
    try:
        con.execute('BEGIN IMMEDIATE')
        replay=store._replay(source_event_id,chat_guid)
        if replay:
            con.rollback();return replay
        if check:check()
        if day>now.date() or (day<now.date() and not con.execute(
            'SELECT 1 FROM daily_summary_dispatches WHERE local_date=? AND chat_guid=?',
            (day.isoformat(),chat_guid)).fetchone()):
            raise MealReportApplicationError('shake day has no reporting context')
        if day.weekday()!=6:
            raise MealReportApplicationError('joint shake review is Sunday only')
        subjects(store.state,day,chat_guid)
        pending=[p for p in store.pending(chat_guid) if p.payload['local_date']==day.isoformat()
                 and p.payload['meal_slot'] in ('breakfast','dinner')]
        meal=next((p for p in pending if p.payload.get('consumption_kind')!='shake' and p.payload['meal_slot']=='dinner'),None)
        if meal:
            event=store._event(source_event_id,chat_guid,meal,
                'Finish or cancel the pending dinner confirmation before reviewing Sunday shakes.',
                'proposal_blocked',now)
            con.commit();return ProposalTurn(event,meal)
        origin=con.execute('''SELECT plan_id FROM meal_plans WHERE service_date=?
            ORDER BY (status='applied') DESC,created_at,plan_id LIMIT 1''',
            (day.isoformat(),)).fetchone()
        if origin is None:
            raise MealReportApplicationError('no meal context is available for the shake report')
        for p in pending:
            if p.payload.get('consumption_kind')=='shake':
                con.execute("UPDATE meal_report_proposals SET status='superseded',resolved_at=? WHERE proposal_revision_id=?",(now.isoformat(),p.proposal_revision_id))
        revision=str(uuid4()); baseline=fingerprint(subjects(store.state,day,chat_guid))
        payload=dict(version=1,consumption_kind='shake',shake_day=True,definition_version=1,
            definition=SHAKE_DEFINITION,shake_slots=slots,shake_slot='daily_shakes',shake_day_baseline=baseline,
            chat_guid=chat_guid,local_date=day.isoformat(),meal_slot='dinner',plan_id=origin[0],
            draft_id=None,draft_revision=None,state_fingerprint=baseline,
            planned=[],additional=[],source_guids=[source_event_id])
        text=render(slots,day.isoformat())
        expires=datetime.combine(now.date()+timedelta(days=1),time.min,NUTRITION_APPLICATION_TIMEZONE)
        con.execute('''INSERT INTO meal_report_proposals
            (proposal_revision_id,proposal_id,revision,chat_guid,local_date,meal_slot,plan_id,
             payload_json,payload_hash,state_fingerprint,confirmation_text,renderer_version,
             display_hash,creation_source_event_id,status,delivery_state,created_at,expires_at)
            VALUES(?,?,0,?,?,?,?,?,?,?,?,1,?,?,'awaiting_confirmation','pending',?,?)''',
            (revision,str(uuid4()),chat_guid,day.isoformat(),'dinner',origin[0],canonical(payload),
             fingerprint(payload),baseline,text,_text_hash(text),source_event_id,now.isoformat(),expires.isoformat()))
        proposal=store.load(revision)
        event=store._event(source_event_id,chat_guid,proposal,text,'proposal_created',now)
        con.commit();return ProposalTurn(event,proposal)
    except BaseException:
        con.rollback();raise


def commit(store, proposal, guid, now):
    """The shared proposal transaction atomically applies the whole dated total."""
    p=proposal.payload;con=store.connection
    slots=p['shake_slots']
    if (p.get('definition_version')!=1 or p.get('definition')!=SHAKE_DEFINITION
        or len(set(slots))!=len(slots) or any(s not in SLOTS for s in slots)
        or date.fromisoformat(p['local_date']).weekday()!=6
        or proposal.confirmation_text!=render(slots,p['local_date']) or not fresh(store.state,proposal)):
        raise MealReportApplicationError('Sunday shake report changed or has invalid authority')
    for slot in SLOTS:
        row=store.state.load_shake(date.fromisoformat(p['local_date']),slot)
        desired='confirmed' if slot in slots else 'skipped'
        if row is not None and row['status']==desired:
            continue  # Keep the original receipt and exact macros for an already logged shake.
        definition=SHAKE_DEFINITION if desired=='confirmed' else dict.fromkeys(SHAKE_DEFINITION)
        if row is None:
            receipt=con.execute('''SELECT started_at,presented_at,transport_guid FROM meal_report_presentations
                WHERE proposal_revision_id=? AND delivery_generation=?''',
                (proposal.proposal_revision_id,proposal.delivery_generation)).fetchone()
            if receipt is None or not receipt['presented_at'] or not receipt['transport_guid']:
                raise MealReportApplicationError('shake total has no real presentation receipt')
            con.execute('''INSERT INTO shake_intake
                (local_date,shake_slot,chat_guid,reminder_claimed_at,reminder_delivered_at,status,resolved_at,
                 resolution_source_event_id,product_name,calories_kcal,protein_g,carbohydrates_g,fat_g)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (p['local_date'],slot,proposal.chat_guid,receipt['started_at'],receipt['presented_at'],desired,
                 now.isoformat(),guid+':'+slot,*(definition[k] for k in
                 ('product_name','calories_kcal','protein_g','carbohydrates_g','fat_g'))))
            continue
        changed=con.execute('''UPDATE shake_intake SET status=?,resolved_at=?,resolution_source_event_id=?,
            product_name=?,calories_kcal=?,protein_g=?,carbohydrates_g=?,fat_g=?
            WHERE local_date=? AND shake_slot=? AND chat_guid=?''',
            (desired,now.isoformat(),guid+':'+slot,*(definition[k] for k in
             ('product_name','calories_kcal','protein_g','carbohydrates_g','fat_g')),
             p['local_date'],slot,proposal.chat_guid)).rowcount
        if changed!=1:raise MealReportApplicationError('Sunday shake subject disappeared')
    con.execute("UPDATE meal_report_proposals SET status='committed',resolved_at=?,confirmation_source_event_id=?,application_source_event_id=? WHERE proposal_revision_id=? AND status='awaiting_confirmation'",(now.isoformat(),guid,guid,proposal.proposal_revision_id))
    con.execute("INSERT INTO meal_report_applications(source_event_id,plan_id,applied_at,application_kind) VALUES(?,?,?,'shake')",(guid,proposal.plan_id,now.isoformat()))
