"""Resolve delivered earlier meals before spending their unknown daily budget."""
from uuid import uuid4
from .meal_identity import canonical_meal_name
from .recommendation_delivery import definitely_not_accepted


class EarlierMealUnresolvedError(RuntimeError):
    pass


def require_resolved(state, day, meal):
    from .recommendation_scheduler import DEFAULT_RECOMMENDATION_DISPATCH_SCHEDULE
    slots=[o.meal_slot for o in DEFAULT_RECOMMENDATION_DISPATCH_SCHEDULE.opportunities_for(day)]
    slot=canonical_meal_name(meal)
    if slot not in slots:
        return
    unresolved=[]
    for earlier in slots[:slots.index(slot)]:
        plans=state._connection().execute("SELECT plan_id FROM meal_plans WHERE service_date=? AND meal_slot=? AND status='active'",(day.isoformat(),earlier)).fetchall()
        for row in plans:
            if state._reportable_delivery_state(row[0]) is not True:
                continue  # Never demand a response to an undelivered recommendation.
            reported=state._connection().execute("SELECT 1 FROM meal_report_applications WHERE plan_id=? AND application_kind='meal'",(row[0],)).fetchone()
            if not reported:
                unresolved.append(earlier)
                break
    if unresolved:
        raise EarlierMealUnresolvedError(f'Before I recommend {slot}, please finish reporting or confirming '+
            ', '.join(unresolved)+'. If you skipped that meal, tell me. I have not assumed zero intake.')


def request_resolution(state,sender,chat,day,slot,message,now):
    """One scheduler-owned request per next-meal opportunity; never retry uncertainty."""
    con=state._connection()
    con.execute('''CREATE TABLE IF NOT EXISTS meal_resolution_prompts (
        local_date TEXT NOT NULL, meal_slot TEXT NOT NULL, chat_guid TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('pending','sending','delivered')),
        message TEXT NOT NULL, delivery_token TEXT NOT NULL,
        PRIMARY KEY(local_date,meal_slot,chat_guid))''')
    key=(day.isoformat(),slot,chat)
    with con:
        con.execute('BEGIN IMMEDIATE')
        con.execute("INSERT OR IGNORE INTO meal_resolution_prompts VALUES (?,?,?,'pending',?,?)",(*key,message,str(uuid4())))
        row=con.execute('SELECT * FROM meal_resolution_prompts WHERE local_date=? AND meal_slot=? AND chat_guid=?',key).fetchone()
        if row['status']!='pending':
            return 'delivery_state_unknown' if row['status']=='sending' else 'unavailable'
        con.execute("UPDATE meal_resolution_prompts SET status='sending' WHERE local_date=? AND meal_slot=? AND chat_guid=?",key)
        from .confirmation_binding import interrupt_for_report_prompt
        interrupt_for_report_prompt(con,chat,'meal-resolution:'+row['delivery_token'],in_transaction=True)
    try:
        sender.send_text(chat,row['message'],temp_guid=row['delivery_token'])
    except Exception as error:
        if definitely_not_accepted(error):
            with con:
                con.execute("UPDATE meal_resolution_prompts SET status='pending' WHERE local_date=? AND meal_slot=? AND chat_guid=?",key)
        return 'delivery_failed' if definitely_not_accepted(error) else 'delivery_state_unknown'
    with con:
        con.execute("UPDATE meal_resolution_prompts SET status='delivered' WHERE local_date=? AND meal_slot=? AND chat_guid=?",key)

    return 'unavailable'
