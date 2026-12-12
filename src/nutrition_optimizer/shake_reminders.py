"""Recover an omitted post-meal reminder through its existing durable claim."""
def recover_shake_reminders(state,sender,chat_guid,clock):
    day=clock.now().date()
    plans=state._connection().execute("""SELECT plan_id FROM meal_plans
        WHERE service_date=? AND status='applied'
          AND meal_slot IN ('breakfast','brunch','dinner') ORDER BY created_at,plan_id""",
        (day.isoformat(),)).fetchall()
    for row in plans:
        if state.claim_shake_reminder(row[0],chat_guid,claimed_at=clock.now()):
            # Never re-send an existing claim, including an uncertain delivery.
            sender.send_text(chat_guid,'Drink a shake')
            state.mark_shake_reminder_delivered(row[0],chat_guid,delivered_at=clock.now())
