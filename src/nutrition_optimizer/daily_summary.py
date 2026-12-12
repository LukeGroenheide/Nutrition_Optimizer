"""Python-owned daily totals and durable, deferred 21:30 Detroit delivery."""
from datetime import date, time
from uuid import uuid4

from .application_clock import NUTRITION_APPLICATION_TIMEZONE
from .recommendation_delivery import definitely_not_accepted
from .interaction_observer import observe

SUMMARY_TIME = time(21, 30)
CUTOFF_TIME = time(23)


def summary_cutoff_reached(day, now):
    """Use the Detroit calendar even when an instant is expressed in UTC."""
    now = now.astimezone(NUTRITION_APPLICATION_TIMEZONE)
    return day < now.date() or (day == now.date() and now.time() >= CUTOFF_TIME)


SCHEMA = '''CREATE TABLE IF NOT EXISTS daily_summary_dispatches (
    local_date TEXT NOT NULL, chat_guid TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('waiting','pending','sending','delivered')),
    message TEXT, delivery_token TEXT NOT NULL, claim_token TEXT,
    created_at TEXT NOT NULL, prepared_at TEXT, started_at TEXT, delivered_at TEXT,
    PRIMARY KEY(local_date,chat_guid))'''


def deferred_dinner_shakes(state, chat_guid, today):
    """Retain dated late-report targets after the summary's evening cutoff."""
    con = state._connection()
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='daily_summary_dispatches'").fetchone():
        return ()
    return tuple(con.execute('''SELECT s.* FROM shake_intake s
        JOIN daily_summary_dispatches d USING(local_date,chat_guid)
        WHERE s.chat_guid=? AND s.local_date<? AND s.shake_slot='dinner_shake'
        AND s.status='pending' ORDER BY s.local_date''',
        (chat_guid, today.isoformat())).fetchall())


def render_daily_summary(state, day, targets, *, as_of=None, chat_guid=None):
    con = state._connection()
    owns_read = not con.in_transaction
    if owns_read:
        con.execute('BEGIN')
    try:
        return _render_daily_summary(state,day,targets,as_of=as_of,chat_guid=chat_guid)
    finally:
        if owns_read:
            con.rollback()  # Release the read snapshot without committing caller writes.


def _render_daily_summary(state, day, targets, *, as_of=None, chat_guid=None):
    """Confirmed meals plus confirmed shakes; missing intake is not assumed zero."""
    from .recommendation_scheduler import DEFAULT_RECOMMENDATION_DISPATCH_SCHEDULE
    totals = state.load_actual_daily_nutrients(day)
    def number(value):
        if value is None:
            return 'unknown'
        text = format(value, '.1f')
        return text.rstrip('0').rstrip('.') if '.' in text else text
    heading = f'Daily summary for {day.isoformat()}'
    if as_of is not None:
        local_as_of = as_of.astimezone(NUTRITION_APPLICATION_TIMEZONE)
        stamp = local_as_of.strftime('%H:%M' if local_as_of.date() == day else '%Y-%m-%d %H:%M')
        heading += f' (as of {stamp} Detroit)'
    lines = [heading + ':', 'Confirmed intake / daily goal',
        f'Calories: {number(totals.calories_kcal)} / {number(targets.calories_kcal)} kcal',
        f'Protein: {number(totals.protein_g)} / {number(targets.protein_g)} g',
        f'Carbs: {number(totals.carbohydrates_g)} / {number(targets.carbohydrates_g)} g',
        f'Fat: {number(totals.fat_g)} / {number(targets.fat_g)} g']
    if targets.minimums.dietary_fiber_g is not None:
        # Personal summary policy: count food fiber; shakes retain their saved macros.
        food_fiber = state.load_recommendation_ledger(day).total_consumed_nutrients.dietary_fiber_g
        lines.append(f'Fiber (food only): {number(food_fiber)} / {number(targets.minimums.dietary_fiber_g)} g minimum')
    con = state._connection()
    reported = {r[0] for r in con.execute('''SELECT DISTINCT p.meal_slot FROM meal_plans p
        JOIN meal_report_applications a USING(plan_id)
        WHERE p.service_date=? AND a.application_kind='meal' ''', (day.isoformat(),))}
    missing = [o.meal_slot for o in DEFAULT_RECOMMENDATION_DISPATCH_SCHEDULE.opportunities_for(day)
               if o.meal_slot not in reported]
    lines.append('Includes confirmed meals and shakes only; unconfirmed reports are excluded.')
    if missing:
        lines.append('Unreported meals (intake unknown): ' + ', '.join(missing) + '.')
    parameters = [day.isoformat()]
    scope = ''
    if chat_guid is not None:
        scope = ' AND chat_guid=?'; parameters.append(chat_guid)
    pending = [r[0].removesuffix('_shake') for r in con.execute(
        "SELECT shake_slot FROM shake_intake WHERE local_date=? AND status='pending'" + scope, parameters)]
    if day.weekday()==6:
        from .sunday_shakes import SLOTS
        for slot in SLOTS:
            if state.load_shake(day,slot) is None and slot.removesuffix('_shake') not in pending:
                pending.append(slot.removesuffix('_shake'))
    if pending:
        if day.weekday()==6 and as_of is not None and summary_cutoff_reached(day,local_as_of):
            lines.append('Sunday shakes not confirmed by 11:00 PM ('+', '.join(pending)+'); excluded from totals.')
            pending=[]
        if 'dinner' in pending and as_of is not None and summary_cutoff_reached(day, local_as_of):
            lines.append('Dinner shake not confirmed by 11:00 PM; excluded from totals.')
            pending.remove('dinner')
    if pending:
        lines.append('Unresolved shakes (not included): ' + ', '.join(pending) + '.')
    return '\n'.join(lines)


class DailySummaryDispatcher:
    """One immutable outbound per day/chat; uncertain sends are never auto-retried."""
    def __init__(self, state, sender, chat_guid, clock, target_loader,
                 is_known_delivery_failure=definitely_not_accepted):
        self.state, self.sender, self.chat = state, sender, chat_guid
        self.clock, self.target_loader = clock, target_loader
        self.known_failure = is_known_delivery_failure
        self.con = state._connection()
        self.con.execute(SCHEMA)
        from .dinner_shake_followup import DinnerShakeFollowup
        self.followup = DinnerShakeFollowup(state,sender,chat_guid,clock,is_known_delivery_failure)

    def _waiting_for_shake(self, day):
        sunday=date.fromisoformat(day).weekday()==6
        if sunday:
            from .sunday_shakes import subjects
            return any(r is None or r['status']=='pending' for r in subjects(self.state,date.fromisoformat(day),self.chat))
        row = self.con.execute('''SELECT 1 FROM shake_intake
            WHERE local_date=? AND (shake_slot='dinner_shake' OR ?) AND chat_guid=?
            AND status='pending' ''', (day,sunday,self.chat)).fetchone()
        return row is not None

    def run_once(self, *, expired_only=False, remind=True):
        now = self.clock.now().astimezone(NUTRITION_APPLICATION_TIMEZONE)
        # Persist the wait until resolution or 23:00 Detroit on this same date.
        if now.time() >= SUMMARY_TIME and (not expired_only or now.time() >= CUTOFF_TIME):
            with self.con:
                self.con.execute('''INSERT OR IGNORE INTO daily_summary_dispatches
                    (local_date,chat_guid,status,delivery_token,created_at)
                    VALUES (?,?,'waiting',?,?)''', (now.date().isoformat(), self.chat,str(uuid4()),now.isoformat()))
        comparison = '<' if expired_only and now.time() < CUTOFF_TIME else '<='
        days = [r[0] for r in self.con.execute(f'''SELECT local_date FROM daily_summary_dispatches
            WHERE chat_guid=? AND local_date{comparison}? AND status!='delivered' ORDER BY local_date''',
            (self.chat, now.date().isoformat()))]
        results = []
        for day in days:
            result = self._dispatch(day)
            results.append(result)
            if remind and not expired_only and result['outcome']=='waiting_for_dinner_shake':
                reminder = self.followup.run_once(day)
                if reminder is not None:
                    results.append(reminder)
        results = tuple(results)
        if results:
            observe('daily_summary_delivery', results)
        return results

    def _dispatch(self, day):
        con = self.con
        claim = str(uuid4())
        now = self.clock.now().astimezone(NUTRITION_APPLICATION_TIMEZONE)
        if day == now.date().isoformat() and now.time().replace(tzinfo=None) < SUMMARY_TIME:
            return dict(local_date=day,outcome='not_due')
        try:
            con.execute('BEGIN IMMEDIATE')
            row = con.execute('SELECT * FROM daily_summary_dispatches WHERE local_date=? AND chat_guid=?',
                              (day,self.chat)).fetchone()
            if row['status'] in {'sending','delivered'}:
                con.rollback()
                return dict(local_date=day,outcome='delivery_state_unknown' if row['status']=='sending' else 'already_delivered')
            if not summary_cutoff_reached(date.fromisoformat(day), now) and self._waiting_for_shake(day):
                con.rollback()
                return dict(local_date=day,outcome='waiting_for_dinner_shake')
            message = row['message']
            if message is None:
                message = render_daily_summary(self.state,date.fromisoformat(day),self.target_loader(),
                                               as_of=now,chat_guid=self.chat)
            con.execute('''UPDATE daily_summary_dispatches SET status='sending',message=?,claim_token=?,
                prepared_at=COALESCE(prepared_at,?),started_at=? WHERE local_date=? AND chat_guid=?''',
                (message,claim,now.isoformat(),now.isoformat(),day,self.chat))
            token = row['delivery_token']
            con.commit()
        except BaseException:
            con.rollback()
            raise
        # No database lock spans transport. Only this invocation owns this claim.
        try:
            self.sender.send_text(self.chat,message,temp_guid=token)
        except Exception as error:
            known = self.known_failure(error)
            if known:
                with con:
                    con.execute('''UPDATE daily_summary_dispatches SET status='pending',claim_token=NULL
                        WHERE local_date=? AND chat_guid=? AND status='sending' AND claim_token=?''',
                        (day,self.chat,claim))
            return dict(local_date=day,outcome='delivery_failed' if known else 'delivery_state_unknown',
                        error_type=type(error).__name__)
        with con:
            changed = con.execute('''UPDATE daily_summary_dispatches SET status='delivered',delivered_at=?
                WHERE local_date=? AND chat_guid=? AND status='sending' AND claim_token=?''',
                (self.clock.now().isoformat(),day,self.chat,claim)).rowcount
        return dict(local_date=day,outcome='delivered' if changed else 'delivery_state_unknown')
