"""One durable evening nudge; frozen proposals keep their real approval protocol."""
from datetime import date, datetime
from uuid import uuid4

from .application_clock import NUTRITION_APPLICATION_TIMEZONE
from .meal_report_proposal import MealReportProposalStore
from .recommendation_delivery import definitely_not_accepted

SCHEMA = '''CREATE TABLE IF NOT EXISTS dinner_shake_followups (
    local_date TEXT NOT NULL, chat_guid TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending','sending','delivered','cancelled')),
    message TEXT NOT NULL, delivery_token TEXT NOT NULL, claim_token TEXT,
    proposal_revision_id TEXT, proposal_generation INTEGER, transport_guid TEXT,
    created_at TEXT NOT NULL, started_at TEXT, delivered_at TEXT,
    PRIMARY KEY(local_date,chat_guid))'''

QUESTION = ('Did you drink your dinner shake? Tell me if you had it or skipped it so I can '
            'finish today’s summary. If it is still unconfirmed at 11 PM, '
            'I’ll send the summary without it.')


def latest_followup(state, day, chat):
    con = state._connection()
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name='dinner_shake_followups'").fetchone():
        return None
    row = con.execute('SELECT * FROM dinner_shake_followups WHERE local_date=? AND chat_guid=?',
                      (day, chat)).fetchone()
    return dict(row) if row is not None else None


def question_owns_reply(state, chat, guid, now):
    """A reply to a delivered question is interpretation, never approval of an older report."""
    row = latest_followup(state, now.date().isoformat(), chat)
    if not row or row['status']!='delivered' or row['proposal_revision_id'] is not None:
        return False
    con = state._connection()
    ingress = con.execute('SELECT * FROM confirmation_ingress WHERE source_event_id=?',(guid,)).fetchone()
    if ingress is None:
        return False
    if ingress['reply_to_guid']:
        return (ingress['reply_to_guid']==row['transport_guid']
                and ingress['reason_code'] in {None,'quoted_presentation_unknown'}
                and ingress['sent_at'] is not None
                and datetime.fromisoformat(ingress['sent_at'])>=datetime.fromisoformat(row['delivered_at']))
    if ingress['reason_code'] not in {None,'multiple_visible_proposals_require_target'} or ingress['sent_at'] is None:
        return False
    if datetime.fromisoformat(ingress['sent_at']) < datetime.fromisoformat(row['delivered_at']):
        return False
    newer = con.execute('''SELECT 1 FROM meal_report_presentations WHERE chat_guid=?
        AND julianday(started_at)>=julianday(?)
        UNION ALL SELECT 1 FROM meal_report_message_events WHERE chat_guid=?
        AND julianday(processed_at)>=julianday(?) LIMIT 1''',
        (chat,row['delivered_at'],chat,row['delivered_at'])).fetchone()
    return newer is None


class DinnerShakeFollowup:
    def __init__(self, state, sender, chat, clock, known_failure=definitely_not_accepted):
        self.state, self.sender, self.chat, self.clock = state, sender, chat, clock
        self.known_failure = known_failure
        self.con = state._connection()
        self.con.execute(SCHEMA)

    def run_once(self, day):
        from .daily_summary import SUMMARY_TIME, CUTOFF_TIME
        now = self.clock.now().astimezone(NUTRITION_APPLICATION_TIMEZONE)
        if day != now.date().isoformat() or not SUMMARY_TIME <= now.time() < CUTOFF_TIME:
            return None
        con, claim = self.con, str(uuid4())
        store = MealReportProposalStore(self.state)
        proposal = None
        try:
            con.execute('BEGIN IMMEDIATE')
            sunday=date.fromisoformat(day).weekday()==6
            subject = con.execute("""SELECT status FROM shake_intake WHERE local_date=?
                AND chat_guid=? AND (shake_slot='dinner_shake' OR ?) AND status='pending'""", (day,self.chat,sunday)).fetchone()
            if sunday:
                from .sunday_shakes import subjects
                if any(r is None or r['status']=='pending' for r in subjects(self.state,date.fromisoformat(day),self.chat)):
                    subject={'status':'pending'}
            prior = latest_followup(self.state, day, self.chat)
            if prior and prior['status'] in {'delivered','cancelled','sending'}:
                con.rollback()
                return self._result(day, 'delivery_state_unknown') if prior['status']=='sending' else None
            if subject is None or subject['status'] != 'pending':
                if prior:
                    con.execute("UPDATE dinner_shake_followups SET status='cancelled' WHERE local_date=? AND chat_guid=?",(day,self.chat))
                con.commit()
                return None
            proposals = [p for p in store.pending(self.chat)
                if p.payload.get('consumption_kind')=='shake'
                and p.payload['local_date']==day
                and (bool(p.payload.get('shake_day')) if sunday else p.payload['shake_slot']=='dinner_shake')
                and datetime.fromisoformat(p.expires_at)>now]
            if len(proposals)>1:
                con.rollback()  # Do not choose among competing confirmations.
                return self._result(day, 'delivery_state_unknown')
            proposal = proposals[0] if proposals else None
            proposal_id = proposal.proposal_revision_id if proposal else None
            if prior and prior['proposal_revision_id'] != proposal_id:
                con.execute("UPDATE dinner_shake_followups SET status='cancelled' WHERE local_date=? AND chat_guid=?",(day,self.chat))
                con.commit()  # A retry must never switch a frozen message to another target.
                return None
            from .sunday_shakes import QUESTION as SUNDAY_QUESTION
            message = prior['message'] if prior else (proposal.confirmation_text if proposal else (SUNDAY_QUESTION if sunday else QUESTION))
            token = prior['delivery_token'] if prior else str(uuid4())
            if not prior:
                con.execute('''INSERT INTO dinner_shake_followups
                    (local_date,chat_guid,status,message,delivery_token,proposal_revision_id,created_at)
                    VALUES (?,?,'pending',?,?,?,?)''',
                    (day,self.chat,message,token,proposal_id,now.isoformat()))
            generation = (store.mark_delivery(proposal,'uncertain',now,in_transaction=True)
                          if proposal else None)
            if proposal is None:
                # Preserve the existing channel guard even for older readers of saved state.
                from .confirmation_binding import interrupt_for_report_prompt
                interrupt_for_report_prompt(con,self.chat,'dinner-shake-followup:'+token,
                                            in_transaction=True)
            con.execute("""UPDATE dinner_shake_followups SET status='sending',claim_token=?,
                proposal_generation=?,started_at=? WHERE local_date=? AND chat_guid=?""",
                (claim,generation,now.isoformat(),day,self.chat))
            con.commit()  # Claim and confirmation presentation become durable together.
        except BaseException:
            con.rollback()
            raise
        try:
            receipt = self.sender.send_text(self.chat,message,temp_guid=token)
        except Exception as error:
            known = self.known_failure(error)
            if known:
                with con:
                    con.execute("""UPDATE dinner_shake_followups SET status='pending',claim_token=NULL
                        WHERE local_date=? AND chat_guid=? AND status='sending' AND claim_token=?""",
                        (day,self.chat,claim))
            return self._result(day, 'delivery_failed' if known else 'delivery_state_unknown',
                                error_type=type(error).__name__)
        # Use the same real-receipt extraction and presentation registration as meal replies.
        from .messaging.meal_workflow import _confirmation_transport_guid
        guid = _confirmation_transport_guid(receipt)
        try:
            con.execute('BEGIN IMMEDIATE')
            owned = con.execute("""SELECT 1 FROM dinner_shake_followups WHERE local_date=?
                AND chat_guid=? AND status='sending' AND claim_token=?""", (day,self.chat,claim)).fetchone()
            if not owned:
                con.rollback()
                return self._result(day,'delivery_state_unknown')
            delivered_at = self.clock.now()
            if proposal:
                store.mark_delivery(proposal,'sent',delivered_at,generation=generation,
                                    transport_guid=guid,in_transaction=True)
            con.execute("""UPDATE dinner_shake_followups SET status='delivered',delivered_at=?,transport_guid=?
                WHERE local_date=? AND chat_guid=? AND claim_token=?""",
                (delivered_at.isoformat(),guid,day,self.chat,claim))
            con.commit()
        except BaseException:
            con.rollback()
            raise
        return self._result(day,'delivered')

    @staticmethod
    def _result(day, outcome, **details):
        return dict(local_date=day,kind='dinner_shake_reminder',outcome=outcome,**details)
