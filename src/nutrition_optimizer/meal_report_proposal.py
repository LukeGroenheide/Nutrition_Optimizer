"""Durable frozen meal reports and deterministic approval; never parses meal English.

The only language protocol here is a whole-message yes/no. Compound turns are
held for the later semantic revision phase. Model calls never run under this lock.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, localcontext
from enum import Enum
import hashlib
import json
import logging
import os
from uuid import uuid4

from .application_clock import NUTRITION_APPLICATION_TIMEZONE
from .durable_state import (
    AppliedMealReport, DraftPlannedItem, DraftUnplannedItem, DurableMealState,
    MealReportApplicationError, MealReportDraftConflictError, MealReportStateGuard, MealReportMessageEvent,
)
from .missing_catalog import HistoricalRecipeOffer
from .nutrition.models import SourceIdentifier
from .portion_interpretation import _canonical_ounce_unit

CURRENT_QUANTITY_DISPLAY_POLICY = 'quantity_evidence_mixed_v4'

CONFIRMATION_ENABLED_ENV_VAR = 'NUTRITION_OPTIMIZER_REPORT_CONFIRMATION_ENABLED'
CONFIRMATION_CHAT_ENV_VAR = 'NUTRITION_OPTIMIZER_REPORT_CONFIRMATION_CHAT_GUID'
STALE_REPLY = "That proposed meal report is no longer current. I haven't logged it. Please send a new report."
BLOCKED_REPLY = "A meal report is awaiting confirmation. Reply yes to confirm or no to cancel. Reply show report to see it again or cancel report to withdraw it explicitly. Other replies cannot change this proposal yet; nothing new was logged."


@dataclass(frozen=True)
class ReportConfirmationConfig:
    enabled: bool = False
    chat_guid: str | None = None

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('confirmation enabled must be boolean')
        if self.chat_guid is not None and (
            not isinstance(self.chat_guid, str) or not self.chat_guid.strip()
            or self.chat_guid != self.chat_guid.strip()
            or any(c in self.chat_guid for c in '*?,\n\r')
        ):
            raise ValueError('confirmation requires one exact chat GUID')
        if self.enabled and self.chat_guid is None:
            raise ValueError('enabled confirmation needs an exact chat')

    def accepts(self, chat_guid):
        return self.enabled and self.chat_guid == chat_guid

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None):
        env = os.environ if environ is None else environ
        try:
            value = env.get(CONFIRMATION_ENABLED_ENV_VAR, 'false').strip().casefold()
            if value not in {'true', 'false'}:
                raise ValueError('invalid confirmation boolean')
            return cls(value == 'true', env.get(CONFIRMATION_CHAT_ENV_VAR))
        except (ValueError, TypeError, AttributeError):
            logging.getLogger(__name__).warning('Report confirmation configuration invalid; creation disabled')
            return cls()


def _encode(value):
    from fractions import Fraction
    if isinstance(value, Fraction):
        return {"numerator": str(value.numerator), "denominator": str(value.denominator)}
    if is_dataclass(value):
        return _encode(asdict(value))
    if isinstance(value, Mapping):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(v) for v in value]
    if isinstance(value, (Decimal, datetime)):
        return str(value) if isinstance(value, Decimal) else value.isoformat()
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


def canonical(value):
    return json.dumps(_encode(value), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _identity(food):
    return dict(occurrence_id=food.occurrence.occurrence_id,
                snapshot_id=food.nutrition_snapshot_id,
                source_kind=food.source_identifier.kind, source_value=food.source_identifier.value,
                content_signature=food.content_signature, record_hash=fingerprint(food.record),
                provider=food.record.provenance.provider, record_type=food.record.provenance.record_type,
                historical_date=food.occurrence.service_date.isoformat(), serving=_encode(food.record.serving))


def _fact_payload(fact):
    data = asdict(fact)
    if data.get("quantity_evidence_json") is None:
        data.pop("quantity_evidence_json", None)
    if isinstance(fact, DraftUnplannedItem):
        data['food'] = _identity(fact.food) if fact.food is not None else None
        data['historical_offer'] = fact.historical_offer.to_json() if fact.historical_offer else None
    return _encode(data)


def _plan_dependency(plan):
    if plan is None:
        return None
    return dict(plan_id=plan.plan_id, status=plan.status, created_at=plan.created_at,
        local_date=plan.plan.service_date, meal_slot=plan.meal_slot, provider_meal=plan.plan.meal,
        items=[dict(plan_item_id=plan.plan.item_id(item), identity=_identity(item.food),
            official_servings=item.recommended_official_servings, display=item.natural_quantity_text,
            presentation=item.presentation_binding.to_json() if item.presentation_binding else None)
            for item in plan.plan.items])


def _draft_dependency(draft):
    if draft is None:
        return None
    data = asdict(draft)
    # v16 payload dependencies remain readable; revision already guards scope changes.
    data.pop('report_scope', None)
    # Additive clarification metadata must not change old frozen dependencies.
    for question in data['clarifications']:
        for key in ('fact_key','dimension','candidate_keys'):
            question.pop(key,None)
    for fact in data['planned_items']:
        if fact.get('quantity_evidence_json') is None:
            fact.pop('quantity_evidence_json', None)
    data['persisted_plan'] = _plan_dependency(draft.persisted_plan)
    data['unplanned_items'] = [_fact_payload(f) for f in draft.unplanned_items]
    return data


def _amount(food, servings):
    serving = food.record.serving
    with localcontext() as context:
        context.prec = 36
        quantity = servings * serving.quantity if serving.quantity is not None else None
        if quantity is not None:
            # Remove division/multiplication noise only when the displayed amount
            # round-trips to the exact frozen multiplier at the authority precision.
            with localcontext() as display_context:
                display_context.prec = 28
                compact = +quantity
            if compact / serving.quantity == servings:
                quantity = compact
    number = lambda x: format(x, 'f').rstrip('0').rstrip('.') if '.' in format(x, 'f') else format(x, 'f')
    if quantity is not None and serving.unit and _canonical_ounce_unit(serving.unit):
        suffix = 'oz cooked weight' if 'cooked' in serving.unit.casefold() else 'oz'
        return f'{number(quantity)} {suffix}'
    if quantity is not None and serving.unit and serving.unit.casefold() in {'each', 'ea'}:
        return f'{number(quantity)} ×'
    return f'{number(servings)} official servings of'


def _reportable_amount(food, servings, binding=None):
    from fractions import Fraction
    from .quantity_units import source_units, units_for_authoritative_amount, rational_text
    if binding is not None and binding.kind.value=='descriptive_only':
        ratio=units_for_authoritative_amount(servings,Fraction(binding.official_servings))
        if ratio==1:return 'the recommended portion of'
        return f'{rational_text(ratio)} × the recommended portion of'
    units=binding.units if binding is not None else source_units(food.source_identifier,food.record.serving,food.nutrition_snapshot_id,food.content_signature)
    if not units:return _amount(food,servings)
    unit=next((u for u in units if u.kind=='calibrated_visual'),units[0])
    amount=units_for_authoritative_amount(servings,unit.official_servings_per_unit)
    number=rational_text(amount)
    if unit.normalized_unit=='item':return f'{number} ×'
    if unit.normalized_unit in {'ounce','ounces','ounce cooked weight','ounces cooked weight'}:
        return _amount(food,servings)
    return f'{number} {unit.singular if amount==1 else unit.plural} of'


def render_confirmation(plan, planned, additional, *, quantity_display_policy=None):
    """Only exact quantities and canonical nutrition identities enter the display."""
    amount = _reportable_amount if quantity_display_policy in {'reportable_units_v2','quantity_evidence_v3','quantity_evidence_mixed_v4'} else lambda food,quantity,binding=None:_amount(food,quantity)
    def exact_amount(food,fact,binding=None):
        if quantity_display_policy in {'quantity_evidence_v3','quantity_evidence_mixed_v4'} and fact.quantity_evidence_json:
            import json
            if json.loads(fact.quantity_evidence_json)['version']==2:
                from .exact_quantity import evidence_amount
                return evidence_amount(food,fact,binding)
        return amount(food,fact.official_servings,binding)
    def fact_amount(food,fact,binding=None):
        text = exact_amount(food,fact,binding)
        if quantity_display_policy != 'quantity_evidence_mixed_v4':
            return text
        # Only the authoritative amount prefix is reformatted. No food/model
        # text, serialized fractions, or frozen older display is rewritten.
        import re
        match = re.match(r'^(\d+)/(\d+)(?=\s|$)', text)
        if match:
            whole, remainder = divmod(int(match[1]), int(match[2]))
            if whole:
                number = str(whole) + (f' + {remainder}/{match[2]}' if remainder else '')
                return number + text[match.end():]
        return text
    lines = [f'Confirm your {plan.meal_slot} report for {plan.plan.service_date.isoformat()}:']
    for fact in planned:
        item = plan.plan.item_for_id(fact.plan_item_id)
        if fact.action == 'skipped':
            lines.append(f'- Skipped: {item.record.name}')
        else:
            lines.append(f'- {fact_amount(item.food, fact, item.presentation_binding)} {item.record.name}')
    for fact in additional:
        lines.append(f'- {fact_amount(fact.food, fact)} {fact.food.record.name}')
        if fact.quantity_source == 'explicit_semantic_estimate':
            lines[-1] += ' (visual estimate)'
        if fact.historical_offer is not None:
            lines.append(f'  Historical nutrition reference: {fact.food.record.name} ({fact.food.occurrence.service_date.isoformat()}).')
    omitted = [item.record.name for item in plan.plan.items
               if plan.plan.item_id(item) not in {f.plan_item_id for f in planned}]
    if omitted:
        lines.append('Other recommended foods remain unlogged: ' + ', '.join(omitted) + '.')
    lines.append('Is that right? Reply yes to confirm or no to cancel.')
    return '\n'.join(lines)


@dataclass(frozen=True)
class MealReportProposal:
    proposal_revision_id: str
    proposal_id: str
    revision: int
    previous_revision_id: str | None
    chat_guid: str
    plan_id: str
    draft_id: str | None
    draft_revision: int | None
    payload_json: str
    payload_hash: str
    state_fingerprint: str
    confirmation_text: str
    display_hash: str
    status: str
    delivery_state: str
    binding_valid: int
    delivery_generation: int
    created_at: str
    presented_at: str | None
    expires_at: str
    confirmation_source_event_id: str | None
    application_source_event_id: str | None

    @property
    def payload(self):
        return json.loads(self.payload_json)


@dataclass(frozen=True)
class ProposalTurn:
    event: MealReportMessageEvent
    proposal: MealReportProposal | None
    application: AppliedMealReport | None = None


class MealReportProposalStore:
    """Compose existing authoritative fact and intake primitives in one transaction."""

    def __init__(self, state: DurableMealState):
        self.state = state

    @property
    def connection(self):
        return self.state._connection()

    def load(self, revision_id):
        row = self.connection.execute('SELECT * FROM meal_report_proposals WHERE proposal_revision_id=?', (revision_id,)).fetchone()
        if row is None:
            return None
        proposal = MealReportProposal(**{k: row[k] for k in MealReportProposal.__dataclass_fields__})
        if (row['renderer_version'] != 1 or fingerprint(proposal.payload) != proposal.payload_hash
                or _text_hash(proposal.confirmation_text) != proposal.display_hash):
            raise MealReportApplicationError('frozen proposal checksum mismatch')
        data = proposal.payload
        if data.get('quantity_display_policy') not in {None,'reportable_units_v2','quantity_evidence_v3','quantity_evidence_mixed_v4'}:
            raise MealReportApplicationError('unknown frozen quantity display policy')
        if (data['plan_id'] != proposal.plan_id or data['chat_guid'] != proposal.chat_guid
                or data['local_date'] != row['local_date'] or data['meal_slot'] != row['meal_slot']
                or data['draft_id'] != proposal.draft_id or data['draft_revision'] != proposal.draft_revision
                or data['state_fingerprint'] != proposal.state_fingerprint or data['version'] != 1):
            raise MealReportApplicationError('frozen proposal context mismatch')
        return proposal

    def for_event(self, guid):
        row = self.connection.execute('SELECT proposal_revision_id FROM meal_report_message_events WHERE source_event_id=?', (guid,)).fetchone()
        return self.load(row[0]) if row and row[0] else None

    def pending(self, chat_guid):
        return tuple(self.load(row[0]) for row in self.connection.execute(
            "SELECT proposal_revision_id FROM meal_report_proposals WHERE chat_guid=? AND status='awaiting_confirmation' ORDER BY created_at,proposal_revision_id", (chat_guid,)))

    def explicit_review_requested(self, guid, chat, proposal):
        """Durable target selection survives process restart before outbound delivery.

        This is permission to display one frozen proposal for review, not intake
        approval. The transport receipt and subsequent yes still own commit.
        """
        return self.connection.execute('''SELECT 1 FROM meal_report_confirmation_decisions
            WHERE source_event_id=? AND chat_guid=? AND proposal_revision_id=?
            AND reason_code='proposal_review_requested' ''',
            (guid,chat,proposal.proposal_revision_id)).fetchone() is not None

    def _event(self, guid, chat, proposal, reply, outcome, now, *, applied=False, reason=None, details=None):
        self.connection.execute('''INSERT INTO meal_report_message_events
            (source_event_id,chat_guid,outcome_type,plan_id,draft_id,application_source_event_id,
             intent,reply_text,processed_at,proposal_revision_id,proposal_outcome)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)''', (
                guid, chat, 'final_application' if applied else 'routed_interaction' if proposal else 'routing_failure',
                proposal.plan_id if proposal else None, proposal.draft_id if proposal else None,
                guid if applied else None, 'clarification_answer' if applied else 'meal_report' if outcome in {'proposal_created','proposal_revised'} else 'unsupported_or_ambiguous',
                reply, now.astimezone(timezone.utc).isoformat(), proposal.proposal_revision_id if proposal else None, outcome))
        from .confirmation_binding import record_decision
        record_decision(self.connection,guid,chat,proposal,reason or outcome,now,details)
        return self.state.load_meal_report_message_event(guid)

    def _replay(self, guid, chat):
        event = self.state.load_meal_report_message_event(guid)
        if event:
            if event.chat_guid != chat:
                raise MealReportApplicationError('proposal GUID belongs to another chat')
            return ProposalTurn(event, self.for_event(guid), self.state.load_applied_meal_report(guid))
        if self.state.load_shake_for_source_event(guid) is not None or self.state.load_applied_meal_report(guid) is not None:
            raise MealReportApplicationError('proposal GUID already belongs to another action')
        return None

    def _facts(self, proposal):
        data = proposal.payload
        planned = tuple(DraftPlannedItem(**dict(f, official_servings=Decimal(f['official_servings']) if f['official_servings'] is not None else None)) for f in data['planned'])
        additional = []
        for raw in data['additional']:
            f = dict(raw)
            identity = f.pop('food')
            food = self.state._historical_food(occurrence_id=identity['occurrence_id'], snapshot_id=identity['snapshot_id'],
                source_identifier=SourceIdentifier(identity['source_kind'], identity['source_value']), content_signature=identity['content_signature'])
            if _identity(food) != identity:
                raise MealReportApplicationError('proposal nutrition snapshot changed')
            f['food'] = food
            f['official_servings'] = Decimal(f['official_servings'])
            f['historical_offer'] = HistoricalRecipeOffer.from_json(f['historical_offer']) if f['historical_offer'] else None
            additional.append(DraftUnplannedItem(**f))
        return planned, tuple(additional)

    def _validate_facts(self, plan, planned, additional):
        self.state._validate_draft_contents(plan, planned, additional, ())
        if not planned and not additional:
            raise MealReportApplicationError('proposal needs report content')
        if (any(f.quantity_status == 'unresolved' for f in planned)
            or any(f.identity_status != 'resolved' or f.quantity_status != 'resolved' for f in additional)
            or any(f.quantity_source == 'explicit_semantic_estimate' for f in planned)):
            raise MealReportApplicationError('proposal facts are not authoritative')
        from .quantity_evidence import validate_fact_evidence
        for fact in (*planned,*additional):
            food=plan.plan.item_for_id(fact.plan_item_id).food if isinstance(fact,DraftPlannedItem) else fact.food
            binding=plan.plan.item_for_id(fact.plan_item_id).presentation_binding if isinstance(fact,DraftPlannedItem) else None
            validate_fact_evidence(fact,food,binding,plan.plan_id)
        for fact in planned:
            item = plan.plan.item_for_id(fact.plan_item_id)
            self.state._validate_plan_item_link(item)
            if fact.quantity_source == 'planned_quantity' and fact.official_servings != item.recommended_official_servings:
                raise MealReportApplicationError('proposal differs from frozen recommendation authority')
        # Only visual estimates checked above can enter the confirmation transaction.
        from .meal_report_conversation import _report_from_draft_facts
        report = _report_from_draft_facts(plan.plan, planned, additional)
        self.state._accepted_items(plan, report, allow_confirmable_visual_estimates=True)
        return report

    def freeze(self, *, plan, draft, planned, additional, chat_guid, source_event_id, clock, calendar, previous=None, report_state_guard=None):
        now = clock.now()
        con = self.connection
        try:
            con.execute('BEGIN IMMEDIATE')
            replay = self._replay(source_event_id, chat_guid)
            if replay:
                con.rollback()
                return replay
            if report_state_guard is not None:
                self.state.check_meal_report_state(report_state_guard)
            self.state.check_meal_report_state(MealReportStateGuard(plan, chat_guid, draft, clock, calendar))
            existing = [p for p in self.pending(chat_guid) if p.payload['local_date'] == plan.plan.service_date.isoformat() and p.payload['meal_slot'] == plan.meal_slot]
            if existing and (previous is None or existing != [previous]):
                event = self._event(source_event_id, chat_guid, existing[0], BLOCKED_REPLY, 'proposal_blocked', now)
                con.commit()
                return ProposalTurn(event, existing[0])
            if previous is not None and (previous not in existing or previous.plan_id != plan.plan_id):
                raise MealReportDraftConflictError('proposal revision baseline changed')
            self._validate_facts(plan, planned, additional)
            lineage = {source_event_id}
            if previous:
                lineage.update(previous.payload['source_guids'])
            for fact in (*planned, *additional):
                if fact.last_source_event_id:
                    lineage.add(fact.last_source_event_id)
                if isinstance(fact, DraftUnplannedItem) and fact.historical_offer:
                    lineage.add(fact.historical_offer.selection_event_id)
            if None in lineage:
                raise MealReportApplicationError('historical proposal lacks selection GUID')
            state_hash = fingerprint(dict(plan=_plan_dependency(plan), draft=_draft_dependency(draft)))
            payload = dict(version=1, chat_guid=chat_guid, local_date=plan.plan.service_date.isoformat(),
                meal_slot=plan.meal_slot, plan_id=plan.plan_id, draft_id=draft.draft_id if draft else None,
                draft_revision=draft.revision if draft else None, state_fingerprint=state_hash,
                plan_fingerprint=fingerprint(_plan_dependency(plan)), draft_fingerprint=fingerprint(_draft_dependency(draft)),
                planned=[_fact_payload(f) for f in planned], additional=[_fact_payload(f) for f in additional],
                planned_identities={plan.plan.item_id(i): _identity(i.food) for i in plan.plan.items},
                presentation_bindings={plan.plan.item_id(i): i.presentation_binding.to_json() if i.presentation_binding else None for i in plan.plan.items},
                source_guids=sorted(lineage), reportability_policy='current_date_existing_plan_rules_v1',
                quantity_display_policy=CURRENT_QUANTITY_DISPLAY_POLICY)
            text = render_confirmation(plan, planned, additional,quantity_display_policy=payload['quantity_display_policy'])
            revision_id = str(uuid4())
            proposal_id = previous.proposal_id if previous else str(uuid4())
            expires = datetime.combine(plan.plan.service_date + timedelta(days=1), time.min, NUTRITION_APPLICATION_TIMEZONE)
            if previous:
                con.execute("UPDATE meal_report_proposals SET status='superseded',resolved_at=? WHERE proposal_revision_id=?", (now.isoformat(), previous.proposal_revision_id))
            con.execute('''INSERT INTO meal_report_proposals
                (proposal_revision_id,proposal_id,revision,previous_revision_id,chat_guid,local_date,meal_slot,
                 plan_id,draft_id,draft_revision,payload_json,payload_hash,state_fingerprint,confirmation_text,
                 renderer_version,display_hash,creation_source_event_id,status,delivery_state,created_at,expires_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,'awaiting_confirmation','pending',?,?)''', (
                revision_id,proposal_id,previous.revision+1 if previous else 0,previous.proposal_revision_id if previous else None,
                chat_guid,payload['local_date'],plan.meal_slot,plan.plan_id,payload['draft_id'],payload['draft_revision'],
                canonical(payload),fingerprint(payload),state_hash,text,_text_hash(text),source_event_id,now.isoformat(),expires.isoformat()))
            proposal = self.load(revision_id)
            event = self._event(source_event_id, chat_guid, proposal, text, 'proposal_revised' if previous else 'proposal_created', now)
            con.commit()
            return ProposalTurn(event, proposal)
        except BaseException:
            con.rollback()
            raise

    def freeze_shake(self, **kwargs):
        from .shake_proposal import freeze_shake
        return freeze_shake(self, **kwargs)

    def mark_delivery(self, proposal, delivery_state, now, *, generation=None, transport_guid=None, receipt_source='transport', in_transaction=False):
        """A late transport completion cannot restore a binding invalidated by a turn."""
        if in_transaction and not self.connection.in_transaction:
            raise ValueError('presentation requires caller transaction')
        scope = nullcontext() if in_transaction else self.connection
        if delivery_state == 'uncertain':
            with scope:
                self.connection.execute("""UPDATE meal_report_proposals SET delivery_state='uncertain',
                    presented_at=NULL,binding_valid=0,delivery_generation=delivery_generation+1
                    WHERE proposal_revision_id=? AND status='awaiting_confirmation'""", (proposal.proposal_revision_id,))
                current=self.load(proposal.proposal_revision_id)
                if current.status=='awaiting_confirmation':
                    self.connection.execute("""INSERT INTO meal_report_presentations
                        (chat_guid,proposal_revision_id,delivery_generation,payload_hash,display_hash,started_at,receipt_source)
                        VALUES (?,?,?,?,?,?,?)""",(current.chat_guid,current.proposal_revision_id,current.delivery_generation,
                        current.payload_hash,current.display_hash,now.isoformat(),receipt_source))
            return current.delivery_generation
        if delivery_state != 'sent' or generation is None:
            raise ValueError('sent delivery needs its generation')
        with scope:
            self.connection.execute("""UPDATE meal_report_proposals SET delivery_state='sent',presented_at=?,binding_valid=1
                WHERE proposal_revision_id=? AND status='awaiting_confirmation' AND delivery_generation=?""",
                (now.isoformat(),proposal.proposal_revision_id,generation))
            from .confirmation_binding import complete_presentation
            complete_presentation(self.connection,proposal,generation,transport_guid,now)
            self.connection.execute("""UPDATE meal_report_continuation_diagnostics SET approval_released_at=?
                WHERE approval_released_at IS NULL AND EXISTS (
                    SELECT 1 FROM json_each(details_json,'$.proposal_generations') g WHERE g.key=? AND g.value<?)
                AND EXISTS (SELECT 1 FROM meal_report_proposals WHERE proposal_revision_id=?
                    AND delivery_generation=? AND binding_valid=1 AND delivery_state='sent')""",
                (now.isoformat(),proposal.proposal_revision_id,generation,proposal.proposal_revision_id,generation))

    def respond(self, *, chat_guid, user_text, source_event_id, clock, calendar):
        """Resolve only a sole presented target; all compound replies remain held."""
        token = user_text.strip().casefold()
        existing = self.connection.execute(
            "SELECT proposal_outcome FROM meal_report_message_events WHERE source_event_id=?", (source_event_id,)
        ).fetchone()
        if existing is not None and existing[0] is None:
            return None
        if existing is None and not self.connection.execute(
            'SELECT 1 FROM meal_report_proposals WHERE chat_guid=? LIMIT 1', (chat_guid,)
        ).fetchone():
            return None
        if existing is None and (self.state.load_applied_meal_report(source_event_id) is not None
                                 or self.state.load_shake_for_source_event(source_event_id) is not None):
            return None
        con = self.connection
        now = clock.now()
        from .confirmation_binding import admit_confirmation
        from .messaging.webhook import IncomingMessage
        admit_confirmation(con, IncomingMessage(source_event_id,user_text,None,chat_guid,False), now)
        try:
            con.execute('BEGIN IMMEDIATE')
            replay = self._replay(source_event_id, chat_guid)
            if replay:
                con.rollback()
                return replay if replay.proposal is not None or self.connection.execute(
                    "SELECT proposal_outcome FROM meal_report_message_events WHERE source_event_id=?", (source_event_id,)
                ).fetchone()[0] is not None else None
            pending = self.pending(chat_guid)
            if not pending:
                if token not in {'yes', 'no', 'cancel report'}:
                    con.rollback()
                    return None
                row = con.execute('SELECT proposal_revision_id FROM meal_report_proposals WHERE chat_guid=? ORDER BY created_at DESC,revision DESC LIMIT 1', (chat_guid,)).fetchone()
                if row is None:
                    con.rollback()
                    return None
                proposal = self.load(row[0])
                reply = 'No meal report is awaiting confirmation. Nothing new was logged.'
                if proposal.status == 'committed':
                    reply = 'That confirmed meal report is already logged. Nothing was logged twice.'
                event = self._event(source_event_id, chat_guid, proposal, reply, 'proposal_replayed', now)
                con.commit()
                return ProposalTurn(event, proposal)
            from .confirmation_binding import latest_presentation, binding_reasons
            ingress = con.execute('SELECT * FROM confirmation_ingress WHERE source_event_id=?', (source_event_id,)).fetchone()
            presentation = con.execute('SELECT * FROM meal_report_presentations WHERE presentation_id=?', (ingress['presentation_id'],)).fetchone() if ingress['presentation_id'] else None
            if token in {'yes','no'} and ingress['reason_code']:
                event=self._event(source_event_id,chat_guid,None,
                    'I cannot identify which displayed report that reply approves. Nothing was logged. Quote the report, or reply show report to review it before confirming.',
                    'proposal_blocked',now,reason=ingress['reason_code'])
                con.commit()
                return ProposalTurn(event,None)
            if token in {'show report','cancel report'}:
                presentation=latest_presentation(con,chat_guid)
            bound=next((p for p in pending if presentation is not None and p.proposal_revision_id==presentation['proposal_revision_id']),None)
            if bound is None and presentation is not None and (token not in {'show report','cancel report'} or len(pending)!=1):
                event=self._event(source_event_id,chat_guid,None,
                    'The presented report is no longer awaiting confirmation. Nothing new was logged. Reply show report to review a pending report.',
                    'proposal_blocked',now,reason='presented_revision_not_pending')
                con.commit()
                return ProposalTurn(event,None)
            if len(pending) != 1 and bound is None:
                event = self._event(source_event_id, chat_guid, None, 'More than one meal report awaits confirmation. No report was changed. Please resolve a specific proposal.', 'proposal_blocked', now,reason='multiple_pending_without_presentation')
                con.commit()
                return ProposalTurn(event, None)
            proposal = bound or pending[0]
            plan = self.state.load_meal_plan(proposal.plan_id)
            draft = self.state.load_active_meal_report_draft(chat_guid, plan_id=proposal.plan_id)
            data = proposal.payload
            freshness_reasons=[]
            if now>=datetime.fromisoformat(proposal.expires_at):freshness_reasons.append('proposal_expired')
            shake = data.get('consumption_kind') == 'shake'
            if shake and data.get('shake_day'):
                from .sunday_shakes import fresh
                if not fresh(self.state,proposal):freshness_reasons.append('shake_day_changed')
            elif shake:
                subject = self.state.load_shake(date.fromisoformat(data['local_date']), data['shake_slot'])
                if subject is None or subject['chat_guid'] != chat_guid or subject['status'] != 'pending':
                    freshness_reasons.append('shake_not_pending')
            else:
                if fingerprint(_plan_dependency(plan))!=data['plan_fingerprint']:freshness_reasons.append('plan_baseline_changed')
                if fingerprint(_draft_dependency(draft))!=data['draft_fingerprint']:freshness_reasons.append('draft_baseline_changed')
                if not self.state._is_plan_reportable_for_final_application(plan,calendar,evaluated_at=now):freshness_reasons.append('plan_not_reportable')
            fresh=not freshness_reasons
            if not fresh:
                con.execute("UPDATE meal_report_proposals SET status='stale',resolved_at=? WHERE proposal_revision_id=?", (now.isoformat(), proposal.proposal_revision_id))
                event = self._event(source_event_id, chat_guid, proposal, STALE_REPLY, 'proposal_stale', now,reason=freshness_reasons[0],details={'reasons':freshness_reasons})
            elif token == 'show report':
                event = self._event(source_event_id, chat_guid, proposal, proposal.confirmation_text, 'proposal_blocked', now)
            elif token not in {'yes', 'no', 'cancel report'}:
                con.execute("UPDATE meal_report_proposals SET binding_valid=0,delivery_generation=delivery_generation+1 WHERE proposal_revision_id=?", (proposal.proposal_revision_id,))
                event = self._event(source_event_id, chat_guid, proposal, BLOCKED_REPLY, 'proposal_blocked', now)
            elif token == 'yes' and con.execute("SELECT 1 FROM meal_report_continuation_admissions WHERE chat_guid=?", (chat_guid,)).fetchone():
                expired = con.execute("SELECT 1 FROM meal_report_continuation_admissions WHERE chat_guid=? AND julianday(expires_at)<=julianday(?)", (chat_guid,now.isoformat())).fetchone()
                if expired:
                    con.execute("UPDATE meal_report_proposals SET binding_valid=0,delivery_generation=delivery_generation+1 WHERE chat_guid=? AND status='awaiting_confirmation'", (chat_guid,))
                    con.execute("DELETE FROM meal_report_continuation_admissions WHERE chat_guid=?", (chat_guid,))
                reply = ('An earlier meal update did not finish. Nothing was logged. Reply show report to review the frozen report before confirming.'
                         if expired else 'A meal update is still being interpreted. Nothing was logged. Please wait for its result.')
                event = self._event(source_event_id, chat_guid, proposal, reply, 'proposal_blocked', now,reason='semantic_update_interrupted' if expired else 'semantic_update_inflight')
            elif token == 'yes' and con.execute('''SELECT 1 FROM meal_report_continuation_diagnostics d,json_each(d.proposal_ids_json) p
                    WHERE p.value=? AND d.approval_released_at IS NULL LIMIT 1''',(proposal.proposal_revision_id,)).fetchone():
                event = self._event(source_event_id,chat_guid,proposal,
                    'An earlier meal update could not be processed. Nothing was logged. Reply show report to review the frozen report before confirming.', 'proposal_blocked',now,reason='failed_semantic_update_hold')
            elif token != 'cancel report' and (reasons := binding_reasons(con,proposal,presentation,now,
                    explicit_target=bool(ingress['reply_to_guid']))):
                event = self._event(source_event_id, chat_guid, proposal,
                    'I cannot bind that reply safely to a presented meal report. Nothing was logged. Reply cancel report to withdraw this report explicitly, or show report to see it again.', 'proposal_blocked', now,
                    reason=reasons[0],details={'reasons':reasons})
            elif token in {'no', 'cancel report'}:
                con.execute("UPDATE meal_report_proposals SET status='cancelled',resolved_at=? WHERE proposal_revision_id=?", (now.isoformat(), proposal.proposal_revision_id))
                event = self._event(source_event_id, chat_guid, proposal, 'Cancelled that proposed meal report. Nothing was logged.', 'proposal_cancelled', now)
            elif shake:
                if data.get('shake_day'):
                    from .sunday_shakes import commit as commit_shake
                else:
                    from .shake_proposal import commit_shake
                commit_shake(self, proposal, source_event_id, now)
                event = self._event(source_event_id,chat_guid,proposal,
                    'Confirmed and logged your shake exactly as shown.', 'proposal_confirmed', now, applied=True)
            else:
                planned, additional = self._facts(proposal)
                report = self._validate_facts(plan, planned, additional)
                if render_confirmation(plan, planned, additional,quantity_display_policy=data.get('quantity_display_policy')) != proposal.confirmation_text:
                    raise MealReportApplicationError('proposal display differs from authoritative facts')
                for item in plan.plan.items:
                    if _identity(item.food) != data['planned_identities'][plan.plan.item_id(item)]:
                        raise MealReportApplicationError('proposal planned snapshot changed')
                # Release the SQL legacy-write guard only within this atomic application.
                con.execute('''UPDATE meal_report_proposals SET status='committed',resolved_at=?,
                    confirmation_source_event_id=?,application_source_event_id=? WHERE proposal_revision_id=?''',
                    (now.isoformat(),source_event_id,source_event_id,proposal.proposal_revision_id))
                if draft:
                    self.state._validate_draft_matches_report(draft, report, planned_items=planned, unplanned_items=additional)
                    self.state._archive_corrected_draft_facts(con, draft, planned, additional,
                        superseded_by_source_event_id=source_event_id, superseded_at=now)
                    for table in ('meal_report_historical_offers','meal_report_draft_planned_items',
                                  'meal_report_draft_unplanned_items','meal_report_draft_clarifications'):
                        con.execute(f'DELETE FROM {table} WHERE draft_id=?', (draft.draft_id,))
                    self.state._insert_draft_contents(con, draft.draft_id, planned, additional, ())
                    con.execute("UPDATE meal_report_drafts SET status='completed',revision=revision+1,updated_at=?,completed_at=? WHERE draft_id=? AND revision=?", (now.isoformat(),now.isoformat(),draft.draft_id,draft.revision))
                con.execute('INSERT INTO meal_report_applications(source_event_id,plan_id,applied_at) VALUES(?,?,?)', (source_event_id,proposal.plan_id,now.isoformat()))
                # Planned intake is emitted in recommendation order, while draft
                # facts retain report order. Additional facts retain their input order.
                by_plan_item = {fact.plan_item_id: fact for fact in planned}
                additional_facts = iter(additional)
                accepted = self.state._accepted_items(plan, report, allow_confirmable_visual_estimates=True)
                for position, item in enumerate(accepted):
                    plan_item_id = item[3]
                    fact = by_plan_item[plan_item_id] if plan_item_id is not None else next(additional_facts)
                    self.state._insert_intake(item, source_event_id, now, position,
                        quantity_evidence_json=fact.quantity_evidence_json)
                applied = con.execute("UPDATE meal_plans SET status='applied' WHERE plan_id=? AND status='active'", (proposal.plan_id,))
                if applied.rowcount != 1:
                    raise MealReportDraftConflictError('proposal plan changed')
                event = self._event(source_event_id, chat_guid, proposal,
                    f'Confirmed and logged your {plan.meal_slot} report exactly as shown.', 'proposal_confirmed', now, applied=True)
            con.commit()
            updated = self.load(proposal.proposal_revision_id)
            return ProposalTurn(event, updated, self.state.load_applied_meal_report(source_event_id))
        except MealReportApplicationError:
            con.rollback()
            from .confirmation_binding import record_decision
            with con:
                record_decision(con,source_event_id,chat_guid,None,'proposal_integrity_rejection',now)
            raise
        except BaseException:
            con.rollback()
            raise
