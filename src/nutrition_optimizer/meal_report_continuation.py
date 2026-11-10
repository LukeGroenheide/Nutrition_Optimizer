"""Execute typed shared turns through existing guarded draft/proposal boundaries."""
from __future__ import annotations

from dataclasses import replace, asdict
from datetime import date, datetime, timedelta
import json

from .durable_state import DraftClarification, MealReportDraftConflictError, MealReportStateGuard
from .meal_report_draft_adapter import prepare_existing_draft_facts
from .meal_report_validation import BoundSemanticReport, validate_report_claims
from .missing_catalog import identify_missing_catalog, missing_catalog_prompt
from .openclaw_whole_message_report import OpenClawWholeMessageReportError
from .semantic_continuation import ContinuationDecision, build_conversation_world, validate_targets, unlinked_questions
from .continuation_contract import REPORT_INTENTS, stable_targets, candidate_key, normalize_references


RETRY = 'I could not apply that update safely. Your saved meal report is unchanged.'
TEMPORARY_FAILURE = "I couldn't process that message right now. Your saved meal report is unchanged."


def merge_facts(context, prepared, decision):
    """Replace typed fact targets; rebuild questions by stable fact and dimension."""
    from .meal_report_conversation import _merge_planned_fact, _same_pilot_food
    draft = context.effective_draft
    planned = {} if draft is None else {f.plan_item_id: f for f in draft.planned_items}
    additional = {} if draft is None else {f.fact_id: f for f in draft.unplanned_items}
    questions = {}
    choices = {} if draft is None else {q.fact_key:q.candidate_keys for q in draft.clarifications if q.dimension=='identity'}
    targets = stable_targets(context)
    for ref in decision.references:
        if ref.disposition == 'REMOVE_EXISTING_FACT':
            target = targets[ref.target_fact_id]
            if target.fact_kind == 'planned':
                planned.pop(target.plan_item_id, None)
            else:
                additional.pop(target.fact.fact_id, None)
    # A validated same_as_draft operation retains the exact existing proof.
    # Different wording/source labels are not a contradictory quantity claim.
    retained_amount_items = {
        targets[ref.target_fact_id].plan_item_id for ref in decision.references
        if ref.target_fact_id in targets and ref.quantity is not None
        and ref.quantity.kind == 'same_as_draft' and ref.operation != 'correction'
        and targets[ref.target_fact_id].fact_kind == 'planned'
    }
    for item in prepared.planned:
        prior = planned.get(item.fact.plan_item_id)
        if prior == item.fact:
            continue
        if (item.fact.plan_item_id in retained_amount_items
            and item.target_draft_fact is not None and item.target_draft_fact.fact == prior
            and prior.quantity_status == item.fact.quantity_status == 'resolved'
            and prior.action == item.fact.action
            and prior.official_servings == item.fact.official_servings):
            continue
        merged, conflict = _merge_planned_fact(prior, item.fact, is_correction=item.operation == 'correction')
        if conflict:
            merged = replace(merged, action='eaten', official_servings=None, quantity_source=None,
                quantity_status='unresolved', unresolved_reason='contradictory_planned_report',
                original_quantity_text=item.fact.original_quantity_text,
                last_source_event_id=item.fact.last_source_event_id, fact_revision=merged.fact_revision+1)
        planned[item.fact.plan_item_id] = merged
    for item in prepared.unplanned:
        prior = additional.get(item.target_draft_fact.fact.fact_id) if item.target_draft_fact else None
        if item.target_draft_fact and prior != item.target_draft_fact.fact:
            raise MealReportDraftConflictError('additional fact target changed')
        if prior and prior.identity_status == prior.quantity_status == 'resolved' and item.operation != 'correction':
            if (item.fact.identity_status == item.fact.quantity_status == 'resolved'
                and _same_pilot_food(prior.food, item.fact.food) and prior.official_servings == item.fact.official_servings):
                continue
            additional[prior.fact_id] = replace(prior, official_servings=None, quantity_source=None, confidence=None,
                quantity_status='unresolved', quantity_unresolved_reason='contradictory_unplanned_report',
                quantity_text=item.fact.quantity_text, last_source_event_id=item.fact.last_source_event_id, fact_revision=prior.fact_revision+1)
            continue
        fact = replace(item.fact, fact_id=prior.fact_id, fact_revision=prior.fact_revision+1) if prior else item.fact
        additional[fact.fact_id] = fact
        choices[fact.fact_id] = item.candidate_keys
    for item in prepared.non_intake_skips:
        if item.target_draft_fact is not None:
            fact = item.target_draft_fact.fact
            if item.operation == 'correction':
                additional.pop(fact.fact_id)
            else:
                additional[fact.fact_id] = replace(fact, official_servings=None, quantity_source=None, confidence=None,
                    quantity_status='unresolved', quantity_unresolved_reason='contradictory_unplanned_report',fact_revision=fact.fact_revision+1)
    questions.update({(key,'report'):question for key,question in unlinked_questions(draft).items()
        if key not in decision.resolved_question_ids})
    for fact in planned.values():
        if fact.quantity_status == 'unresolved':
            questions[(fact.plan_item_id, 'quantity')] = DraftClarification(fact.unresolved_reason, fact.plan_item_id, quantity_text=fact.original_quantity_text,
                fact_key=f"{context.world.active_plan.plan_id}:{fact.plan_item_id}", dimension="quantity")
    for fact in additional.values():
        if fact.identity_status == 'unresolved':
            questions[(fact.fact_id, 'identity')] = DraftClarification(fact.identity_unresolved_reason, food_text=fact.food_text, quantity_text=fact.quantity_text,
                fact_key=fact.fact_id, dimension="identity", candidate_keys=choices.get(fact.fact_id, ()))
        elif fact.quantity_status == 'unresolved':
            questions[(fact.fact_id, 'quantity')] = DraftClarification(fact.quantity_unresolved_reason, food_text=fact.food_text, quantity_text=fact.quantity_text,
                fact_key=fact.fact_id, dimension="quantity")
    return tuple(planned.values()), tuple(additional.values()), tuple(questions.values()), tuple(key[0] for key in questions)


def render_questions(context, questions, additional, owners):
    from .meal_report_conversation import format_meal_report_draft_prompt
    historical = missing_catalog_prompt(context.world.active_plan, additional)
    lines = [historical] if historical else []
    by_id = {f.fact_id: f for f in additional}
    for question, owner in zip(questions, owners):
        fact=by_id.get(owner)
        if fact is not None and fact.identity_status=='unresolved' and fact.historical_offer is not None:
            continue
        if question.reason == 'unrecognized_reference' and question.food_text:
            lines.append(f'“{question.food_text}” is not in the authoritative candidate set for {context.world.meal_slot}. '
                         'Please identify a matching available food; I have kept the reported amount and have not logged it.')
        elif question.reason in {'count_authority_unsupported','measure_authority_unsupported'}:
            fact=by_id.get(owner)
            if fact:
                lines.append(f'I kept {fact.quantity_text or "the reported amount"} for {fact.food.record.name}, '
                    'but I do not have a verified conversion for that description. '
                    'Can you give the labeled serving amount or a matching menu portion?')
            else:
                lines.append(format_meal_report_draft_prompt(context.world.active_plan.plan,(question,),include_header=False))
        elif question.reason == 'ambiguous_food' and question.food_text:
            choices = [c for c in context.world.candidates if candidate_key(c) in question.candidate_keys]
            names = "; ".join(f"{c.canonical_name} ({c.serving.text})" for c in choices)
            lines.append(f'Which available food did you mean by “{question.food_text}”?' + (f" Choices: {names}." if names else " Please identify the food."))
        else:
            lines.append(format_meal_report_draft_prompt(context.world.active_plan.plan, (question,),include_header=False))
    bodies=[line.removeprefix('- ') for line in lines if line]
    if not any(q.reason!='completion_required' for q in questions):
        return '\n'.join(bodies)
    return 'I need a little clarification before I log that:\n' + '\n'.join('- '+body.replace('\n','\n  ') for body in bodies)


class SemanticContinuationCoordinator:
    def __init__(self, orchestrator):
        self.owner = orchestrator
        self.state = orchestrator._state
        self.connection = self.state._connection()
        self.clock = orchestrator._clock
        self.calendar = orchestrator._service_calendar

    def _world(self, chat):
        return build_conversation_world(self.state, chat, self.clock, self.calendar)

    def _recommendation_answer(self, context, decision, text):
        from .recommendation_rendering import RecommendedPortionRenderer, RecommendedPortionRenderRequest
        from .physical_quantity import physical_quantity_for
        selected = [item for item in context.world.active_items if item.plan_item_id in decision.information_plan_item_ids]
        planned = {active.plan_item_id: item for active,item in zip(context.world.active_items,context.world.active_plan.plan.items)}
        if decision.information_topic == 'purpose':
            return self.owner._pilot_interpreter.explain_recommendation([
                dict(name=planned[a.plan_item_id].display_name,
                     nutrients_per_official_serving={k:str(v) for k,v in asdict(planned[a.plan_item_id].food.nutrition_record.nutrients).items()},
                     recommended_official_servings=str(planned[a.plan_item_id].recommended_official_servings)) for a in selected],text)
        renderer = self.owner._portion_renderer or RecommendedPortionRenderer()
        lines=[]
        for active in selected:
            item=planned[active.plan_item_id]
            food=item.food
            request=RecommendedPortionRenderRequest(item.display_name,
                physical_quantity_for(food.nutrition_record.serving,item.recommended_official_servings),
                source_identifier=food.source_identifier,content_signature=food.content_signature,
                station_name=food.occurrence.station_name,station_concept_id=food.occurrence.station_concept_id,
                ingredients=food.nutrition_record.ingredients, guidance_request=text)
            rendering=renderer.render(request)
            quantity_text = rendering.natural_quantity_text.rstrip(". ")
            lines.append(f'{item.display_name}: {quantity_text}. This is approximate guidance for the recommended amount.')
        return '\n'.join(lines)

    def _event(self, chat, guid, reply, context=None):
        from .meal_report_conversation import MealReportConversationResult
        plan = context.world.active_plan if context else None
        self.connection.execute('''INSERT INTO meal_report_message_events
            (source_event_id,chat_guid,outcome_type,plan_id,draft_id,intent,reply_text,processed_at)
            VALUES (?,?,?,?,?,'unsupported_or_ambiguous',?,?)''',
            (guid,chat,'routed_interaction' if plan else 'routing_failure',plan.plan_id if plan else None,
             context.draft.draft_id if context and context.draft else None,reply,self.clock.now().isoformat()))
        return MealReportConversationResult('unsupported_or_ambiguous' if plan else 'proposal_response',plan,reply)

    def _record(self, chat, guid, reply, context=None, check=None):
        try:
            self.connection.execute('BEGIN IMMEDIATE')
            replay = self.owner._pilot_replay(guid, chat)
            if replay:
                self.connection.rollback()
                return replay
            if check:
                check()
            result = self._event(chat,guid,reply,context)
            self.connection.commit()
            return result
        except BaseException:
            self.connection.rollback()
            raise

    def _failure(self, chat, guid, error, stage, world, decision):
        from pydantic import ValidationError
        if isinstance(error, OpenClawWholeMessageReportError):
            category, code, details = error.category, error.code, error.details
            if category=='schema_invalid_decision':
                stage='decision_schema'
            elif category in {'invalid_json','malformed_completion'}:
                stage='completion_decoding'
        else:
            category = ('state_revision_rejection' if isinstance(error,MealReportDraftConflictError) else
                'schema_invalid_decision' if isinstance(error,ValidationError) else
                'target_validation_rejection' if stage in {'target_validation','historical_validation'} else
                'authority_validation_rejection' if stage=='authority_validation' else
                'model_not_completed' if stage=='model_call' else 'other_coordinator_failure')
            code, details = getattr(error,'code',type(error).__name__), {}
        details = dict(details,exception_type=type(error).__name__)
        if isinstance(error,ValidationError):
            details['errors']=[{'type':e['type'],'loc':list(e['loc'])} for e in error.errors()]
        if decision is not None:
            details['targets']={'context_id':decision.context_id,'proposal_id':decision.proposal_id,
                'references':[{'disposition':r.disposition,'target_fact_id':r.target_fact_id,'candidate_ids':r.candidate_ids}
                              for r in decision.references]}
        def diagnostic():
            # A separate hold protects failed correction attempts without changing
            # any frozen proposal row or payload. Exact re-presentation clears it.
            pending=self.owner._proposals.pending(chat)
            proposal_ids=[p.proposal_revision_id for p in pending]
            details['proposal_generations']={p.proposal_revision_id:p.delivery_generation for p in pending}
            self.connection.execute("""INSERT INTO meal_report_continuation_diagnostics
                (source_event_id,stage,category,error_code,details_json,world_fingerprint,occurred_at,proposal_ids_json)
                VALUES (?,?,?,?,?,?,?,?)""",
                (guid,stage,category,code,json.dumps(details,sort_keys=True),world.state_fingerprint if world else None,
                 self.clock.now().isoformat(),json.dumps(proposal_ids)))
        reply=TEMPORARY_FAILURE if category in {'model_not_completed','invalid_json','schema_invalid_decision','other_coordinator_failure','malformed_completion'} else RETRY
        return self._record(chat,guid,reply,check=diagnostic)

    def process(self, chat, guid, text):
        # One durable leased semantic turn per chat. No lock is held during AI.
        now = self.clock.now()
        with self.connection:
            self.connection.execute('BEGIN IMMEDIATE')
            expired = self.connection.execute('SELECT 1 FROM meal_report_continuation_admissions WHERE chat_guid=? AND julianday(expires_at)<=julianday(?)', (chat,now.isoformat())).fetchone()
            if expired:
                self.connection.execute("UPDATE meal_report_proposals SET binding_valid=0,delivery_generation=delivery_generation+1 WHERE chat_guid=? AND status='awaiting_confirmation'", (chat,))
                self.connection.execute('DELETE FROM meal_report_continuation_admissions WHERE chat_guid=?', (chat,))
            busy = self.connection.execute('SELECT source_event_id FROM meal_report_continuation_admissions WHERE chat_guid=?', (chat,)).fetchone()
            if not busy:
                self.connection.execute('INSERT INTO meal_report_continuation_admissions VALUES (?,?,?)', (chat,guid,(now+timedelta(minutes=10)).isoformat()))
        if busy and busy[0] == guid:
            from .meal_report_conversation import MealReportConversationResult
            return MealReportConversationResult('proposal_response', None, 'That meal update is still being interpreted; please wait for its result.')
        if busy:
            return self._record(chat,guid,'A meal update is still being interpreted. Please wait for its result; nothing new was logged.')
        stage, world, decision = 'world_construction', None, None
        try:
            world = self._world(chat)
            stage = 'model_call'
            raw = self.owner._pilot_interpreter.interpret_continuation(world,text)
            stage = 'decision_schema'
            decision = ContinuationDecision.model_validate(raw)
            stage = 'target_validation'
            context = validate_targets(world,decision)
            receipt = json.dumps({'user_message':text,'decision':decision.model_dump(mode='json')},ensure_ascii=False,sort_keys=True)

            def assert_fresh():
                lease = self.connection.execute('SELECT source_event_id,expires_at FROM meal_report_continuation_admissions WHERE chat_guid=?', (chat,)).fetchone()
                if (lease is None or lease[0]!=guid or self.clock.now()>=datetime.fromisoformat(lease[1])
                    or self._world(chat).state_fingerprint != world.state_fingerprint):
                    raise MealReportDraftConflictError('conversation authority changed during interpretation')

            def check():
                assert_fresh()
                self.connection.execute('INSERT OR IGNORE INTO meal_report_continuation_events VALUES (?,?,?)', (guid,world.state_fingerprint,receipt))

            if decision.intent == 'information' and decision.information_topic == 'daily_summary':
                from .daily_summary import render_daily_summary
                loader = self.owner._daily_target_loader
                reply = (render_daily_summary(self.state,now.date(),loader(),as_of=now,chat_guid=chat)
                         if loader else 'Daily summary targets are not configured.')
                return self._record(chat,guid,reply,check=check)
            if decision.intent == 'information' and decision.information_topic != 'availability':
                reply = self._recommendation_answer(context, decision, text)
                return self._record(chat,guid,reply,context,check)
            if decision.intent == 'information':
                target = stable_targets(context).get(decision.information_fact_id)
                label = target.fact.food_text if target and target.fact_kind=='additional' else 'this meal'
                choices = ([c for c in context.world.candidates if 'current_menu' in c.contexts]
                    if decision.information_scope=='meal' else [context.world.candidate_for_id(i) for i in decision.candidate_ids])
                reply = f'Available choices for {label} at {context.world.meal_slot}:\n' + '\n'.join(
                    f'- {c.canonical_name}' + (f' ({c.primary_food.occurrence.station_name})' if c.primary_food else '')
                    + f'; menu serving: {c.serving.text}.'
                    + (' Historical nutrition reference; requires an explicit matching preparation choice.'
                       if 'historical_off_menu' in c.contexts and 'current_menu' not in c.contexts else '') for c in choices)
                if not choices:
                    reply = f'I have no verified matching choices for {label} in this meal’s supplied candidate set.'
                return self._record(chat,guid,reply,context,check)
            if decision.intent in {'confirmation','rejection'}:
                from .meal_report_conversation import MealReportConversationResult
                proposal = context.proposal
                try:
                    self.connection.execute('BEGIN IMMEDIATE')
                    check()
                    if decision.intent=='rejection':
                        self.connection.execute("UPDATE meal_report_proposals SET status='cancelled',resolved_at=? WHERE proposal_revision_id=?", (now.isoformat(),proposal.proposal_revision_id))
                        reply,outcome='Cancelled that proposed meal report. Nothing was logged.','proposal_cancelled'
                    else:
                        reply,outcome=proposal.confirmation_text,'proposal_blocked'
                    event=self.owner._proposals._event(guid,chat,proposal,reply,outcome,self.clock.now(),
                        reason='proposal_review_requested' if decision.intent=='confirmation' else None)
                    self.connection.commit()
                    return MealReportConversationResult('proposal_response',context.world.active_plan,event.reply_text,
                        proposal=self.owner._proposals.load(proposal.proposal_revision_id))
                except BaseException:
                    self.connection.rollback()
                    raise
            if decision.intent in {'shake_confirmation','shake_rejection'}:
                shake=next(s for s in world.shakes if s['shake_id']==decision.shake_id)
                reply='Skipped the shake.'
                if decision.intent == 'shake_confirmation':
                    turn = self.owner._proposals.freeze_shake(chat_guid=chat, shake_slot=shake['shake_slot'],
                        source_event_id=guid, clock=self.clock, check=check,
                        service_date=date.fromisoformat(shake['local_date']))
                    from .meal_report_conversation import MealReportConversationResult
                    return MealReportConversationResult('proposal_response', None, turn.event.reply_text, proposal=turn.proposal)
                def shake_check():
                    check()
                    self._event(chat,guid,reply)
                self.state.resolve_shake(date.fromisoformat(shake['local_date']),shake['shake_slot'],chat,guid,
                    confirmed=decision.intent=='shake_confirmation',resolved_at=self.clock.now(),conversation_check=shake_check)
                return self.owner._pilot_replay(guid,chat)
            if decision.intent == 'legacy_request':
                # The fallback is explicitly typed and cannot record meal intake.
                if context is None:
                    from .messaging.meal_workflow import NoActiveMealPlanContextError
                    raise NoActiveMealPlanContextError('typed recommendation request uses the isolated no-plan processor')
                semantic=self.owner._reconciler.interpret_semantic(context.world.active_plan.plan,text)
                if semantic is None or semantic.intent not in {'meal_request','replacement_request','location_question'}:
                    return self._record(chat,guid,RETRY,context,check)
                # Legacy non-intake handlers retain their own lifecycle guards.
                # Do not allow a pending proposal to be modified by recommendation fallback.
                if context.proposal:
                    return self._record(chat,guid,'Finish or cancel the pending report before changing its recommendation.',context,check)
                # Existing non-intake handlers own their GUID transaction.
                # No English report reconciliation is reachable from this branch.
                handler={'meal_request':self.owner._handle_meal_request,'replacement_request':self.owner._handle_replacement_request,
                         'location_question':self.owner._handle_location_question}[semantic.intent]
                if self._world(chat).state_fingerprint!=world.state_fingerprint:
                    raise MealReportDraftConflictError('request context changed')
                outcome = handler(context.world.active_plan,context.draft,semantic,guid,chat)
                with self.connection:
                    self.connection.execute("INSERT OR IGNORE INTO meal_report_continuation_events VALUES (?,?,?)", (guid,world.state_fingerprint,receipt))
                return outcome
            if decision.intent not in REPORT_INTENTS:
                return self._record(chat,guid,'Please clarify which meal and food or pending action you mean.',context,check)
            selected_targets=[ref.target_fact_id for ref in decision.references]
            if context.proposal and decision.proposal_id is None and not any(selected_targets):
                raise ValueError('proposal changes require an exact proposal or owned fact target')
            if decision.intent in {'clarification','correction','proposal_revision'} and context.effective_draft is not None and not any(selected_targets) and not decision.resolved_question_ids and decision.proposal_id is None:
                raise ValueError('continuation requires an existing fact target')
            report = normalize_references(context,decision)
            stage = 'authority_validation'
            result=validate_report_claims(context.world,BoundSemanticReport(context.world,report),allow_identity_corrections=True,retain_unsupported_quantities=True)
            if result.rejected:
                raise ValueError('report authority rejected: '+','.join(sorted({r.reason for r in result.rejected})))
            attempts={u.target_draft_fact_id:u.reference_text for u in report.unresolved if u.target_draft_fact_id}
            result=replace(result,unresolved=tuple(replace(u,reference_text=attempts.get(u.target_draft_fact_id,u.reference_text)) for u in result.unresolved))
            stage = 'draft_preparation'
            result=identify_missing_catalog(result)
            scope=(context.effective_draft.report_scope if decision.completion_state=='preserve' and context.effective_draft
                   else report.report_scope if decision.completion_state=='preserve' else decision.completion_state)
            result=replace(result,report_scope=scope)
            from .meal_report_materialization import materialize_validated_biscuits
            # Approved materialization retains its existing authority rules.
            assert_fresh()
            result=materialize_validated_biscuits(self.state.catalog,result)
            stage = 'draft_merge'
            prepared=prepare_existing_draft_facts(result,source_event_id=guid)
            planned,additional,questions,owners=merge_facts(context,prepared,decision)
            from .historical_retrieval import resolve_missing
            stage='historical_validation'
            historical_receipts=[]
            additional,questions=resolve_missing(self.state.catalog,context.world.active_plan,context.effective_draft,
                planned,additional,questions,self.clock.now(),self.owner._pilot_interpreter,text,guid,
                {p.fact.fact_id:p.quantity for p in prepared.unplanned},historical_receipts)
            if historical_receipts:
                receipt=json.dumps(dict(json.loads(receipt),historical_retrievals=historical_receipts),ensure_ascii=False,sort_keys=True)
            owners=tuple(q.fact_key or q.plan_item_id for q in questions)
            if not questions and scope!='complete':
                questions=(DraftClarification('completion_required'),)
                owners=(None,)
            stage = 'persistence'
            guard=MealReportStateGuard(context.world.active_plan,chat,context.draft,self.clock,self.calendar,check)
            return self.owner._persist_report_facts(context.world.active_plan,context.draft,planned,additional,questions,guid,chat,
                report_scope=scope,intent='meal_report',report_state_guard=guard,previous_proposal=context.proposal,
                draft_prompt=render_questions(context,questions,additional,owners) if questions else None)
        except Exception as error:
            from .messaging.meal_workflow import NoActiveMealPlanContextError
            from .earlier_meals import EarlierMealUnresolvedError
            if isinstance(error, (NoActiveMealPlanContextError,EarlierMealUnresolvedError)):
                raise
            self.connection.rollback()
            return self._failure(chat,guid,error,stage,world,decision)
        finally:
            with self.connection:
                self.connection.execute('DELETE FROM meal_report_continuation_admissions WHERE chat_guid=? AND source_event_id=?', (chat,guid))
