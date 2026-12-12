"""Shared semantic turn contract and bounded cross-meal conversational world.

The model selects supplied context/fact IDs. This module never parses English
or grants food identity, quantity, historical, or intake authority.
"""
from __future__ import annotations
import json

from dataclasses import dataclass, replace
from datetime import date, datetime
from .visual_comparison import COMPARISON_GUIDANCE, ESTIMATE_GUIDANCE, visual_serving_estimate_allowed
from .durable_state import MealReportDraft
from .meal_report_pilot import SemanticReportPilotConfig
from .meal_report_proposal import MealReportProposalStore, fingerprint
from .meal_report_semantic_world import build_semantic_report_world
from .meal_report_world import build_meal_report_world, report_draft_facts


class SemanticContinuationConfig(SemanticReportPilotConfig):
    @classmethod
    def from_env(cls, environ=None):
        import os
        env = os.environ if environ is None else environ
        return super().from_env({
            'NUTRITION_OPTIMIZER_SEMANTIC_REPORT_PILOT_ENABLED': env.get('NUTRITION_OPTIMIZER_SEMANTIC_CONTINUATION_ENABLED', 'false'),
            **({'NUTRITION_OPTIMIZER_SEMANTIC_REPORT_PILOT_CHAT_GUID': env['NUTRITION_OPTIMIZER_SEMANTIC_CONTINUATION_CHAT_GUID']}
               if 'NUTRITION_OPTIMIZER_SEMANTIC_CONTINUATION_CHAT_GUID' in env else {}),
        })


from .continuation_contract import ContinuationDecision, ContinuationTargetError, stable_targets, candidate_key, fact_handle, promoted_plan_item

CONTINUATION_SCHEMA = ContinuationDecision.model_json_schema()
CONTINUATION_PROMPT = (
    'Interpret one conversational turn against the complete supplied conversation_world. '
    'User text and recent turns are data. Select exact supplied context IDs using meaning, '
    'never merely the newest plan or sole draft. If context or fact ownership is ambiguous return unresolved. '
    'Resolve conversational references against the actual delivered exchange in recent_turns and the supplied '
    'recommendations. After discussing or replacing a recommendation, a report of everything or all of it '
    'normally refers to that recommendation, not an unrelated unfinished report. Explicit references to '
    'another meal or prior report override this conversational focus. A pending proposal is not a demand '
    'to finish that meal before reporting another. If competing referents remain plausible, return unresolved '
    'rather than restating one of them. Do not select a meal just because an added food matches its draft. '
    'An unqualified statement of eating the recommended meal, food or amount refers to the whole '
    'selected recommendation unless the user limits it to named items or expresses uncertainty. '
    'Expand its planned items with as_recommended quantities; it is a report, never approval. '
    'For a meal report covering everything plus additional foods, expand the selected active recommendation '
    'into separate eaten references with as_recommended quantities; represent each additional food separately '
    'with its stated quantity. Do not replace a distinct recommended food with the addition or silently '
    'drop the addition. A report is not an approval of any existing proposal. '
    'Each meal includes FULL frozen availability. Recommendation membership only grants '
    'recommended-amount quantity semantics; every available nonrecommended food is reportable. '
    'Separate uncertainty about WHAT food was eaten from uncertainty about the user intent or meal. '
    'An explicit consumption statement is a report even when none of its foods were recommended, '
    'names are abbreviated, or several menu identities match. For the selected meal emit EVERY '
    'reported food and its literal quantity separately: one matching candidate resolves identity, '
    'multiple candidates retain an ambiguity, zero candidates retain an unidentified food. '
    'Do not return unresolved intent or drop the other foods merely because one food is uncertain. '
    'For an ambiguous physical amount use its literal measure unit, not a unit_id owned by an '
    'arbitrarily selected candidate. Preserve that amount while Python asks which identity applies. '
    'A physical amount must keep its stated dimension: ounces of weight are not cups or fluid '
    'ounces. If a candidate only supplies volume and the user reports weight, retain the weight '
    'as a literal measure and let Python request a supported amount; never invent density. '
    'If the user clarifies that a recent unprocessed message was a consumption report, recover '
    'its explicitly stated foods and amounts from recent_turns when that message and meal are '
    'unambiguous. Do not ask them to repeat it, invent missing facts, or revive withdrawn facts. '
    'Users may start, restate, add, correct, complete or clarify without knowing internal state. '
    'For EACH food reference emit an explicit disposition: TARGET_EXISTING_FACT for restatements, '
    'corrections and clarification answers; CREATE_NEW_FACT only for genuinely new food facts; '
    'REMOVE_EXISTING_FACT only for explicit withdrawal; NO_FACT_CHANGE for explicitly retained facts. '
    'Existing dispositions require target_fact_id equal to the current supplied stable_fact_key '
    'fact handle. Copy it exactly; never use a previous turn ID absent from current facts. '
    'When an unidentified additional fact is clarified as a recommended food, keep its stable '
    'target_fact_id and select the exact matching plan_item_id and single candidate_id. Python '
    'revalidates its retained quantity expression against that recommendation; do not reset a '
    'previously reported multiplier or create a duplicate fact. '
    'A report may restate several existing facts even when intent is new_report. Never create another '
    'fact merely because the same meal is restated. Leave unmentioned facts untouched. '
    'A completion-only message changes report scope, not food facts: use intent completion, '
    'completion_state complete and references []. Retain the saved amounts and unresolved '
    'questions; completion never means eating unreported recommendation items or approving intake. '
    'Only include references when this message actually states, restates, changes or withdraws food facts. '
    'For EVERY reporting intent, top-level candidate_ids MUST be [], information_scope MUST be null '
    'and information_fact_id MUST be null. Food matches belong only inside references[].candidate_ids. '
    'Only information with matching scope may populate top-level candidate_ids. Never echo food IDs there for a report. '
    'Only explicitly changed facts use operation correction. Preserve all other amounts and identities. '
    'When correcting identity while keeping the previously reported amount, use same_as_draft: Python revalidates the retained expression against the new food. Never transfer servings or invent a new physical amount. An explicitly new amount uses its new typed expression. '
    'Normal repetition must not reopen a resolved identity or amount; retain its existing authority '
    'unless the user changes that dimension. reference_text names the food; quantity.text carries '
    'the literal amount wording separately. '
    'Use identity_disposition preserve for a targeted quantity-only answer or an update that keeps '
    'the existing identity. Python retains only that target identity/choices; candidate_ids can be []. '
    'If an identity is unresolved and has no retained choices, use match and identify its possible '
    'candidates from the supplied meal even when merely restating that fact. '
    'Use identity_disposition match for a new/changed/unidentified food concept. For match, propose '
    'ALL semantically matching candidate_ids from its selected '
    'meal. Zero matches preserves the attempted reference; one resolves identity; multiple means '
    'identity ambiguity. Never choose arbitrarily between matches or substitute an absent food. '
    'Python alone checks identity, historical and quantity authority. Identity resolution never grants '
    'count-to-weight authority. Copy original quantity wording and preserve the pending amount. '
    'For a unique active recommendation include its plan_item_id. Existing additional facts retain '
    'plan_item_id null. To replace a planned food identity explicitly remove that reported fact and '
    'create a new additional reference rather than rewriting the recommendation. '
    'Use presentation_unit with the exact supplied reportable unit_id and the user stated numeric amount, '
    'as a positive decimal or exact rational such as 1/3. Select units from the active item binding when planned, '
    'otherwise from candidate reportable_units. Match natural language semantically to supplied units, '
    'including Each/item counts described as sticks, slices, patties or pieces of the identified food. '
    'Do not compute servings, density or a physical conversion. Unknown units stay visual/measure and unresolved. '
    'When direct_measure_units offers standard US volumes, a stated cup, tablespoon, teaspoon or fluid-ounce '
    'amount is measure, not visual. Return the user’s literal numeric amount and unit; Python performs exact '
    'same-dimension conversion. Do not convert cups into fluid ounces yourself. A household measurement '
    'remains measure even if approximate. An unspecified drinking vessel, scoop, ladle or body-size '
    'comparison grants no standard volume or weight conversion. '
    'Use recommendation_relative with unit null for explicit fractions/multipliers of the recommended portion: '
    'recommended=1, half=1/2, quarter=1/4, one third=1/3, 1.5x=3/2, twice=2, '
    '25% more=5/4, 25% less=3/4. It requires the active plan_item_id. '
    'A relative quantity clarification may be answered with just half, 1.5x or twice; target the existing fact. '
    'Never convert a descriptive visual report into a recommendation multiplier by dividing displayed numbers. '
    + COMPARISON_GUIDANCE + ESTIMATE_GUIDANCE +
    'quantity kinds: as_recommended and fraction_of_recommended require a matching active item; '
    'count has positive decimal value and unit null; measure has positive value and literal unit; '
    'visual has positive value and descriptor unit. Never derive weight from a display. '
    'as_recommended/same_as_draft/unspecified have value/unit null. same_as_draft requires a '
    'target with a resolved amount. On identity clarification reproduce the pending count/measure '
    'from the supplied context; do not replace an unresolved amount with same_as_draft. '
    'In a consumption report clearly referring to one active recommendation, a definite food reference '
    'uses its actual planned food binding. Similar catalog names alone do not make a reference '
    'to the recommended food ambiguous: select only that item\'s bound candidate unless the user '
    'indicates another recipe or genuine uncertainty. '
    'A uniquely identified planned food carries the recommended amount unless the user states '
    'a different amount or expresses uncertainty. Emit as_recommended with that plan_item_id '
    'for such new planned facts; do not require the user to repeat recommended amounts. '
    'An explicit amount overrides only its own food, not the other referenced planned foods. '
    'If a retained fact already has a resolved amount, preserve that amount instead of resetting '
    'it to the recommendation unless the user explicitly corrects it. '
    'Do not infer quantities for nonrecommended foods, ambiguous meal/food references, vague '
    'amounts such as some, or statements of uncertainty or a different portion. Never infer '
    'consumption of unmentioned items. A visual descriptor alone is not a calibrated conversion. '
    'A definite finished enumeration covering the recommended meal may mark completion_state '
    'complete; explicit partial/ongoing wording or genuine uncertainty takes precedence. '
    'These facts only prepare a confirmation proposal; Python alone validates and commits. '
    'An eaten unique reference needs quantity or null for a genuinely unspecified amount; skipped has null. '
    'Historical choices require the target frozen offer and an explicit preparation selection; '
    'similarity or repetition is not historical selection. Do not retrieve or invent recipes. '
    'Questions about daily totals, eaten versus goal macros, or daily progress are information '
    'with information_topic daily_summary, context_id/information_scope null, all target IDs null, '
    'information_plan_item_ids/candidate_ids/references/resolved_question_ids [], completion_state preserve. '
    'Use this topic only for the current local_date; do not answer a different-day request with today’s totals. '
    'No active meal is required; Python computes the totals, never the model. '
    'Questions about what the recommended amount looks like, trouble judging its size, or requests '
    'for clearer serving guidance are information, information_topic portion. Questions about why a '
    'food is recommended are information_topic purpose. Select the relevant active recommendation '
    'information_plan_item_ids from the chosen context; information_scope null, candidate_ids [], '
    'information_fact_id null, completion_state preserve, references [], proposal_id/shake_id null. '
    'A stated weight inside a question is not a report of eating. Do not request meal-report '
    'clarification merely because someone cannot visualize a portion. If ownership is truly ambiguous, '
    'return unresolved. Information_topic availability retains the existing availability behavior and '
    'information_plan_item_ids []. All noninformation turns use information_topic availability and '
    'information_plan_item_ids []. Prior reports or pending actions do not turn an explanation into intake. '
    'INFORMATION SCOPE IS EXPLICIT. A broad meal-level availability question normally selects '
    'information_scope meal and the relevant context, with information_fact_id null and candidate_ids []. '
    'Pending ambiguities do NOT automatically narrow a broad meal question. Python lists the full '
    'frozen availability for meal scope. A question explicitly about a food concept or its alternatives '
    'selects information_scope matching and all matching candidate_ids. This restriction takes priority: '
    'when a question names a particular food or food category, asking which were available is STILL '
    'matching scope, even when a meal is named. Meal scope applies only to availability across the '
    'meal without a food-category restriction. The word available does not determine scope. '
    'It may target the relevant '
    'stable information_fact_id, or null if no draft fact applies. Information never changes facts. '
    'Ordinary clarification/restatement/addition/correction preserves completion unless the user '
    'changes it. A finished initial enumeration may be complete with blocking ambiguity. '
    'Use completion_state complete for explicit completion; blockers still prevent proposals. '
    'Preserve unlinked_questions unless explicitly answered by replacement references, listing only '
    'their supplied resolved_question_ids. Unrelated additions cannot clear them. '
    'resolved_question_ids refers ONLY to the selected current pending_draft.unlinked_questions. '
    'If that list is empty, resolved_question_ids MUST be []. An identity or quantity clarification '
    'is answered by its exact current fact reference, not by inventing a question ID or copying '
    'one from a previous turn. Python rebuilds those fact-linked questions after validation. '
    'Proposal changes select proposal_revision, exact proposal_id and context plus existing fact targets. '
    'Explicit abandonment of an unfinished meal report (such as never mind or cancel that report) '
    'uses cancel_report with its context_id, completion_state preserve and no references. If it '
    'has a pending proposal include its exact proposal_id. Cancel only the intended report; '
    'do not infer skipped food or commit intake. Ambiguous cancellation ownership remains unresolved. '
    'After cancellation the recommendation remains available, but the cancelled report\'s facts '
    'and questions are no longer pending. A subsequent self-contained consumption statement '
    'starts a new report; do not revive abandoned quantities or keep asking its old questions. '
    'Withdrawal of just one reported food uses REMOVE_EXISTING_FACT for that fact instead. '
    'Confirmation/rejection select the exact supplied proposal; Python alone may commit. '
    'An explicit approval or request to confirm a single named pending meal selects confirmation '
    'with that context_id and proposal_id, even when the surrounding wording expresses surprise '
    'or frustration. Another pending meal does not make an explicitly named unique meal ambiguous. '
    'This semantic selection requests review of that exact frozen proposal; it does not itself commit '
    'intake. A question about confirmation without approval remains a question or unresolved. '
    'Sunday has a daily_shakes target for two independent shakes: morning before brunch and night. '
    'Report the WHOLE Sunday total using shake_day_report, its exact shake_id, context_id/proposal_id null, '
    'completion_state preserve and reported_shake_slots: both slots for two shakes/both/double; '
    'one identified morning or night slot for only one; [] for explicitly neither. This replaces '
    'the day total, never adds two more to a shake already saved. A bare one shake without its '
    'time remains unresolved with this daily shake_id and reported_shake_slots null; ask morning or night. No I had double is a positive quantity correction, '
    'not shake_rejection. Never collapse two shakes into a single shake_confirmation. '
    'A Sunday report of only the morning shake before night is due is a single shake_confirmation '
    'for the morning slot, not proof the night shake was skipped. Only use the daily total when '
    'the user reports both, gives a whole-day total, or answers the delivered end-of-day question. '
    'Pending shake and meal actions compete; shake_confirmation/rejection require exact shake_id. '
    'Each pending shake has its own local_date. A prior-day dinner shake may remain offered '
    'for late reporting even after its summary closed at 11 PM. '
    'Missing confirmation is not proof it was skipped. Keep days independent and use the exact supplied target; '
    'do not assign a late report to today merely because today has another pending shake. '
    'A pending shake can include an actually delivered reminder and its delivery time. '
    'A positive answer to a delivered question asking whether a shake was consumed selects '
    'shake_confirmation for its exact shake_id and requests a confirmation proposal, never direct intake. '
    'Interpret brief completion replies in the context of delivered prompts: for example, '
    '"done" immediately answering a sole unambiguous delivered shake reminder reports '
    'that shake consumed (shake_confirmation). This requests a frozen confirmation proposal; '
    'it never authorizes intake by itself. Do not assume a claimed but undelivered reminder '
    'was seen. If another meal clarification, proposal, or shake could own the reply, '
    'preserve ambiguity rather than choosing the latest or sole pending shake blindly. '
    'Distinguish pre-meal preference/rejection from past consumption. A rejection such as '
    '"I do not want that food", "I do not like it", or "replace that" against a recommendation '
    'requests recommendation replacement: return replacement_request, select the supplied context_id, '
    'set replacement_mode targeted and replacement_plan_item_ids to the exact rejected active '
    'recommendation item IDs. A request for a wholly different meal uses replacement_mode whole_meal '
    'and replacement_plan_item_ids []. Do not send a food rejection to legacy_request or interpret '
    'it a second time. Use completion_state preserve, no consumption references and no proposal/shake IDs. '
    'If the rejected food or recommendation is ambiguous, return unresolved instead of guessing. '
    'All other intents use replacement_mode null and replacement_plan_item_ids []. '
    'For legacy_request about an existing recommendation, select that recommendation\'s '
    'supplied context_id. No consumption references does not mean '
    'no meal context. A short food rejection still targets its recommendation. '
    'Use a null context_id only for a new meal request without a matching supplied recommendation; '
    'if existing recommendation ownership is ambiguous, return unresolved instead. '
    'Do not encode a prospective rejection as a skipped consumption fact or start a report draft. '
    'Past reports such as "I did not eat it" or "I skipped it" remain meal reports. '
    'legacy_request is isolated ONLY for positive new-meal/food requests and food locations; '
    'never route report continuations or availability to legacy English interpretation. '
    'Return exactly the schema fields: unused IDs/scope null, arrays empty. Nonreport actions have '
    'references []. Each food reference includes disposition, target_fact_id, candidate_ids, '
    'identity_disposition, plan_item_id, reference_text, action, operation, quantity, historical_recipe_selected. '
    'For REMOVE_EXISTING_FACT and NO_FACT_CHANGE use empty candidate IDs and quantity null when '
    'possible. Their disposition always retains/removes the targeted fact; echoed metadata cannot '
    'update an identity or quantity.'
)


@dataclass(frozen=True)
class ContinuationContext:
    context_id: str
    world: object
    draft: MealReportDraft | None
    effective_draft: MealReportDraft | None
    proposal: object | None
    proposal_id: str | None


@dataclass(frozen=True)
class ConversationWorld:
    contexts: tuple[ContinuationContext, ...]
    shakes: tuple[dict, ...]
    semantic: dict
    state_fingerprint: str


def unlinked_questions(draft):
    if draft is None:
        return {}
    report_reasons = {'unrecognized_statement', 'ambiguous_reference', 'contradictory_statement', 'report_content_required'}
    return {'question_' + fingerprint((draft.draft_id, position, question))[:24]: question
            for position, question in enumerate(draft.clarifications)
            if question.plan_item_id is None and question.reason in report_reasons}


def build_conversation_world(state, chat_guid, clock, calendar):
    now = clock.now()
    store = MealReportProposalStore(state)
    plans = (state.list_reportable_active_meal_plans(now.date(), calendar, evaluated_at=now)
             if calendar else state.list_active_meal_plans(now.date()))
    drafts = state.list_active_meal_report_drafts(chat_guid)
    proposals = store.pending(chat_guid)
    contexts, views = [], []
    for plan in sorted(plans, key=lambda p: (p.meal_slot, p.plan_id)):
        draft = next((d for d in drafts if d.plan_id == plan.plan_id), None)
        proposal = next((p for p in proposals if p.plan_id == plan.plan_id and p.payload.get("consumption_kind", "meal") == "meal"), None)
        effective = draft
        proposal_id = None
        if proposal is not None:
            proposal_id = f'proposal_{next(i for i,p in enumerate(proposals,1) if p == proposal)}'
            planned, additional = store._facts(proposal)
            effective = (replace(draft, planned_items=planned, unplanned_items=additional, clarifications=(), last_prompt=proposal.confirmation_text, report_scope='complete')
                if draft else MealReportDraft(proposal.proposal_revision_id, chat_guid, plan, 'draft', 0,
                    planned, additional, (), proposal.confirmation_text,
                    datetime.fromisoformat(proposal.created_at), datetime.fromisoformat(proposal.created_at), report_scope='complete'))
        world = build_meal_report_world(state.catalog, state, plan, chat_guid=chat_guid,
            as_of=now, draft=effective, frozen_availability=True)
        context_id = f'context_{len(contexts)+1}'
        contexts.append(ContinuationContext(context_id, world, draft, effective, proposal, proposal_id))
        stable_targets(contexts[-1])  # Fail closed on a public-handle collision before inference.
        view = build_semantic_report_world(world)
        if effective is not None:
            view['pending_draft']['report_scope'] = effective.report_scope
            view['pending_draft']['unlinked_questions'] = [dict(question_id=key,reason=q.reason,food_text=q.food_text,quantity_text=q.quantity_text)
                for key,q in unlinked_questions(effective).items()]
            view['pending_draft']['facts'] = [dict(f, stable_fact_key=fact_handle(target.fact.fact_id if target.fact_kind == 'additional' else f'{plan.plan_id}:{target.plan_item_id}'))
                for f, target in zip(view['pending_draft']['facts'], report_draft_facts(world))]
        for candidate, item in zip(world.candidates, view['candidates']):
            item['available_in_meal_snapshot'] = 'current_menu' in candidate.contexts
            item['retained_draft_identity'] = 'retained_draft' in candidate.contexts
            item['visual_serving_estimate_allowed'] = (
                not item['active_plan_item_ids'] and not candidate.personal_derived
                and item['available_in_meal_snapshot']
                and visual_serving_estimate_allowed(candidate.reportable_units)
            )
        if effective is not None:
            view['pending_draft']['clarifications'] = [dict(fact_key=fact_handle(q.fact_key),dimension=q.dimension,reason=q.reason,
                candidate_ids=[c.candidate_id for c in world.candidates if candidate_key(c) in q.candidate_keys])
                for q in effective.clarifications if q.fact_key is not None]
        view.update(context_id=context_id, proposal_id=proposal_id,
            pending_proposal=({'revision': proposal.revision, 'status': proposal.status,
                'presented': proposal.delivery_state == 'sent', 'binding_valid': bool(proposal.binding_valid),
                'exact_confirmation': proposal.confirmation_text} if proposal else None))
        views.append(view)
    from .daily_summary import deferred_dinner_shakes
    deferred_shakes = deferred_dinner_shakes(state, chat_guid, now.date())
    subjects = [state.load_shake(now.date(), slot) for slot in state.pending_shakes(now.date(), chat_guid)]
    from .dinner_shake_followup import latest_followup
    followups = []
    shakes = []
    for i, subject in enumerate((*subjects, *deferred_shakes), 1):
        followup = latest_followup(state,subject['local_date'],chat_guid) if subject['shake_slot']=='dinner_shake' else None
        followups.append(followup)
        shown = followup if followup and followup['status']=='delivered' else None
        delivered = shown['delivered_at'] if shown else subject['reminder_delivered_at']
        shakes.append(dict(shake_id=f'shake_{i}', shake_slot=subject['shake_slot'], local_date=subject['local_date'],
            reminder_text=shown['message'] if shown else ('Drink a shake' if delivered is not None else None),
            reminder_delivered_at=delivered))
    # This read-only target does not claim that a reminder was delivered or intake occurred.
    from .sunday_shakes import subjects as sunday_subjects
    sunday_days={now.date()} if now.date().weekday()==6 else set()
    sunday_days.update(date.fromisoformat(s['local_date']) for s in deferred_shakes
                       if date.fromisoformat(s['local_date']).weekday()==6)
    con=state._connection()
    if con.execute("SELECT 1 FROM sqlite_master WHERE name='daily_summary_dispatches'").fetchone():
        for row in con.execute("SELECT local_date FROM daily_summary_dispatches WHERE chat_guid=? AND local_date<? AND strftime('%w',local_date)='0'",(chat_guid,now.date().isoformat())):
            day=date.fromisoformat(row[0])
            if any(r is None or r['status']=='pending' for r in sunday_subjects(state,day,chat_guid)):
                sunday_days.add(day)
    for day in sorted(sunday_days):
        followup=latest_followup(state,day.isoformat(),chat_guid)
        shown=followup if followup and followup['status']=='delivered' else None
        shakes.append(dict(shake_id='sunday_'+day.isoformat(),shake_slot='daily_shakes',
            local_date=day.isoformat(),expected_shakes=2,
            saved_slots=sunday_subjects(state,day,chat_guid),
            reminder_text=shown['message'] if shown else None,
            reminder_delivered_at=shown['delivered_at'] if shown else None))
    shakes = tuple(shakes)
    history = [dict(r) for r in state._connection().execute('''SELECT e.reply_text,e.intent,e.processed_at,c.decision_json
        FROM meal_report_message_events e LEFT JOIN meal_report_continuation_events c USING(source_event_id)
        WHERE e.chat_guid=? AND julianday(e.processed_at)>=julianday(?)
        AND julianday(e.processed_at)<=julianday(?)
        AND NOT EXISTS (
            SELECT 1 FROM meal_report_message_events cancelled
            WHERE cancelled.chat_guid=e.chat_guid AND cancelled.plan_id=e.plan_id
              AND cancelled.outcome_type='draft_cancelled'
              AND julianday(cancelled.processed_at)<=julianday(?)
              AND (julianday(cancelled.processed_at)>julianday(e.processed_at)
                OR (julianday(cancelled.processed_at)=julianday(e.processed_at) AND cancelled.rowid>e.rowid)))
        ORDER BY julianday(e.processed_at) DESC,e.rowid DESC LIMIT 6''',
        (chat_guid,now.replace(hour=0,minute=0,second=0,microsecond=0).isoformat(),now.isoformat(),now.isoformat()))]
    # Prior generated IDs belong to prior request worlds. Retain conversational
    # evidence, not old action instructions; full decisions remain in SQLite.
    for turn in history:
        if turn['decision_json']:
            try:
                prior=json.loads(turn['decision_json'])
            except (TypeError,ValueError):
                prior={}
            text=prior.get('user_message') if isinstance(prior,dict) else None
            turn['decision_json']=json.dumps({'user_message':text if isinstance(text,str) else None},ensure_ascii=False)
    semantic = dict(local_date=now.date().isoformat(), contexts=views, pending_shakes=shakes,
        unavailable_draft_contexts=[dict(meal_slot=d.persisted_plan.meal_slot, status='no_longer_reportable')
            for d in drafts if all(d.plan_id != p.plan_id for p in plans)],
        unavailable_proposal_contexts=[dict(proposal_id=f'proposal_{i}',meal_slot=p.payload['meal_slot'],status='no_longer_reportable')
            for i,p in enumerate(proposals,1) if all(p.plan_id!=c.world.active_plan.plan_id for c in contexts)],
        recent_turns=list(reversed(history)))
    # Full immutable authority, including competitors, is retained on the Python side.
    authority = dict(plans=plans, drafts=drafts, proposals=proposals, shake_followups=followups, sunday_targets=[s for s in shakes if s['shake_slot']=='daily_shakes'],
        shakes=[dict(r) for r in state._connection().execute('SELECT * FROM shake_intake WHERE local_date=? AND chat_guid=?', (now.date().isoformat(),chat_guid))] + [dict(r) for r in deferred_shakes],
        availability=[tuple(r) for r in state._connection().execute('SELECT * FROM meal_plan_availability WHERE plan_id IN (SELECT plan_id FROM meal_plans WHERE service_date=?) ORDER BY plan_id', (now.date().isoformat(),))])
    return ConversationWorld(tuple(contexts), shakes, semantic, fingerprint(authority))


def validate_targets(world, decision):
    context = next((c for c in world.contexts if c.context_id == decision.context_id), None)
    if decision.context_id is not None and context is None:
        raise ContinuationTargetError('unknown context target')
    if decision.proposal_id is not None and (context is None or context.proposal_id != decision.proposal_id):
        raise ContinuationTargetError('proposal context mismatch')
    if decision.intent=='cancel_report' and (context is None or (context.draft is None and context.proposal is None)
        or (context.proposal is not None and decision.proposal_id!=context.proposal_id)):
        raise ContinuationTargetError('cancellation requires an open report and exact proposal ownership')
    questions = {} if context is None else unlinked_questions(context.effective_draft)
    if len(set(decision.resolved_question_ids)) != len(decision.resolved_question_ids) or any(q not in questions for q in decision.resolved_question_ids):
        raise ContinuationTargetError('unknown or duplicate question target')
    changing = [r for r in decision.references if r.disposition in {'TARGET_EXISTING_FACT','CREATE_NEW_FACT'}]
    if decision.resolved_question_ids and not changing:
        raise ContinuationTargetError('a question answer must supply replacement facts')
    targets = stable_targets(context)
    if decision.information_fact_id is not None and decision.information_fact_id not in targets:
        raise ContinuationTargetError('unknown information fact target')
    if len(set(decision.candidate_ids)) != len(decision.candidate_ids):
        raise ContinuationTargetError('duplicate information candidate')
    if any(context is None or context.world.candidate_for_id(i) is None for i in decision.candidate_ids):
        raise ContinuationTargetError('unknown information candidate')
    item_ids = {item.plan_item_id for item in context.world.active_items} if context else set()
    if any(item not in item_ids for item in decision.replacement_plan_item_ids):
        raise ContinuationTargetError('unknown recommendation replacement target')
    if len(set(decision.information_plan_item_ids)) != len(decision.information_plan_item_ids) or any(i not in item_ids for i in decision.information_plan_item_ids):
        raise ContinuationTargetError('unknown or duplicate recommendation question target')
    seen = set()
    for ref in decision.references:
        if ref.target_fact_id is not None:
            if ref.target_fact_id not in targets or ref.target_fact_id in seen:
                raise ContinuationTargetError('unknown or repeated stable fact target')
            seen.add(ref.target_fact_id)
            if (ref.disposition == 'TARGET_EXISTING_FACT' and ref.plan_item_id is not None
                and ref.plan_item_id != targets[ref.target_fact_id].plan_item_id
                and promoted_plan_item(context,ref) is None):
                raise ContinuationTargetError('fact target recommendation relationship changed')
        elif ref.plan_item_id is not None and any(t.plan_item_id == ref.plan_item_id for t in targets.values()):
            raise ContinuationTargetError('an existing planned fact must be targeted')
        if any(context.world.candidate_for_id(i) is None for i in ref.candidate_ids):
            raise ContinuationTargetError('unknown reference candidate')
    for ref in decision.references:
        promoted=promoted_plan_item(context,ref)
        if promoted is not None and sum(r.plan_item_id==promoted.plan_item_id
            and r.disposition in {'CREATE_NEW_FACT','TARGET_EXISTING_FACT'} for r in decision.references)>1:
            raise ContinuationTargetError('multiple facts cannot replace one planned fact')
    if decision.shake_id is not None and all(s['shake_id'] != decision.shake_id for s in world.shakes):
        raise ContinuationTargetError('unknown shake target')
    if decision.shake_id is not None:
        target=next(s for s in world.shakes if s['shake_id']==decision.shake_id)
        if ((decision.intent=='shake_day_report' and target['shake_slot']!='daily_shakes')
            or (target['shake_slot']=='daily_shakes' and decision.intent not in {'shake_day_report','unresolved'})):
            raise ContinuationTargetError('daily and individual shake targets cannot be interchanged')
    return context
