"""Typed meaning and pure normalization for any food in a bounded meal world."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, StrictStr, StrictBool, Field, model_validator

from .meal_report_whole_message import SemanticQuantity, WholeMessageReportResult
from .meal_report_world import report_draft_facts
from .meal_report_proposal import fingerprint

class ContinuationTargetError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


REPORT_INTENTS = frozenset({'new_report','clarification','correction','addition','completion','proposal_revision'})


class ContinuationReference(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    disposition: Literal['TARGET_EXISTING_FACT','CREATE_NEW_FACT','REMOVE_EXISTING_FACT','NO_FACT_CHANGE']
    target_fact_id: StrictStr | None
    candidate_ids: list[StrictStr]
    identity_disposition: Literal['match','preserve'] = Field(description='match evaluates these proposed candidate IDs, including zero matches. preserve keeps the targeted resolved identity or supplied retained ambiguity choices for quantity-only changes. Unidentified facts without retained choices require match. Never preserve identity for a new fact.')
    plan_item_id: StrictStr | None
    reference_text: StrictStr
    action: Literal['eaten','skipped']
    operation: Literal['state','correction']
    quantity: SemanticQuantity | None
    historical_recipe_selected: StrictBool = False

    @model_validator(mode='after')
    def shape(self):
        if not self.reference_text.strip() or len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError('invalid food reference or repeated candidate')
        if (self.disposition == 'CREATE_NEW_FACT') != (self.target_fact_id is None):
            raise ValueError('existing dispositions require a stable fact target; new facts require no target')
        if self.identity_disposition=='preserve' and self.disposition=='CREATE_NEW_FACT':
            raise ValueError('new facts cannot preserve an existing identity')
        return self


class ContinuationDecision(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    intent: Literal['new_report','clarification','information','correction','addition','completion',
                    'proposal_revision','confirmation','rejection','shake_confirmation','shake_rejection','legacy_request','unresolved']
    context_id: StrictStr | None
    proposal_id: StrictStr | None
    shake_id: StrictStr | None
    information_scope: Literal['meal','matching'] | None = Field(description='meal lists the whole meal menu with no food-class restriction. matching answers any question restricted to a named food or food class, even if it also says available or names a meal. Non-information: null.')
    information_topic: Literal["availability", "portion", "purpose", "daily_summary"] = Field(
        default="availability",
        description="daily_summary asks for today's confirmed intake versus daily goals; no context or food/action targets.")
    information_plan_item_ids: list[StrictStr] = []
    information_fact_id: StrictStr | None
    candidate_ids: list[StrictStr] = Field(description='Top-level information-only candidates. MUST be [] for every report, clarification, correction, completion or proposal revision. Food matches belong only in references[].candidate_ids. Only information_scope matching may populate this top-level array.')
    completion_state: Literal['preserve','complete','partial','unknown']
    references: list[ContinuationReference]
    resolved_question_ids: list[StrictStr] = []

    @model_validator(mode='after')
    def shape(self):
        if self.intent != 'information' and (self.information_topic != 'availability' or self.information_plan_item_ids):
            raise ValueError('recommendation question fields require information')
        if self.intent == 'information' and self.information_topic == 'daily_summary':
            if (self.context_id is not None or self.information_scope is not None or self.information_plan_item_ids
                or self.candidate_ids or self.information_fact_id is not None
                or self.proposal_id is not None or self.shake_id is not None
                or self.completion_state != 'preserve'):
                raise ValueError('daily summary cannot target or change a meal/action')
        elif self.intent == 'information' and self.information_topic != 'availability':
            if (not self.information_plan_item_ids or self.candidate_ids or self.information_fact_id
                or self.proposal_id or self.shake_id or self.completion_state != 'preserve'):
                raise ValueError('recommendation question needs plan targets and cannot change actions')
        elif self.information_plan_item_ids:
            raise ValueError('only recommendation questions target plan items')
        reporting = self.intent in REPORT_INTENTS
        if reporting and self.context_id is None:
            raise ValueError('report requires a supplied context')
        if not reporting and (self.references or self.resolved_question_ids):
            raise ValueError('only reports may change facts/questions')
        if self.intent == 'information':
            if (self.context_id is None and self.information_topic != 'daily_summary') or (self.information_topic == "availability" and self.information_scope is None):
                raise ValueError('information requires an explicit context and scope')
            if self.information_scope == 'meal' and (self.information_fact_id or self.candidate_ids):
                raise ValueError('meal information cannot be narrowed to a fact or selected candidates')
        elif self.information_scope is not None or self.information_fact_id is not None or self.candidate_ids:
            raise ValueError('information fields require an information turn')
        if self.intent in {'confirmation','rejection','proposal_revision'} and self.proposal_id is None:
            raise ValueError('proposal action requires a supplied target')
        if self.intent in {'shake_confirmation','shake_rejection'} and self.shake_id is None:
            raise ValueError('shake action requires a supplied target')
        return self


def fact_handle(durable_key):
    return 'fact_' + fingerprint(durable_key)[:12]


def stable_targets(context):
    if context is None:
        return {}
    targets={}
    for target in report_draft_facts(context.world):
        key=f'{context.world.active_plan.plan_id}:{target.plan_item_id}' if target.fact_kind=='planned' else target.fact.fact_id
        handle=fact_handle(key)
        if handle in targets:
            raise ValueError('stable fact handle collision')
        targets[handle]=target
    return targets


def candidate_key(candidate):
    """Provenance key survives request-local food_N rebinding and restart."""
    # Match the catalog's immutable UNIQUE recipe key. Allocating its snapshot
    # row must not change an already validated ambiguity choice.
    return fingerprint((candidate.provenance_provider,candidate.source_identifier.kind,
                        candidate.source_identifier.value,candidate.content_signature))


def normalize_references(context, decision):
    """Cardinality selects identity, never quantity or historical authority."""
    targets = stable_targets(context)
    claims, unresolved = [], []
    for ref in decision.references:
        if ref.disposition in {'NO_FACT_CHANGE','REMOVE_EXISTING_FACT'}:
            continue
        target = targets.get(ref.target_fact_id)
        local_id = target.draft_fact_id if target else None
        matching=ref.candidate_ids
        plan_item_id=target.plan_item_id if target else ref.plan_item_id
        if ref.identity_disposition=='preserve':
            if target is None:
                raise ContinuationTargetError('identity preservation requires an owned target')
            if target.identity_status=='resolved':
                matching=[target.food_id]
            else:
                choices={k for q in context.effective_draft.clarifications if q.fact_key==target.fact.fact_id and q.dimension=='identity' for k in q.candidate_keys}
                matching=[c.candidate_id for c in context.world.candidates if candidate_key(c) in choices]
        if len(matching) != 1:
            unresolved.append(dict(reference_text=ref.reference_text,
                reason='ambiguous_food' if matching else 'unrecognized_reference',
                candidate_ids=matching,quantity=ref.quantity,target_draft_fact_id=local_id,operation=ref.operation,
                identity_preserved=ref.identity_disposition=='preserve'))
        else:
            quantity = ref.quantity
            if ref.action == 'eaten' and quantity is None:
                prior_text = (target.fact.original_quantity_text if target.fact_kind == 'planned' else target.fact.quantity_text) if target else None
                known=(target is not None and target.fact.quantity_status=='resolved' and target.food_id==matching[0])
                quantity = SemanticQuantity(kind='same_as_draft' if known else 'unspecified',value=None,unit=None,text=prior_text)
            claims.append(dict(action=ref.action,food_id=matching[0],plan_item_id=plan_item_id,
                target_draft_fact_id=local_id,reference_text=ref.reference_text,operation=ref.operation,
                historical_recipe_selected=ref.historical_recipe_selected,quantity=quantity))
    scope = 'unknown' if decision.completion_state == 'preserve' else decision.completion_state
    return WholeMessageReportResult.model_validate(dict(intent='meal_report',report_scope=scope,claims=claims,unresolved=unresolved))
