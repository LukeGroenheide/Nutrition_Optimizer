"""Isolated OpenClaw adapter for the new whole-message semantic contract.

The controlled pilot selects its own per-call model without changing defaults.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import subprocess
from typing import Protocol

from .meal_report_semantic_world import build_semantic_report_world
from .meal_report_whole_message import (
    WHOLE_MESSAGE_REPORT_PROMPT, WHOLE_MESSAGE_REPORT_SCHEMA,
    WholeMessageReportResult, WholeMessageReportValidationError,
    validate_whole_message_report,
)
from .meal_report_world import MealReportWorld
from .meal_report_validation import BoundSemanticReport
from .openclaw_semantic import (
    DEFAULT_OPENCLAW_PATH, DEFAULT_OPENCLAW_SUBPROCESS_TIMEOUT_SECONDS,
    OPENCLAW_PATH_ENV_VAR, OPENCLAW_MODEL_REF, OpenClawSemanticError, _OpenClawStructuredTaskInvoker, RuntimeProfile, RUNTIME_PROFILES, RUNTIME_PROFILE_ENV,
)


PILOT_MODEL_REF = "openai/gpt-6-luna"
PILOT_THINKING = "high"


class OpenClawWholeMessageReportError(RuntimeError):
    """Sanitized transport or contract failure."""

    def __init__(self, message, *, category='model_not_completed', code='completion_failed', details=None):
        super().__init__(message)
        self.category, self.code, self.details = category, code, details or {}



class WholeMessageReportInterpreter(Protocol):
    def interpret_historical(self, world: dict, user_text: str):
        """Interpret exact IDs from a bounded historical retrieval world."""
        ...

    def interpret_bound(self, world: MealReportWorld, user_text: str) -> BoundSemanticReport:
        """Return claims bound to the supplied retained world."""
        ...


class OpenClawWholeMessageReportInterpreter:
    """One model call against one supplied world; returns semantic claims only."""

    def __init__(
        self,
        executable_path: str = DEFAULT_OPENCLAW_PATH,
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        subprocess_timeout_seconds: float = DEFAULT_OPENCLAW_SUBPROCESS_TIMEOUT_SECONDS,
        model_ref: str = OPENCLAW_MODEL_REF,
        runtime_profile: RuntimeProfile | None = None,
    ) -> None:
        if model_ref not in {m for m, _ in RUNTIME_PROFILES.values()}:
            raise ValueError("unsupported whole-message model selector")
        self._task = _OpenClawStructuredTaskInvoker(
            executable_path, runner=runner, runtime_profile=runtime_profile or RuntimeProfile(model_ref, PILOT_THINKING),
            subprocess_timeout_seconds=subprocess_timeout_seconds,
        )

        self.model = self._task.model
        self.thinking = self._task.thinking

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        model_ref: str = OPENCLAW_MODEL_REF,
    ) -> "OpenClawWholeMessageReportInterpreter":
        import os
        environment = os.environ if environ is None else environ
        return cls(environment.get(OPENCLAW_PATH_ENV_VAR, DEFAULT_OPENCLAW_PATH), runner=runner, model_ref=model_ref, runtime_profile=RuntimeProfile.from_env(environment) if RUNTIME_PROFILE_ENV in environment else None)

    def interpret(self, world: MealReportWorld, user_text: str) -> WholeMessageReportResult:
        if not isinstance(world, MealReportWorld):
            raise OpenClawWholeMessageReportError("meal report world is invalid")
        if not isinstance(user_text, str) or not user_text.strip():
            raise OpenClawWholeMessageReportError("meal report text must be non-empty")
        semantic_world = build_semantic_report_world(world)
        input_text = json.dumps(
            {"user_message": user_text, "report_world": semantic_world},
            ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        )
        try:
            payload = self._task.invoke(
                prompt=WHOLE_MESSAGE_REPORT_PROMPT,
                input_text=input_text,
                schema=WHOLE_MESSAGE_REPORT_SCHEMA,
            )
            return validate_whole_message_report(payload, semantic_world)
        except (OpenClawSemanticError, WholeMessageReportValidationError):
            raise OpenClawWholeMessageReportError("whole-message interpretation failed") from None

    def interpret_bound(self, world: MealReportWorld, user_text: str) -> BoundSemanticReport:
        """Attach trusted request-world provenance without asking the model to echo it."""

        return BoundSemanticReport(world, self.interpret(world, user_text))

    def explain_recommendation(self, items, text):
        from pydantic import BaseModel, ConfigDict, Field
        class Explanation(BaseModel):
            model_config = ConfigDict(extra='forbid')
            explanation: str = Field(min_length=1, max_length=600)
        answer = self._interpret_typed(
            "Explain the general nutritional role of the supplied recommended food in plain language. "
            "Use only supplied nutrient facts and the saved rationale. Do not invent why the optimizer selected it. "
            "A supplied priority_reason is the saved optimizer rationale for that meal at recommendation time; "
            "you may explain it, but do not claim it reflects intake changes since then. Do not claim "
            "unavailable goals/medical benefits. Do not calculate or output any numbers. Say if the "
            "facts cannot establish a role. This is a question, not a consumption report.",
            Explanation, dict(items=items,user_question=text))
        if any(c.isdigit() for c in answer.explanation):
            raise OpenClawWholeMessageReportError('explanation introduced unvalidated numbers')
        return answer.explanation

    def interpret_historical(self, world, user_text):
        from .historical_retrieval import HISTORICAL_PROMPT,HistoricalDecision
        return self._interpret_typed(HISTORICAL_PROMPT,HistoricalDecision,{'user_message':user_text,'historical_world':world})

    def interpret_continuation(self, world, user_text):
        from .semantic_continuation import CONTINUATION_PROMPT,ContinuationDecision
        from .continuation_contract import continuation_schema
        return self._interpret_typed(CONTINUATION_PROMPT,ContinuationDecision,
            {'user_message':user_text,'conversation_world':world.semantic},schema=continuation_schema(world))

    def _interpret_typed(self, prompt, result_type, input_data, *, schema=None):
        from pydantic import ValidationError
        try:
            payload = self._task.invoke(prompt=prompt,input_text=json.dumps(input_data,ensure_ascii=False),schema=result_type.model_json_schema() if schema is None else schema)
            return result_type.model_validate(payload)
        except ValidationError as error:
            raise OpenClawWholeMessageReportError('continuation schema invalid',category='schema_invalid_decision',
                code='decision_schema_invalid',details={'errors':[{'type':e['type'],'loc':list(e['loc'])} for e in error.errors()]}) from None
        except OpenClawSemanticError as error:
            from .openclaw_semantic import (OpenClawSemanticInvalidJSONError, OpenClawSemanticStructuredOutputError,
                OpenClawSemanticTimeoutError, OpenClawSemanticGatewayUnavailableError, OpenClawSemanticResponseError)
            category = ('invalid_json' if isinstance(error,OpenClawSemanticInvalidJSONError) else
                        'schema_invalid_decision' if isinstance(error,OpenClawSemanticStructuredOutputError) else
                        'malformed_completion' if isinstance(error,OpenClawSemanticResponseError) else 'model_not_completed')
            code = ('timeout' if isinstance(error,OpenClawSemanticTimeoutError) else
                    'transport_unavailable' if isinstance(error,OpenClawSemanticGatewayUnavailableError) else type(error).__name__)
            raise OpenClawWholeMessageReportError('continuation completion unavailable',category=category,code=code,
                details={'exception_type':type(error).__name__}) from None
        except (TypeError, ValueError):
            raise OpenClawWholeMessageReportError('continuation completion malformed',category='invalid_json',code='unrecoverable_completion') from None
