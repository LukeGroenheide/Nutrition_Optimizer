"""Explicit, single-chat opt-in for the controlled semantic report pilot."""

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import os

PILOT_ENABLED_ENV_VAR = "NUTRITION_OPTIMIZER_SEMANTIC_REPORT_PILOT_ENABLED"
PILOT_CHAT_ENV_VAR = "NUTRITION_OPTIMIZER_SEMANTIC_REPORT_PILOT_CHAT_GUID"


@dataclass(frozen=True, slots=True)
class SemanticReportPilotConfig:
    enabled: bool = False
    chat_guid: str | None = None

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("pilot enabled must be a boolean")
        if self.chat_guid is not None and (
            not isinstance(self.chat_guid, str) or not self.chat_guid.strip()
            or self.chat_guid != self.chat_guid.strip()
            or any(char in self.chat_guid for char in "*?,\n\r")
        ):
            raise ValueError("pilot requires one exact chat GUID")
        if self.enabled and self.chat_guid is None:
            raise ValueError("enabled pilot requires one exact chat GUID")

    def accepts(self, chat_guid: str) -> bool:
        return self.enabled and self.chat_guid == chat_guid

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "SemanticReportPilotConfig":
        """Invalid or incomplete configuration disables the pilot, retaining legacy.

        Accept only literal true/false (case insensitive); never infer opt-in
        from an allowlist alone. Diagnostics contain no configuration values.
        """
        source = os.environ if environ is None else environ
        try:
            value = source.get(PILOT_ENABLED_ENV_VAR, "false").strip().casefold()
            if value not in {"true", "false"}:
                raise ValueError("invalid pilot boolean")
            return cls(value == "true", source.get(PILOT_CHAT_ENV_VAR))
        except (ValueError, TypeError, AttributeError):
            logging.getLogger(__name__).warning("Semantic report pilot configuration invalid; pilot disabled")
            return cls()
