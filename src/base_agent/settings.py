"""Configuration of the agent, read once from the environment by the entry point."""

import ipaddress
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Final
from urllib.parse import urlsplit

from base_agent.agent.conversation import MAX_QUESTION_CHARS, MAX_TURNS, SYSTEM_PROMPT
from base_agent.workers.react.llm.model_adapter import CALL_TIMEOUT_S, MAX_COMPLETION_TOKENS, MODEL

ENV_PREFIX: Final = "BASE_AGENT_"
_SHUTDOWN_MARGIN_S: Final = 5.0


class ConfigError(ValueError):
    """The environment does not describe a usable configuration."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Every field can be set with the environment variable BASE_AGENT_<FIELD NAME IN UPPER CASE>.

    The OpenAI client reads OPENAI_API_KEY and OPENAI_BASE_URL itself; from_env() only checks
    them, and never stores the key."""

    model: str = MODEL
    max_completion_tokens: int = MAX_COMPLETION_TOKENS
    call_timeout_s: float = CALL_TIMEOUT_S  # one model call, SDK retries included
    max_retries: int = 2  # SDK retries of a failed request
    turn_timeout_s: float = 90.0  # a whole turn; longer than a model call
    max_history_turns: int = MAX_TURNS
    max_question_chars: int = MAX_QUESTION_CHARS
    system_prompt: str = SYSTEM_PROMPT

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ConfigError("model must not be empty")
        if min(self.max_completion_tokens, self.max_history_turns, self.max_question_chars) < 1:
            raise ConfigError("max_completion_tokens, max_history_turns and max_question_chars must be positive")
        if self.max_retries < 0:
            raise ConfigError("max_retries must not be negative")
        if not all(math.isfinite(t) for t in (self.call_timeout_s, self.turn_timeout_s)):
            raise ConfigError("call_timeout_s and turn_timeout_s must be finite numbers")  # "nan" parses as a float
        if self.call_timeout_s <= 0:
            raise ConfigError("call_timeout_s must be positive")
        if self.turn_timeout_s <= self.call_timeout_s:
            raise ConfigError("turn_timeout_s must be longer than call_timeout_s, or slow but valid calls are cut")

    @property
    def shutdown_timeout_s(self) -> float:
        """How long a turn still in flight at exit may take: never shorter than a turn."""
        return self.turn_timeout_s + _SHUTDOWN_MARGIN_S

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> Settings:
        check_openai_env(environ)
        values: dict[str, object] = {}
        for f in fields(cls):
            raw = environ.get(ENV_PREFIX + f.name.upper())
            if raw is None:
                continue
            kind = type(f.default)
            try:
                values[f.name] = kind(raw)
            except ValueError:
                raise ConfigError(
                    f"{ENV_PREFIX}{f.name.upper()} must be a valid {kind.__name__}, got {raw!r}"
                ) from None
        return cls(**values)  # ty: ignore[invalid-argument-type]


def check_openai_env(environ: Mapping[str, str]) -> None:
    """Fail fast, before any prompt is shown, on a configuration that cannot work or is unsafe."""
    if not environ.get("OPENAI_API_KEY", "").strip():
        raise ConfigError("OPENAI_API_KEY is not set")
    base_url = environ.get("OPENAI_BASE_URL")
    if base_url is None:
        return
    parts = urlsplit(base_url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and _is_loopback(parts.hostname):
        return  # a local proxy or test server
    # the API key travels in every request: never send it in clear text over the network
    raise ConfigError("OPENAI_BASE_URL must be an https:// URL (plain http is allowed only for localhost)")


def _is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return host is not None and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
