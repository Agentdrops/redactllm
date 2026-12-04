"""redactllm: keep personal data out of LLM APIs, and put it back in the answer.

Quick start::

    import redactllm
    redactllm.install()          # every OpenAI / Anthropic client created afterwards is protected

    from openai import OpenAI
    client = OpenAI()            # unchanged

Or explicitly: ``redactllm.wrap(client)`` / ``OpenAI(http_client=redactllm.http_client())``.
Plain text: ``redactllm.redact("call 98450 12345").text`` -> ``"call <PHONE_1>"``.

No LLMs, no models, no network calls: detection is regex + checksums + context rules, and the
placeholder vault lives in your process memory.
"""

from __future__ import annotations

__version__ = "0.1.0"

from typing import Iterable, Optional

from .detectors import Detector, PatternDetector, Span
from .engine import (
    Config,
    Entity,
    Redactor,
    RedactResult,
    configure,
    context,
    default_redactor,
    effective_mode,
    enabled,
    get_config,
    on_redact,
    reset,
    session,
)
from .exceptions import ConfigError, RedactionError, RedactLLMError
from .transport import async_http_client, http_client, install, installed, uninstall, unwrap, wrap
from .vault import StreamRestorer, Vault


def redact(text: str, *, vault: Optional[Vault] = None) -> RedactResult:
    """Redact personal data in ``text`` using the default redactor.
    Returns ``text`` unchanged when ``REDACTLLM_ENABLED=false``."""
    if not enabled():
        return RedactResult(text if isinstance(text, str) else "")
    return default_redactor().redact(text, vault=vault)


def restore(text: str, *, vault: Optional[Vault] = None) -> str:
    """Put original values back in place of placeholders."""
    return default_redactor().restore(text, vault=vault)


def detect(text: str) -> list:
    """Return detected spans without changing anything (none when ``REDACTLLM_ENABLED=false``)."""
    if not enabled():
        return []
    return default_redactor().detect(text)


def add_pattern(label: str, pattern: str, **kwargs) -> None:
    """Add your own identifier format: ``add_pattern("EMPLOYEE_ID", r"\\bEMP-\\d{6}\\b")``."""
    default_redactor().add_pattern(label, pattern, **kwargs)


def add_terms(label: str, terms: Iterable[str]) -> None:
    """Always redact these exact values (names, codenames, hostnames)."""
    default_redactor().add_terms(label, terms)


def allow_terms(terms: Iterable[str]) -> None:
    """Never redact inside these values (your support email, company name...)."""
    default_redactor().allow_terms(terms)


def add_detector(detector: Detector) -> None:
    """Plug in any detection logic (a :class:`Detector` subclass)."""
    default_redactor().add_detector(detector)


def set_policy(policy: dict) -> None:
    """Per-label action: ``mask`` (default, reversible), ``hash``, ``drop`` or ``allow``."""
    default_redactor().set_policy(policy)


__all__ = [
    "__version__",
    "redact",
    "restore",
    "detect",
    "install",
    "uninstall",
    "installed",
    "wrap",
    "unwrap",
    "http_client",
    "async_http_client",
    "configure",
    "get_config",
    "effective_mode",
    "enabled",
    "set_policy",
    "add_pattern",
    "add_terms",
    "allow_terms",
    "add_detector",
    "context",
    "session",
    "on_redact",
    "reset",
    "Redactor",
    "RedactResult",
    "Entity",
    "Config",
    "Vault",
    "StreamRestorer",
    "Detector",
    "PatternDetector",
    "Span",
    "RedactLLMError",
    "RedactionError",
    "ConfigError",
]
