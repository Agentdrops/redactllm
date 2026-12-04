"""redactllm: keep personal data out of LLM APIs, and put it back in the answer.

Quick start::

    import redactllm
    redactllm.install()          # every OpenAI / Anthropic client created afterwards is protected

    from openai import OpenAI
    client = OpenAI()            # unchanged

Or explicitly: ``redactllm.wrap(client)`` / ``OpenAI(http_client=redactllm.http_client())``.
Plain text: ``redactllm.redact("call 98450 12345").text`` -> ``"call <PHONE_1>"``.

No LLMs, no models, no network calls: detection is regex + checksums + context rules. Each LLM
request gets its own placeholder vault in your process memory, so users never see each other's data.
"""

from __future__ import annotations

__version__ = "0.1.1"

import logging
from typing import Iterable, Mapping, Optional

from . import fakes, reveal
from .core.config import (
    Config,
    configure,
    default_redactor,
    effective_mode,
    enabled,
    get_config,
    on_redact,
    reset,
)
from .core.redactor import Entity, Redactor, RedactResult, context, session
from .core.vault import StreamRestorer, Vault
from .detection.base import Detector, PatternDetector, Span
from .exceptions import ConfigError, RedactionError, RedactLLMError
from .http.transport import async_http_client, http_client, install, installed, uninstall, unwrap, wrap

# A library must not configure logging; the app decides where redactllm's messages go.
logging.getLogger("redactllm").addHandler(logging.NullHandler())


def redact(text: str, *, vault: Optional[Vault] = None) -> RedactResult:
    """Redact personal data in ``text`` using the default redactor.
    Returns ``text`` unchanged when ``REDACTLLM_ENABLED=false``.

    Restore with ``result.restore(answer)``: it puts back only this call's values. Without
    ``vault=`` or an active :func:`session`, the process-wide vault is used, which is shared by
    every caller; don't pair it with module-level :func:`restore` on a multi-user server."""
    if not enabled():
        return RedactResult(text if isinstance(text, str) else "")
    return default_redactor().redact(text, vault=vault)


def restore(text: str, *, vault: Optional[Vault] = None) -> str:
    """Put original values back in place of placeholders, from the active :func:`session` vault or
    the process-wide one. On a multi-user server prefer ``RedactResult.restore()``."""
    return default_redactor().restore(text, vault=vault)


def restore_partial(
    text: str,
    *,
    rules: Optional[Mapping[str, object]] = None,
    char: str = "*",
    vault: Optional[Vault] = None,
) -> str:
    """Put original values back with part of each one hidden, chosen per label::

        restore_partial("We'll call <PHONE_1>, <PERSON_1>")  # "We'll call ******2345, Ravi"

    Phone, Aadhaar, card, PAN... show their last 4 characters, emails and UPI IDs their first letter
    and domain; names, addresses and your own labels come back in full. Override per label with a
    function, an int (keep that many last characters), ``"show"`` or ``"hide"``:
    ``rules={"PHONE": 2, "PERSON": "hide", "EMPLOYEE_ID": redactllm.reveal.keep_first(3)}``."""
    return default_redactor().restore_partial(text, rules=rules, char=char, vault=vault)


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


def set_policy(policy: Optional[dict] = None, *, fake: Optional[bool] = None) -> None:
    """Per-label action: ``mask`` (default, reversible placeholder), ``fake`` (reversible realistic
    fake value), ``hash``, ``drop`` or ``allow``::

        set_policy({"PHONE": "fake", "EMAIL": "hash"})
        set_policy(fake=True)    # every masked label that can be faked gets a fake value
        set_policy(fake=False)   # back to placeholders (the default)
    """
    default_redactor().set_policy(policy, fake=fake)


def set_faker(label: str, faker) -> None:
    """Fake values for your own label: ``set_faker("EMPLOYEE_ID", lambda v, rng: f"EMP-{rng.randint(0, 999999):06d}")``.
    See :mod:`redactllm.fakes` for ready-made fakers."""
    default_redactor().set_faker(label, faker)


__all__ = [
    "Config",
    "ConfigError",
    "Detector",
    "Entity",
    "PatternDetector",
    "RedactLLMError",
    "RedactResult",
    "RedactionError",
    "Redactor",
    "Span",
    "StreamRestorer",
    "Vault",
    "__version__",
    "add_detector",
    "add_pattern",
    "add_terms",
    "allow_terms",
    "async_http_client",
    "configure",
    "context",
    "detect",
    "effective_mode",
    "enabled",
    "fakes",
    "get_config",
    "http_client",
    "install",
    "installed",
    "on_redact",
    "redact",
    "reset",
    "restore",
    "restore_partial",
    "reveal",
    "session",
    "set_faker",
    "set_policy",
    "uninstall",
    "unwrap",
    "wrap",
]
