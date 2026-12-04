"""Global state: configuration, the REDACTLLM_ENABLED kill switch, audit hooks and the default redactor."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional

from ..exceptions import ConfigError
from . import envfile
from .redactor import Redactor

logger = logging.getLogger("redactllm")

MODES = ("redact", "detect", "off")
ON_ERROR = ("block", "passthrough")


@dataclass
class Config:
    mode: str = "redact"  # redact | detect (dry run) | off
    on_error: str = "block"  # block | passthrough
    log_counts: bool = True


_config = Config()
_listeners: List[Callable[[dict], None]] = []


def configure(
    *,
    mode: Optional[str] = None,
    on_error: Optional[str] = None,
    policy: Optional[Mapping[str, str]] = None,
    min_score: Optional[float] = None,
    hash_salt: Optional[str] = None,
    log_counts: Optional[bool] = None,
    fake: Optional[bool] = None,
) -> Config:
    """Change global behaviour. ``REDACTLLM_MODE`` (environment or ``.env``) always overrides ``mode``.

    ``fake=True`` sends realistic fake values instead of ``<PHONE_1>``-style placeholders (see
    :func:`redactllm.set_policy`)."""
    if mode is not None:
        if mode not in MODES:
            raise ConfigError(f"unknown mode {mode!r}; choose one of {MODES}")
        _config.mode = mode
    if on_error is not None:
        if on_error not in ON_ERROR:
            raise ConfigError(f"unknown on_error {on_error!r}; choose one of {ON_ERROR}")
        _config.on_error = on_error
    if policy is not None:
        default_redactor().set_policy(policy)
    if min_score is not None:
        default_redactor().min_score = min_score
    if hash_salt is not None:
        default_redactor().hash_salt = hash_salt
    if log_counts is not None:
        _config.log_counts = log_counts
    if fake is not None:
        default_redactor().set_policy(fake=fake)
    return _config


_FALSE = ("0", "false", "no", "off", "disabled")
_TRUE = ("1", "true", "yes", "on", "enabled", "")


def enabled() -> bool:
    """``False`` when the kill switch ``REDACTLLM_ENABLED=false`` is set, in the environment or in
    a ``.env`` file. Then redactllm does nothing at all: ``install()`` and ``wrap()`` patch nothing,
    integrations pass requests through, and ``redact()`` returns text unchanged."""
    raw = (envfile.get("REDACTLLM_ENABLED") or "").strip().lower()
    if raw in _FALSE:
        return False
    if raw not in _TRUE:
        logger.warning("redactllm: ignoring REDACTLLM_ENABLED=%r; use true or false", raw)
    return True


def effective_mode() -> str:
    """The mode in force: ``off`` if disabled, else ``REDACTLLM_MODE`` (environment or ``.env``),
    else the mode set with :func:`configure`."""
    if not enabled():
        return "off"
    env = (envfile.get("REDACTLLM_MODE") or "").strip().lower()
    return env if env in MODES else _config.mode


def get_config() -> Config:
    return _config


def on_redact(fn: Callable[[dict], None]) -> Callable[[dict], None]:
    """Register an audit callback. It receives counts only, never the original values:
    ``{"direction": "request", "url": ..., "mode": "redact", "counts": {"PHONE": 1}}``."""
    _listeners.append(fn)
    return fn


def clear_listeners() -> None:
    _listeners.clear()


def emit_audit(event: dict) -> None:
    if _config.log_counts and event.get("counts"):
        logger.info("redactllm: %s %s %s", event.get("mode"), event.get("direction"), event["counts"])
    for fn in _listeners:
        try:
            fn(event)
        except Exception:  # noqa: PERF203 - a broken audit hook must never break the app
            logger.exception("redactllm: audit listener failed")


# --------------------------------------------------------------------------- default instance

_default: Optional[Redactor] = None
_default_lock = threading.Lock()


def default_redactor() -> Redactor:
    global _default
    if _default is None:
        with _default_lock:
            if _default is None:
                _default = Redactor()
    return _default


def reset() -> None:
    """Restore the default configuration (mainly for tests)."""
    global _default
    with _default_lock:
        _default = Redactor()
    _config.mode, _config.on_error, _config.log_counts = "redact", "block", True
    clear_listeners()
    envfile.clear_cache()
