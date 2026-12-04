"""The redaction engine: detection, overlap resolution, policies, known values, sessions, audit."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

from . import envfile
from .detectors import Detector, LiteralDetector, PatternDetector, Span, builtin_detectors
from .exceptions import ConfigError
from .normalize import normalize
from .vault import Vault

logger = logging.getLogger("redactllm")

ACTIONS = ("mask", "hash", "drop", "allow")
MODES = ("redact", "detect", "off")
ON_ERROR = ("block", "passthrough")
_LABEL_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _check_label(label: str) -> str:
    label = label.upper()
    if not _LABEL_RE.match(label):
        raise ConfigError(f"invalid label {label!r}: use letters, digits and underscores")
    return label


@dataclass(frozen=True)
class Entity:
    label: str
    start: int
    end: int
    text: str
    replacement: str
    action: str
    score: float
    source: str


@dataclass
class RedactResult:
    text: str
    entities: List[Entity] = field(default_factory=list)

    @property
    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for e in self.entities:
            out[e.label] = out.get(e.label, 0) + 1
        return out

    @property
    def changed(self) -> bool:
        return any(e.action != "allow" for e in self.entities)


# --------------------------------------------------------------------------- context variables

_known: contextvars.ContextVar[tuple] = contextvars.ContextVar("redactllm_known", default=())
_session_vault: contextvars.ContextVar[Optional[Vault]] = contextvars.ContextVar("redactllm_vault", default=None)


class Redactor:
    """Detects and replaces personal data. Thread-safe; usually used through the module-level
    functions (``redactllm.redact()``, ``redactllm.install()``...)."""

    def __init__(
        self,
        *,
        policy: Optional[Mapping[str, str]] = None,
        default_action: str = "mask",
        detectors: Optional[Sequence[Detector]] = None,
        vault: Optional[Vault] = None,
        min_score: float = 0.0,
        hash_salt: str = "",
    ):
        self.vault = vault if vault is not None else Vault()
        self._detectors: List[Detector] = list(detectors) if detectors is not None else builtin_detectors()
        self._allow: List[LiteralDetector] = []
        self._policy: Dict[str, str] = {}
        self.default_action = self._check_action(default_action)
        self.min_score = min_score
        self.hash_salt = hash_salt
        self._lock = threading.Lock()
        if policy:
            self.set_policy(policy)

    # ------------------------------------------------------------------ configuration

    @staticmethod
    def _check_action(action: str) -> str:
        if action not in ACTIONS:
            raise ConfigError(f"unknown action {action!r}; choose one of {ACTIONS}")
        return action

    def set_policy(self, policy: Mapping[str, str]) -> None:
        """Per-label action: ``{"EMAIL": "hash", "IP_ADDRESS": "allow"}``. Unlisted labels use
        ``default_action`` (``"mask"``)."""
        for label, action in policy.items():
            self._policy[_check_label(label)] = self._check_action(action)

    def action_for(self, label: str) -> str:
        return self._policy.get(label, self.default_action)

    def add_detector(self, detector: Detector) -> None:
        with self._lock:
            self._detectors.append(detector)

    def add_pattern(
        self,
        label: str,
        pattern: str,
        *,
        validator: Optional[Callable[[str], bool]] = None,
        context: Sequence[str] = (),
        require_context: bool = False,
        flags: int = 0,
        score: float = 0.9,
    ) -> None:
        """Add a regex for your own identifier format, e.g. ``add_pattern("EMPLOYEE_ID", r"\\bEMP-\\d{6}\\b")``."""
        try:
            det = PatternDetector(
                _check_label(label),
                pattern,
                validator=validator,
                context=context,
                require_context=require_context,
                flags=flags,
                score=score,
                name=f"custom:{label}",
            )
        except re.error as exc:
            raise ConfigError(f"invalid pattern for {label}: {exc}") from exc
        self.add_detector(det)

    def add_terms(self, label: str, terms: Iterable[str]) -> None:
        """Always redact these exact values (names, codenames, hostnames...)."""
        self.add_detector(LiteralDetector(_check_label(label), list(terms), score=0.99, source="terms"))

    def add_names(self, first_names: Iterable[str] = (), surnames: Iterable[str] = ()) -> None:
        """Teach the name detector more given names and surnames (case does not matter)."""
        from .names import PersonDetector

        first_names, surnames = list(first_names), list(surnames)
        with self._lock:
            for det in self._detectors:
                if isinstance(det, PersonDetector):
                    det.add_names(first_names, surnames)

    def allow_terms(self, terms: Iterable[str]) -> None:
        """Never redact text inside these values (e.g. your support email or company name)."""
        with self._lock:
            self._allow.append(LiteralDetector("ALLOW", list(terms), source="allow"))

    # ------------------------------------------------------------------ detection

    def _all_detectors(self) -> List[Detector]:
        dets = list(self._detectors)
        for label, values in _known.get():
            dets.append(LiteralDetector(label, values, score=1.0, source="known"))
        return dets

    def detect(self, text: str) -> List[Span]:
        """Return non-overlapping spans, highest-confidence first wins."""
        if not text:
            return []
        norm = normalize(text)
        candidates: List[Span] = []
        for det in self._all_detectors():
            for span in det.detect(norm):
                if span.score >= self.min_score and span.end > span.start:
                    candidates.append(span)
        if not candidates:
            return []
        allowed = [s for a in self._allow for s in a.detect(norm)]
        if allowed:
            candidates = [c for c in candidates if not any(a.start <= c.start and c.end <= a.end for a in allowed)]
        # A match fully inside a longer confident match yields to it (a known name inside an
        # email address must not split the address).
        candidates = [
            c
            for c in candidates
            if not any(
                o is not c and o.length > c.length and o.score >= 0.8 and o.start <= c.start and c.end <= o.end
                for o in candidates
            )
        ]
        candidates.sort(key=lambda s: (-s.score, -s.length, s.start))
        chosen: List[Span] = []
        for c in candidates:
            if all(c.end <= s.start or c.start >= s.end for s in chosen):
                chosen.append(c)
        chosen.sort(key=lambda s: s.start)
        return chosen

    # ------------------------------------------------------------------ redact / restore

    def _replacement(self, label: str, value: str, action: str, vault: Vault) -> str:
        if action == "mask":
            return vault.placeholder(label, value)
        if action == "hash":
            digest = hashlib.sha256((self.hash_salt + normalize(value)).encode()).hexdigest()[:8]
            return f"<{label}#{digest}>"
        if action == "drop":
            return f"<{label}>"
        return value

    def current_vault(self) -> Vault:
        v = _session_vault.get()
        return v if v is not None else self.vault

    def redact(self, text: str, *, vault: Optional[Vault] = None) -> RedactResult:
        """Replace personal data in ``text``. Masked values can be restored with :meth:`restore`."""
        if not isinstance(text, str) or not text:
            return RedactResult(text if isinstance(text, str) else "")
        vault = vault if vault is not None else self.current_vault()
        spans = self.detect(text)
        if not spans:
            return RedactResult(text)
        out, entities, pos = [], [], 0
        for s in spans:
            value = text[s.start : s.end]
            action = self.action_for(s.label)
            repl = self._replacement(s.label, value, action, vault)
            out.append(text[pos : s.start])
            out.append(repl)
            pos = s.end
            entities.append(Entity(s.label, s.start, s.end, value, repl, action, s.score, s.source))
        out.append(text[pos:])
        return RedactResult("".join(out), entities)

    def restore(self, text: str, *, vault: Optional[Vault] = None) -> str:
        return (vault if vault is not None else self.current_vault()).restore(text)

    def restore_partial(
        self,
        text: str,
        *,
        rules: Optional[Mapping[str, object]] = None,
        char: str = "*",
        vault: Optional[Vault] = None,
    ) -> str:
        """Like :meth:`restore`, with part of each value hidden per label (``******2345``)."""
        from .reveal import resolve

        return (vault if vault is not None else self.current_vault()).restore(text, resolve(rules, char))


# --------------------------------------------------------------------------- global configuration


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
) -> Config:
    """Change global behaviour. ``REDACTLLM_MODE`` (environment or ``.env``) always overrides ``mode``."""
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
    for fn in list(_listeners):
        try:
            fn(event)
        except Exception:  # a broken audit hook must never break the app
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


@contextlib.contextmanager
def session(vault: Optional[Vault] = None) -> Iterator[Vault]:
    """Use a separate vault (placeholder numbering) for one conversation or request scope."""
    vault = vault if vault is not None else Vault()
    token = _session_vault.set(vault)
    try:
        yield vault
    finally:
        _session_vault.reset(token)


@contextlib.contextmanager
def context(known: Mapping[str, Iterable[str]]) -> Iterator[None]:
    """Values your app already knows are personal data (from a user or patient record).
    They are always masked, in any spacing, case or digit script::

        with redactllm.context(known={"PERSON": [user.name], "PHONE": [user.phone]}):
            client.chat.completions.create(...)
    """
    extra = tuple((_check_label(label), tuple(str(x) for x in values if x)) for label, values in known.items())
    token = _known.set(_known.get() + extra)
    try:
        yield
    finally:
        _known.reset(token)
