"""The redaction engine: detection, overlap resolution, policies, known values and sessions."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from ..detection.base import Detector, LiteralDetector, PatternDetector, Span
from ..detection.builtin import builtin_detectors
from ..exceptions import ConfigError
from ..fakes import Faker, faker_for
from ..reveal import resolve
from .normalize import normalize
from .vault import Vault

ACTIONS = ("mask", "fake", "hash", "drop", "allow")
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
    vault: Optional[Vault] = field(default=None, repr=False, compare=False)

    def restore(self, text: str) -> str:
        """Put back the values this result replaced, and only those: placeholders from any other
        redaction stay as they are. Safe on a server shared by many users."""
        return self.vault.restore(text) if self.vault is not None else text

    def restore_partial(self, text: str, *, rules: Optional[Mapping[str, object]] = None, char: str = "*") -> str:
        """Like :meth:`restore`, with part of each value hidden per label (``******2345``)."""
        return self.vault.restore(text, resolve(rules, char)) if self.vault is not None else text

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
        fake: bool = False,
    ):
        self.vault = vault if vault is not None else Vault()
        self._detectors: List[Detector] = list(detectors) if detectors is not None else builtin_detectors()
        self._allow: List[LiteralDetector] = []
        self._policy: Dict[str, str] = {}
        self.default_action = self._check_action(default_action)
        self.min_score = min_score
        self.hash_salt = hash_salt
        self.fake = bool(fake)
        self._fakers: Dict[str, Faker] = {}
        self._lock = threading.Lock()
        if policy:
            self.set_policy(policy)

    # ------------------------------------------------------------------ configuration

    @staticmethod
    def _check_action(action: str) -> str:
        if action not in ACTIONS:
            raise ConfigError(f"unknown action {action!r}; choose one of {ACTIONS}")
        return action

    def set_policy(self, policy: Optional[Mapping[str, str]] = None, *, fake: Optional[bool] = None) -> None:
        """Per-label action: ``{"EMAIL": "hash", "PHONE": "fake", "IP_ADDRESS": "allow"}``. Unlisted
        labels use ``default_action`` (``"mask"``).

        ``fake=True`` sends a realistic fake value instead of a placeholder for every masked label
        that has a faker (``fake=False``, the default, turns that off again). Labels set to another
        action keep it."""
        for label, action in (policy or {}).items():
            self._policy[_check_label(label)] = self._check_action(action)
        if fake is not None:
            self.fake = bool(fake)

    def set_faker(self, label: str, faker: Faker) -> None:
        """Teach the ``fake`` policy a label: ``faker(value, rng) -> str`` makes one fake value
        (``rng`` is a :class:`random.Random`). Overrides the built-in faker for that label."""
        if not callable(faker):
            raise ConfigError(f"faker for {label} must be a function (value, rng) -> str")
        self._fakers[_check_label(label)] = faker

    def action_for(self, label: str) -> str:
        action = self._policy.get(label, self.default_action)
        if action == "mask" and self.fake and faker_for(label, self._fakers) is not None:
            return "fake"
        return action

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

    def _replacement(self, label: str, value: str, action: str, vault: Vault, text: str = "") -> Tuple[str, str]:
        """The text to send in place of ``value``, and the action actually taken."""
        if action == "fake":
            faker = faker_for(label, self._fakers)
            fake = vault.fake(label, value, faker, avoid=text, aliases=label == "PERSON") if faker else None
            if fake is not None:
                return fake, "fake"
            action = "mask"  # no faker for this label, or no usable fake: use a placeholder
        return self._plain_replacement(label, value, action, vault), action

    def _plain_replacement(self, label: str, value: str, action: str, vault: Vault) -> str:
        if action == "mask":
            return vault.placeholder(label, value)
        if action == "hash":
            digest = hashlib.sha256((self.hash_salt + normalize(value)).encode()).hexdigest()[:8]
            return f"<{label}#{digest}>"
        if action == "drop":
            return f"<{label}>"
        return value

    def current_vault(self) -> Vault:
        """The active :func:`session` vault, else this redactor's process-wide vault."""
        v = _session_vault.get()
        return v if v is not None else self.vault

    def request_vault(self) -> Vault:
        """The vault for one LLM call: the active :func:`session` vault if there is one, else a new
        empty vault. Never the process-wide vault, so placeholders in one user's response can only
        be restored with that same request's values, never another user's."""
        v = _session_vault.get()
        return v if v is not None else Vault()

    def redact(self, text: str, *, vault: Optional[Vault] = None) -> RedactResult:
        """Replace personal data in ``text``. Masked and faked values can be restored with :meth:`restore`."""
        vault = vault if vault is not None else self.current_vault()
        if not isinstance(text, str) or not text:
            return RedactResult(text if isinstance(text, str) else "", vault=vault)
        spans = self.detect(text)
        if not spans:
            return RedactResult(text, vault=vault)
        out, entities, pos = [], [], 0
        for s in spans:
            value = text[s.start : s.end]
            repl, action = self._replacement(s.label, value, self.action_for(s.label), vault, text)
            out.append(text[pos : s.start])
            out.append(repl)
            pos = s.end
            entities.append(Entity(s.label, s.start, s.end, value, repl, action, s.score, s.source))
        out.append(text[pos:])
        return RedactResult("".join(out), entities, vault)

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
        return (vault if vault is not None else self.current_vault()).restore(text, resolve(rules, char))


def in_session() -> bool:
    """True inside :func:`session`."""
    return _session_vault.get() is not None


@contextlib.contextmanager
def session(vault: Optional[Vault] = None) -> Iterator[Vault]:
    """Share one vault across several requests, for one conversation or user.

    Integrations already use a fresh vault for every request, which is right for chat APIs that
    resend the whole conversation each time. Use a session when the provider keeps the conversation
    for you (OpenAI ``previous_response_id`` or ``conversation``, Assistants threads), so a
    placeholder from an earlier request can still be restored. Give each user or conversation its
    own session; never share one between users."""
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
