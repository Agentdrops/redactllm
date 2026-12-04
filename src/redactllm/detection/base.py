"""Detector building blocks: spans, the Detector interface, regex and literal-value detectors."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional, Sequence

from ..core.normalize import digits_only, normalize


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    score: float = 0.9
    source: str = "rule"

    @property
    def length(self) -> int:
        return self.end - self.start


class Detector:
    """Base class. Subclass and implement :meth:`detect` to plug in any detection logic."""

    name = "custom"

    def detect(self, text: str) -> Iterable[Span]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class PatternDetector(Detector):
    """A regex plus optional validator and context words.

    - ``validator`` receives the matched text and returns True to keep the match.
    - ``context``: words that raise confidence when found near the match.
    - ``require_context``: drop matches with no context word nearby (for ambiguous formats).
    """

    label: str
    pattern: str
    validator: Optional[Callable[[str], bool]] = None
    context: Sequence[str] = ()
    require_context: bool = False
    score: float = 0.85
    flags: int = 0
    group: int = 0
    window: int = 48
    name: str = "pattern"
    _rx: re.Pattern = field(init=False, repr=False)
    _ctx: Optional[re.Pattern] = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self._rx = re.compile(self.pattern, self.flags)
        if self.context:
            words = "|".join(re.escape(w) for w in self.context)
            self._ctx = re.compile(rf"(?<![A-Za-z])(?:{words})(?![A-Za-z])", re.IGNORECASE)

    def _has_context(self, text: str, start: int, end: int) -> bool:
        if self._ctx is None:
            return False
        lo, hi = max(0, start - self.window), min(len(text), end + self.window)
        return bool(self._ctx.search(text, lo, hi))

    def detect(self, text: str) -> Iterator[Span]:
        for m in self._rx.finditer(text):
            start, end = m.span(self.group)
            value = m.group(self.group)
            if self.validator is not None and not self.validator(value):
                continue
            has_ctx = self._has_context(text, start, end)
            if self.require_context and not has_ctx:
                continue
            score = min(1.0, self.score + (0.1 if has_ctx else 0.0))
            yield Span(start, end, self.label, score, self.name)


# --------------------------------------------------------------------------- literal values


def literal_pattern(value: str) -> Optional[str]:
    """Regex that matches ``value`` flexibly: case-insensitive, any spacing, and - for numbers -
    any separators or digit script between the digits."""
    value = normalize(value).strip()
    if not value:
        return None
    digits = digits_only(value)
    if digits and len(digits) >= 4 and len(digits) >= 0.7 * len(re.sub(r"\W", "", value)):
        body = r"[ \-.()]{0,2}".join(digits)
        return rf"(?<!\d){body}(?!\d)"
    words = [re.escape(w) for w in value.split()]
    body = r"\s+".join(words)
    pre = r"(?<!\w)" if value[0].isalnum() else ""
    post = r"(?!\w)" if value[-1].isalnum() else ""
    return f"{pre}{body}{post}"


class LiteralDetector(Detector):
    """Matches a fixed list of values (known PII, custom terms)."""

    name = "literal"

    def __init__(self, label: str, values: Iterable[str], score: float = 1.0, source: str = "terms"):
        self.label = label
        self.score = score
        self.source = source
        parts = [p for p in (literal_pattern(x) for x in values if x) if p]
        self._rx = re.compile("|".join(f"(?:{p})" for p in parts), re.IGNORECASE) if parts else None

    def detect(self, text: str) -> Iterator[Span]:
        if self._rx is None:
            return
        for m in self._rx.finditer(text):
            if m.end() > m.start():
                yield Span(m.start(), m.end(), self.label, self.score, self.source)
