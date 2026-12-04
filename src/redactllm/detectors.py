"""Rule-based detectors: regex + validation + context words. No models, no network."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional, Sequence

from . import validators as v
from .normalize import digits_only, normalize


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


def _digits(fn: Callable[[str], bool]) -> Callable[[str], bool]:
    return lambda s: fn(digits_only(s))


# --------------------------------------------------------------------------- building blocks

_NOT_DIGIT_BEFORE = r"(?<![\d\w])(?<!\d[ \-])"
_NOT_DIGIT_AFTER = r"(?![\d\w])(?![ \-]\d)"
_PHONE_END = r"(?![\d\w])"  # phones: 5+5 / 3-3-4 grouping cannot collide with 4-4-4 IDs
_SEP = r"[ \-]?"

UPI_HANDLES = (
    "ybl ibl axl okaxis okhdfcbank okicici oksbi paytm ptyes ptaxis pthdfc ptsbi apl yapl "
    "upi icici sbi hdfcbank axisbank kotak kmbl yesbank yesbankltd idfcbank idfcfirst pnb "
    "barodampay boi cnrb unionbank uboi indus federal fbl rbl aubank dbs hsbc citi sc "
    "freecharge jupiteraxis slice waaxis wahdfcbank wasbi waicici abfspay airtel jio "
    "postbank equitas ikwik pockets naviaxis superyes tapicici timecosmos zoicici"
).split()


def builtin_detectors() -> List[Detector]:
    """The default rule set. Order does not matter; overlaps are resolved by score."""
    from .addresses import AddressDetector  # these modules import Detector/Span from here
    from .names import PersonDetector

    upi_handles = "|".join(sorted(UPI_HANDLES, key=len, reverse=True))
    return [
        # ---- names and addresses (cue words, name lists, address structure)
        PersonDetector(),
        AddressDetector(),
        # ---- global
        PatternDetector(
            "EMAIL",
            r"(?<![\w.+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b",
            score=0.95,
            name="email",
        ),
        PatternDetector(
            "CREDIT_CARD",
            _NOT_DIGIT_BEFORE + r"(?:\d[ \-]?){12,18}\d" + _NOT_DIGIT_AFTER,
            validator=_digits(v.luhn_ok),
            context=("card", "credit", "debit", "visa", "mastercard", "rupay", "amex"),
            score=0.9,
            name="card",
        ),
        PatternDetector(
            "IBAN",
            r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b",
            validator=v.iban_ok,
            score=0.92,
            name="iban",
        ),
        PatternDetector(
            "IP_ADDRESS",
            r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)",
            validator=v.ip_ok,
            score=0.8,
            name="ipv4",
        ),
        PatternDetector(
            "IP_ADDRESS",
            r"(?<![:\w.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![:\w])",
            validator=v.ip_ok,
            score=0.8,
            name="ipv6",
        ),
        PatternDetector(
            "API_KEY",
            r"\b(?:sk-ant-[A-Za-z0-9_\-]{20,}|sk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}"
            r"|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,}"
            r"|xox[abprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{35}|hf_[A-Za-z0-9]{30,})",
            score=0.97,
            name="secret",
        ),
        # ---- phone numbers
        PatternDetector(
            "PHONE",
            _NOT_DIGIT_BEFORE + r"(?:(?:\+|00)91[ \-]?|0)?[6-9]\d{4}[ \-]?\d{5}" + _PHONE_END,
            context=("phone", "mobile", "call", "whatsapp", "contact", "mob", "ph"),
            score=0.85,
            name="phone_in",
        ),
        PatternDetector(
            "PHONE",
            _NOT_DIGIT_BEFORE + r"(?:(?:\+|00)91[ \-]?)?[6-9]\d{2}[ \-]\d{3}[ \-]\d{4}" + _PHONE_END,
            context=("phone", "mobile", "call", "whatsapp", "contact"),
            score=0.85,
            name="phone_in_334",
        ),
        PatternDetector(
            "PHONE",
            r"(?<![\w+])\+(?!91)[1-9]\d{0,2}(?:[ \-.]?\(?\d{1,4}\)?){2,5}" + _NOT_DIGIT_AFTER,
            validator=lambda s: 8 <= len(digits_only(s)) <= 15,
            context=("phone", "mobile", "call", "tel", "contact"),
            score=0.8,
            name="phone_intl",
        ),
        # ---- India
        PatternDetector(
            "AADHAAR",
            _NOT_DIGIT_BEFORE + r"[2-9]\d{3}" + _SEP + r"\d{4}" + _SEP + r"\d{4}" + _NOT_DIGIT_AFTER,
            validator=_digits(v.aadhaar_ok),
            context=("aadhaar", "aadhar", "uidai", "uid"),
            score=0.95,
            name="aadhaar",
        ),
        PatternDetector(
            "PAN",
            r"\b[A-Za-z]{3}[PCHFATBLJGpchfatbljg][A-Za-z]\d{4}[A-Za-z]\b",
            validator=v.pan_ok,
            context=("pan", "permanent account", "income tax"),
            score=0.9,
            name="pan",
        ),
        PatternDetector(
            "GSTIN",
            r"\b\d{2}[A-Za-z]{5}\d{4}[A-Za-z][1-9A-Za-z][Zz][0-9A-Za-z]\b",
            validator=v.gstin_ok,
            context=("gst", "gstin"),
            score=0.97,
            name="gstin",
        ),
        PatternDetector(
            "IFSC",
            r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
            context=("ifsc", "branch", "bank", "neft", "rtgs", "imps"),
            score=0.85,
            name="ifsc",
        ),
        PatternDetector(
            "UPI_ID",
            rf"(?<![\w.\-])[A-Za-z0-9.\-_]{{2,256}}@(?:{upi_handles})(?![\w\-]|\.[A-Za-z0-9])",
            flags=re.IGNORECASE,
            context=("upi", "vpa", "gpay", "phonepe", "paytm", "pay"),
            score=0.95,
            name="upi",
        ),
        PatternDetector(
            "UPI_ID",
            r"(?<![\w.\-])[A-Za-z0-9.\-_]{2,256}@[A-Za-z]{2,32}(?![\w\-@]|\.[A-Za-z0-9])",
            context=("upi", "vpa", "upi id", "gpay", "phonepe"),
            require_context=True,
            score=0.85,
            name="upi_ctx",
        ),
        PatternDetector(
            "PASSPORT",
            r"\b[A-PR-WYa-pr-wy][1-9]\d{5}[1-9]\b",
            context=("passport",),
            require_context=True,
            score=0.85,
            name="passport_in",
        ),
        PatternDetector(
            "VOTER_ID",
            r"\b[A-Z]{3}\d{7}\b",
            context=("voter", "epic", "election"),
            require_context=True,
            score=0.85,
            name="voter_in",
        ),
    ]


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
