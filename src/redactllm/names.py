"""Rule-based person-name detection. No models: cue words, name lists and capitalisation.

A name is reported when one of these holds:

- it follows an honorific: ``Mr. Ravi Kumar``, ``Dr Sharma``, ``Smt. Lakshmi``, ``Shri R. K. Rao``;
- it follows a relation marker: ``S/o Ramesh Kumar``, ``D/o``, ``W/o``, ``C/o``, ``son of``;
  the name *before* the marker is a name too (``Ravi Kumar S/o Ramesh Kumar``);
- it follows a strong cue: ``my name is``, ``myself``, ``mera naam``, ``Name:``,
  ``Father's name:``, ``Patient name -``;
- it follows a weak cue (``I'm``, ``I am``, ``this is``, ``call me``) *and* contains a listed name;
- it is a run of two or more capitalised words containing a listed first name, or ending in a
  listed surname (``Priya Venkataraman``, ``Anitha Sharma``);
- it is a listed name followed by ``ji``, ``sir``, ``garu``, ``here`` or ``speaking``.

Runs followed by a street or organisation word (``Rajiv Gandhi Road``, ``Indira Gandhi Airport``)
are place names and are left alone.
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator, List, NamedTuple, Optional, Set, Tuple

from .detectors import Detector, Span
from .wordlists import (
    ADDRESS_SUFFIXES,
    CITIES,
    FIRST_NAMES,
    HONORIFICS,
    NOT_NAME,
    ORG_PLACE_WORDS,
    STATES,
    SURNAMES,
)

_PLACE_AFTER = ADDRESS_SUFFIXES | ORG_PLACE_WORDS
_STOP = NOT_NAME | ADDRESS_SUFFIXES | CITIES | STATES

# A word: letters, optional hyphenated or O'/D'-style parts, optional trailing dot.
_TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Z][a-z]+|-[A-Za-z]+)*(?:\.|(?![/\w]))")  # "S/o" is not a word
_SEP = re.compile(r"[ \t]{1,3}")
_NEXT_WORD = re.compile(r"[ \t]+([A-Za-z]+)")

# All-caps forms are accepted only where they cannot be an acronym ("MS Word", "GEN AI").
_UPPER_OK = ("mr", "mrs", "dr", "shri", "shree", "sri", "smt", "kumari", "prof", "sushri")
_HONORIFIC_RX = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(sorted({h.capitalize() for h in HONORIFICS} | {h.upper() for h in _UPPER_OK}, key=len, reverse=True))
    + r")\.?[ \t]+"
)
_RELATION_RX = re.compile(
    r"(?<![A-Za-z])(?:[SDWC][ \t]*/[ \t]*[Oo]|[sdwc][ \t]*/[ \t]*o"
    r"|(?:son|daughter|wife|husband|care)[ \t]+of)(?![A-Za-z])\.?[ \t:,\-]*",
)
_NAME_LABEL_PREFIX = (
    r"full|first|last|sur|given|middle|father'?s?|mother'?s?|husband'?s?|wife'?s?|spouse'?s?"
    r"|guardian'?s?|parent'?s?|patient'?s?|customer'?s?|client'?s?|applicant'?s?|candidate'?s?"
    r"|employee'?s?|student'?s?|nominee'?s?|(?:account[ \t]+)?holder'?s?|beneficiary'?s?|contact"
    r"|your|my|his|her|caller'?s?|sender'?s?|recipient'?s?|consignee'?s?"
)
_STRONG_RX = re.compile(
    r"(?<![A-Za-z])(?:my[ \t]+name[ \t]+is|my[ \t]+name's|name[ \t]+is|i[ \t]+am[ \t]+called"
    r"|myself|mera[ \t]+naam(?:[ \t]+hai)?|naam[ \t]+hai|i[ \t]+go[ \t]+by)[ \t:,\-]+"
    r"|(?:(?<![A-Za-z])(?:" + _NAME_LABEL_PREFIX + r")[ \t]*name|(?:^|(?<=[\n\r,;(|]))[ \t]*name)"
    r"[ \t]*(?::|-|–|=)[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_WEAK_RX = re.compile(
    r"(?<![A-Za-z])(?:i[ \t]*am|i'm|i’m|im|i[ \t]+m|this[ \t]+is|call[ \t]+me|it's|it’s"
    r"|here[ \t]+is|here's|regards|thanks)"
    r"[ \t,]+",
    re.IGNORECASE,
)
_POSTFIX = frozenset({"ji", "sir", "madam", "garu", "here", "speaking", "sahab", "saheb", "bhai"})


class _Tok(NamedTuple):
    start: int
    end: int
    kind: str  # "title" | "caps" | "lower" | "initial"
    low: str


class PersonDetector(Detector):
    """Finds person names with cue words and name lists (label ``PERSON``).

    Extend the lists for your users with :meth:`add_names` (or ``redactllm.add_names()``)."""

    name = "person"

    def __init__(
        self,
        label: str = "PERSON",
        first_names: Optional[Iterable[str]] = None,
        surnames: Optional[Iterable[str]] = None,
    ):
        self.label = label
        self.first_names: Set[str] = set(FIRST_NAMES if first_names is None else (n.lower() for n in first_names))
        self.surnames: Set[str] = set(SURNAMES if surnames is None else (n.lower() for n in surnames))

    def add_names(self, first_names: Iterable[str] = (), surnames: Iterable[str] = ()) -> None:
        self.first_names.update(n.strip().lower() for n in first_names if n and n.strip())
        self.surnames.update(n.strip().lower() for n in surnames if n and n.strip())

    def _listed(self, low: str) -> bool:
        return low in self.first_names or low in self.surnames

    # ------------------------------------------------------------------ runs of name words

    def _run(self, text: str, pos: int, *, caps: bool, lower: bool) -> Tuple[List[_Tok], Optional[str]]:
        """Collect up to 5 name words starting at ``pos``. Returns the words and the next word."""
        toks: List[_Tok] = []
        i = pos
        while len(toks) < 5:
            m = _TOKEN.match(text, i)
            if m is None:
                break
            raw = m.group()
            word = raw.rstrip(".")
            low = word.lower()
            dotted = raw.endswith(".")
            if len(word) == 1 and word.isupper():
                kind = "initial"
            elif low in _STOP:
                return self._trim(toks), low
            elif word[0].isupper() and not word.isupper():
                kind = "title"
            elif word.isupper() and (caps or self._listed(low)):
                kind = "caps"
            elif word.islower() and lower and self._listed(low):
                kind = "lower"
            else:
                break
            end = m.end() if kind == "initial" else m.start() + len(word)
            toks.append(_Tok(m.start(), end, kind, low))
            i = m.end()
            if dotted and kind != "initial":
                break  # end of sentence (or an abbreviation): the name stops here
            sep = _SEP.match(text, i)
            if sep is None:
                if dotted and i < len(text) and text[i].isalpha():
                    continue  # "K.S.Ramesh"
                break
            i = sep.end()
        toks = self._trim(toks)
        nxt = None
        if toks:
            n = _NEXT_WORD.match(text, toks[-1].end)
            nxt = n.group(1).lower() if n else None
        return toks, nxt

    @staticmethod
    def _trim(toks: List[_Tok]) -> List[_Tok]:
        while toks and toks[-1].kind == "initial" and len(toks) > 1 and toks[-2].kind == "initial":
            toks = toks[:-1]
        return toks if any(t.kind != "initial" for t in toks) else []

    def _span(self, toks: List[_Tok], score: float) -> Span:
        return Span(toks[0].start, toks[-1].end, self.label, score, self.name)

    # ------------------------------------------------------------------ detection

    def detect(self, text: str) -> Iterator[Span]:
        # 1. names after a cue
        for rx, score, strong in (
            (_HONORIFIC_RX, 0.85, True),
            (_RELATION_RX, 0.85, True),
            (_STRONG_RX, 0.85, True),
            (_WEAK_RX, 0.75, False),
        ):
            for m in rx.finditer(text):
                toks, nxt = self._run(text, m.end(), caps=strong, lower=True)
                if not toks or (nxt in _PLACE_AFTER):
                    continue
                if not strong and not any(self._listed(t.low) for t in toks):
                    continue
                if rx is _HONORIFIC_RX and all(t.kind == "lower" for t in toks):
                    continue
                yield self._span(toks, score)
                if rx is _RELATION_RX:
                    yield from self._name_before(text, m.start())

        # 2. capitalised runs that contain listed names
        i, n = 0, len(text)
        while i < n:
            m = _TOKEN.search(text, i)
            if m is None:
                break
            start = m.start()
            if start > 0 and (text[start - 1].isalnum() or text[start - 1] in "@._-/'’"):
                i = m.end()
                continue
            toks, nxt = self._run(text, start, caps=False, lower=False)
            if not toks:
                i = m.end()
                continue
            i = toks[-1].end
            if nxt in _PLACE_AFTER:
                continue
            words = [t for t in toks if t.kind != "initial"]
            # a listed given name comes first ("Priya Venkataraman"), a surname last ("Anitha Sharma");
            # "Bhagavad Gita" or "Lord Krishna" are neither
            has_first = any(t.low in self.first_names for t in words[:-1])
            ends_surname = words[-1].low in self.surnames
            if len(words) >= 2 and (has_first or ends_surname):
                yield self._span(toks, 0.8)
            elif len(words) == 1 and self._listed(words[0].low):
                if len(toks) > 1:  # initials with a listed name: "R. Ravi", "K.S. Ramesh"
                    yield self._span(toks, 0.8)
                elif nxt in _POSTFIX:
                    yield self._span(toks, 0.75)

    def _name_before(self, text: str, end: int) -> Iterator[Span]:
        """The name just before ``S/o``: ``Ravi Kumar S/o ...``."""
        head = text[max(0, end - 80) : end]
        m = re.search(r"((?:[A-Za-z]+\.?[ \t]+){1,5})[ \t,]*$", head)
        if not m:
            return
        words = list(re.finditer(r"[A-Za-z]+\.?", m.group(1)))
        base = max(0, end - 80) + m.start(1)
        # keep the trailing words that look like a name
        keep: List[re.Match] = []
        for w in reversed(words):
            word = w.group().rstrip(".")
            if word.lower() in _STOP or not (word[0].isupper() or self._listed(word.lower())):
                break
            keep.insert(0, w)
        if keep and any(len(w.group().rstrip(".")) > 1 for w in keep):
            last = keep[-1]
            stop = last.end() if len(last.group().rstrip(".")) == 1 else last.start() + len(last.group().rstrip("."))
            yield Span(base + keep[0].start(), base + stop, self.label, 0.85, self.name)
