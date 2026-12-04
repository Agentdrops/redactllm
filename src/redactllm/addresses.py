"""Rule-based postal-address detection for Indian addresses. No models, no gazetteer lookups.

An address is a run of *address parts* that sit next to each other, separated only by commas,
spaces, hyphens or a few plain words (``Prestige Shantiniketan``). Each part has a weight:

=====================================================  ======
part                                                   weight
=====================================================  ======
flat / house / plot / door number (``Flat 302``)       3
bare house number before a word (``12, MG Road``)      2
``#12``, ``No. 12``                                    2
6-digit PIN code                                       2
street, area or building (``MG Road``, ``Indira Nagar``,
``Sector 21``, ``4th Cross``, ``Sai Residency``)       1
landmark (``near Shiv Mandir``, ``opp. SBI``)          1
city, state, ``India``                                 1
=====================================================  ======

A run of two or more parts weighing 4 or more is an ``ADDRESS``. A cue just before it (``address:``,
``R/o``, ``I live at``, ``deliver to``) adds 2, and then one part weighing 2 or more is enough. So
``Flat 302, Sai Residency`` and ``12, MG Road, Pune 411001`` are addresses, while ``MG Road,
Bengaluru`` or ``Mumbai 400001`` (a street or a city, not someone's home) are not.
"""

from __future__ import annotations

import re
from typing import Iterator, List, NamedTuple, Optional

from .detectors import Detector, Span
from .wordlists import ADDRESS_GLUED_SUFFIXES, ADDRESS_SUFFIXES, ADDRESS_UNITS, CITIES, FUNCTION_WORDS, STATES


class _Part(NamedTuple):
    start: int
    end: int
    weight: int


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


_NUM = r"[A-Za-z]?\d{1,5}(?:[A-Za-z](?![A-Za-z]))?(?:[ \t]*[-/][ \t]*[A-Za-z]?\d{1,5}(?:[A-Za-z](?![A-Za-z]))?){0,3}"
_NO_DIGIT_BEFORE = r"(?<![\w/#.\-])(?<!\d[ \-])"

_UNIT_RX = re.compile(
    rf"(?<![A-Za-z])(?:{'|'.join(ADDRESS_UNITS)})\.?[ \t]*[:#\-]?[ \t]*(?:no\.?[ \t]*)?#?[ \t]*{_NUM}(?!\d)",
    re.IGNORECASE,
)
_HASH_NO_RX = re.compile(rf"(?:#[ \t]?|(?<![A-Za-z])No\.?[ \t]?){_NUM}(?!\d)", re.IGNORECASE)
_HOUSE_RX = re.compile(_NO_DIGIT_BEFORE + _NUM + r"(?!\d)(?=(?:[ \t]*,[ \t]*|[ \t]+)[A-Za-z])")
_PREV_WORD = re.compile(r"([A-Za-z]+)[ \t]*$")
_PIN_RX = re.compile(r"(?<![\w\-])[1-9]\d{2}[ \t]?\d{3}(?![\w\-])")
_SUFFIX_RX = re.compile(
    rf"(?<![A-Za-z0-9])(?:{_alt(ADDRESS_SUFFIXES)})(?![A-Za-z])\.?"
    r"((?:[ \t]*-?[ \t]*(?:\d{1,4}[A-Za-z]?|[IVX]{1,4}|[A-Z])(?![\w]))?)",
    re.IGNORECASE,
)
# Everyday English words that are street words only when capitalised, numbered or after an
# ordinal: "4th Main", "Sector 21", "Cross Road" - but not "the main issue" or "phase two".
_AMBIGUOUS = frozenset(
    "main cross path circle division complex tower estate plaza extension ext block stage phase pocket ward "
    "sector floor st ave avenue highway bypass apartment villa mansion residence estates towers".split()
)
_ORDINAL_BEFORE = re.compile(r"\d{1,3}(?:st|nd|rd|th)[ \t]+$", re.IGNORECASE)

_GLUED_RX = re.compile(rf"(?<![A-Za-z])[A-Za-z]{{2,}}(?:{_alt(ADDRESS_GLUED_SUFFIXES)})(?![A-Za-z])", re.IGNORECASE)
_LANDMARK_RX = re.compile(
    r"(?<![A-Za-z])(?:near(?:by)?|nr\.|opp\.?|opposite(?:[ \t]+to)?|behind|beside|next[ \t]+to|adjacent[ \t]+to"
    r"|in[ \t]+front[ \t]+of)[ \t]+",
    re.IGNORECASE,
)
_REGION_RX = re.compile(
    r"(?<![A-Za-z])(?:(?:andhra|arunachal|madhya|uttar|himachal)[ \t]+pradesh|tamil[ \t]*nadu|west[ \t]+bengal"
    r"|jammu[ \t]+(?:and|&)[ \t]+kashmir|new[ \t]+delhi|navi[ \t]+mumbai|india|"
    + _alt(CITIES | STATES)
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)
_CUE_RX = re.compile(
    r"(?<![A-Za-z])(?:(?:permanent|present|current|residential|home|office|postal|correspondence|shipping"
    r"|delivery|billing|communication)[ \t]+)?(?:address|addr\.?)(?:[ \t]+is)?[ \t]*[:\-–]?"
    r"|(?<![A-Za-z])(?:r[ \t]*/[ \t]*o|resident[ \t]+of|residing[ \t]+at|reside[ \t]+at|resides[ \t]+at"
    r"|liv(?:e|es|ing)[ \t]+(?:at|in)|stay(?:s|ing)?[ \t]+at|deliver(?:ed)?[ \t]+(?:it[ \t]+)?to"
    r"|ship(?:ped)?[ \t]+(?:it[ \t]+)?to|send[ \t]+it[ \t]+to|courier[ \t]+(?:it[ \t]+)?to)(?![A-Za-z])[ \t:,\-]*",
    re.IGNORECASE,
)

# A word that may sit between two parts ("Prestige Shantiniketan", "PIN", "Dist.")
_WORD = re.compile(r"[A-Za-z][A-Za-z'&.]*")
_GAP_PUNCT = re.compile(r"[ \t,\-:/()]*(?:\n[ \t]*)?[ \t,\-:/()]*")
_WALK_BACK = re.compile(r"(?:(?<![A-Za-z])([A-Za-z][A-Za-z'.]*|\d{1,4}(?:st|nd|rd|th)?)[ \t]+)$")


def _gap_ok(gap: str, max_words: int = 4) -> bool:
    """True when ``gap`` holds only separators and at most ``max_words`` plain words."""
    if len(gap) > 80 or "\n\n" in gap or re.search(r"[A-Za-z]{4,}\.\s", gap):
        return False
    i, words = 0, 0
    while True:
        i = _GAP_PUNCT.match(gap, i).end()
        if i >= len(gap):
            return True
        m = _WORD.match(gap, i)
        if m is None:
            return False
        if m.group().rstrip(".").lower() in FUNCTION_WORDS:
            return False
        words += 1
        if words > max_words:
            return False
        i = m.end()


class AddressDetector(Detector):
    """Finds Indian postal addresses from their structure (label ``ADDRESS``)."""

    name = "address"

    def __init__(self, label: str = "ADDRESS", threshold: int = 4):
        self.label = label
        self.threshold = threshold

    # ------------------------------------------------------------------ parts

    def _parts(self, text: str) -> List[_Part]:
        parts: List[_Part] = []
        for rx, w in ((_UNIT_RX, 3), (_HASH_NO_RX, 2), (_PIN_RX, 2), (_REGION_RX, 1), (_GLUED_RX, 1)):
            parts.extend(_Part(m.start(), m.end(), w) for m in rx.finditer(text))
        for m in _HOUSE_RX.finditer(text):
            # "12, MG Road" or "live at 3 Gandhi Street", not "server 3" or "Phase 2 warehouse"
            prev = _PREV_WORD.search(text, max(0, m.start() - 40), m.start())
            if prev is None or prev.group(1).lower() in FUNCTION_WORDS:
                parts.append(_Part(m.start(), m.end(), 2))
        for m in _SUFFIX_RX.finditer(text):
            word = re.match(r"[A-Za-z]+", m.group()).group().lower()
            if (
                word in _AMBIGUOUS
                and not m.group()[0].isupper()
                and not m.group(1).strip()
                and not _ORDINAL_BEFORE.search(text, max(0, m.start() - 8), m.start())
            ):
                continue
            parts.append(_Part(self._walk_back(text, m.start()), m.end(), 1))
        for m in _LANDMARK_RX.finditer(text):
            end = self._words_after(text, m.end())
            if end is not None:
                parts.append(_Part(m.start(), end, 1))
        return self._merge(parts)

    @staticmethod
    def _walk_back(text: str, start: int) -> int:
        """Extend a street word back over up to 3 name words: ``Old Airport Road``, ``4th Cross``."""
        for _ in range(3):
            m = _WALK_BACK.search(text, max(0, start - 40), start)
            if m is None or m.end() != start or m.group(1).rstrip(".").lower() in FUNCTION_WORDS:
                break
            start = m.start(1)
        return start

    @staticmethod
    def _words_after(text: str, pos: int) -> Optional[int]:
        """End of up to 4 landmark words after ``near``/``opp.``; None if there are none."""
        end, i = None, pos
        for _ in range(4):
            m = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&]*").match(text, i)
            if m is None or m.group().lower() in FUNCTION_WORDS:
                break
            end = m.end()
            sep = re.compile(r"[ \t]+").match(text, end)
            if sep is None:
                break
            i = sep.end()
        return end

    @staticmethod
    def _merge(parts: List[_Part]) -> List[_Part]:
        parts.sort(key=lambda p: (p.start, -p.end))
        out: List[_Part] = []
        for p in parts:
            if out and p.start < out[-1].end:
                last = out[-1]
                out[-1] = _Part(last.start, max(last.end, p.end), max(last.weight, p.weight))
            else:
                out.append(p)
        return out

    # ------------------------------------------------------------------ detection

    def detect(self, text: str) -> Iterator[Span]:
        parts = self._parts(text)
        if not parts:
            return
        cues = [m for m in _CUE_RX.finditer(text)]
        groups: List[List[_Part]] = [[parts[0]]]
        for p in parts[1:]:
            if _gap_ok(text[groups[-1][-1].end : p.start]):
                groups[-1].append(p)
            else:
                groups.append([p])
        for g in groups:
            start, end = g[0].start, g[-1].end
            weight = sum(p.weight for p in g)
            cue_end = self._cue_before(text, cues, start)
            if cue_end is not None:
                weight += 2
            if weight < self.threshold or (len(g) < 2 and cue_end is None):
                continue
            if cue_end is not None:
                start = cue_end
            end = self._tail(text, end)
            yield Span(start, end, self.label, 0.85 if weight >= 5 else 0.8, self.name)

    @staticmethod
    def _cue_before(text: str, cues: list, start: int) -> Optional[int]:
        for m in reversed(cues):
            if m.end() <= start:
                if _gap_ok(text[m.end() : start]):
                    end = m.end()
                    while end < start and text[end] in " \t,:-":
                        end += 1
                    return end
                return None
        return None

    @staticmethod
    def _tail(text: str, end: int) -> int:
        """Take in trailing plain words that close the address: ``..., Flat 302, Prestige Lakeside.``"""
        m = re.compile(r"[ \t]*,[ \t]*((?:[A-Z][A-Za-z'&]*[ \t]*){1,4})(?=$|[\n;]|\.(?:\s|$))").match(text, end)
        if m and all(w.lower() not in FUNCTION_WORDS for w in m.group(1).split()):
            return m.end(1) - (len(m.group(1)) - len(m.group(1).rstrip()))
        return end
