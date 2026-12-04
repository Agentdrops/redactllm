"""Text normalization that keeps character offsets stable.

Every Unicode decimal digit (Devanagari ०-९, Bengali ০-৯, Tamil, Gujarati, Odia, Arabic-Indic,
full-width, ...) is mapped to its ASCII digit. Each digit is a single code point on both sides, so
offsets found in the normalized text are valid in the original text.
"""

from __future__ import annotations

import unicodedata

_TABLE: dict = {}
for cp in range(0x80, 0x1FC00):  # every Unicode decimal-digit block lives in this range
    ch = chr(cp)
    if ch.isdigit() and not ("0" <= ch <= "9"):
        try:
            _TABLE[cp] = str(unicodedata.decimal(ch))
        except (TypeError, ValueError):
            continue
# NO-BREAK SPACE and friends behave like plain spaces inside numbers
for cp in (0x00A0, 0x2007, 0x202F):
    _TABLE[cp] = " "


def normalize(text: str) -> str:
    """Same length as ``text``; non-ASCII digits become ASCII digits."""
    return text.translate(_TABLE)


def digits_only(text: str) -> str:
    return "".join(ch for ch in normalize(text) if ch.isdigit())
