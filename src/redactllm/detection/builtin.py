"""The built-in rule set: regex + validation + context words. No models, no network."""

from __future__ import annotations

import re
from typing import Callable, List

from ..core.normalize import digits_only
from . import validators as v
from .addresses import AddressDetector
from .base import Detector, PatternDetector
from .names import PersonDetector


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
