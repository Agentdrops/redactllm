"""Checksum and structure validators. Pure functions, no dependencies."""

from __future__ import annotations

import ipaddress

# ---------------------------------------------------------------- Luhn (payment cards)


def luhn_ok(digits: str) -> bool:
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# ---------------------------------------------------------------- Verhoeff (Aadhaar)

_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_ok(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(digits: str) -> str:
    """Return the check digit to append (used to build valid test numbers)."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def aadhaar_ok(digits: str) -> bool:
    """12 digits, first digit 2-9, Verhoeff checksum, not a palindrome/repeated pattern."""
    return (
        len(digits) == 12
        and digits.isdigit()
        and digits[0] not in "01"
        and digits != digits[::-1]
        and verhoeff_ok(digits)
    )


# ---------------------------------------------------------------- IBAN (mod 97)


def iban_ok(value: str) -> bool:
    s = value.replace(" ", "").upper()
    if not 15 <= len(s) <= 34 or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    rearranged = s[4:] + s[:4]
    try:
        num = "".join(str(int(ch, 36)) for ch in rearranged)
    except ValueError:
        return False
    return int(num) % 97 == 1


# ---------------------------------------------------------------- PAN / GSTIN (India)

# 4th character = holder type: Person, Company, HUF, Firm, AOP, Trust, BOI, Local authority,
# Artificial juridical person, Government.
PAN_HOLDER_TYPES = set("PCHFATBLJG")


def pan_ok(value: str) -> bool:
    v = value.upper()
    return len(v) == 10 and v[:5].isalpha() and v[5:9].isdigit() and v[9].isalpha() and v[3] in PAN_HOLDER_TYPES


_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_check_char(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        val = _GST_CHARS.index(ch)
        prod = val * (2 if i % 2 else 1)
        total += prod // 36 + prod % 36
    return _GST_CHARS[(36 - total % 36) % 36]


def gstin_ok(value: str) -> bool:
    v = value.upper()
    if len(v) != 15 or not v[:2].isdigit() or not 1 <= int(v[:2]) <= 38:
        return False
    if not pan_ok(v[2:12]) or v[13] != "Z":
        return False
    if any(ch not in _GST_CHARS for ch in v):
        return False
    return gstin_check_char(v[:14]) == v[14]


# ---------------------------------------------------------------- IP addresses


def ip_ok(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return False
    # loopback / unspecified addresses are not personal data
    return not (ip.is_loopback or ip.is_unspecified)
