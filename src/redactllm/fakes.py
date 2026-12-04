"""Realistic fake values for the ``"fake"`` policy.

Some models handle ``<PHONE_1>`` worse than natural text. With the ``fake`` policy, a value is
replaced by a made-up value of the same kind and shape instead: ``98450 12345`` becomes, say,
``87316 40925``, and ``Ravi Kumar`` becomes ``Arjun Mehta``. The vault remembers the pair, so the
real value is put back wherever the fake appears in the answer.

Fakes keep the original's layout (spaces, dashes, ``+91``) and pass the same checks the detectors
use (Luhn for cards, Verhoeff for Aadhaar, the GSTIN and IBAN check characters), so the model treats
them as real. Emails use the reserved ``example.com`` domain and IP addresses the documentation
ranges (``203.0.113.0/24``...). Other fakes are random and could, by chance, match a real
person's number, but never the values in your request.

A faker is a function ``(value, rng) -> str``; ``rng`` is a :class:`random.Random`. Labels with no
faker (``ADDRESS``, your own labels) keep using placeholders unless you register one with
``redactllm.set_faker()``.
"""

from __future__ import annotations

import random
import re
import string
from typing import Callable, Dict, Optional

from .detection.validators import gstin_check_char, verhoeff_check_digit

Faker = Callable[[str, random.Random], str]

# Fake names: common across India, and distinct from each other so a first name or surname alone
# still points back to one person.
FIRST_NAMES = (
    "Arjun Kavya Rohan Meera Vikram Ananya Siddharth Ishita Karthik Nandini Aditya Pooja Varun Shruti "
    "Nikhil Divya Rahul Sneha Manish Lavanya Harsh Tanvi Sameer Ritika Pranav Aishwarya Kunal Neha "
    "Gaurav Swati Akash Priyanka Vivek Anjali Tarun Bhavana Deepak Sakshi Abhinav Keerthi"
).split()
SURNAMES = (
    "Mehta Iyer Reddy Nair Kapoor Menon Joshi Kulkarni Banerjee Rao Chopra Pillai Desai Bhatt Saxena "
    "Malhotra Shetty Mukherjee Agarwal Hegde Chauhan Bose Kamath Trivedi Arora Naidu Ghosh Sinha Pandey "
    "Thakur Dutta Gill Rathore Bhatia Venkatesh Sethi Kohli Patil Mishra Sharma"
).split()

_API_PREFIX = re.compile(
    r"^(?:sk-ant-(?:[a-z]+\d*-)?|sk-(?:proj-|svcacct-)?|AKIA|gh[pousr]_|github_pat_|xox[abprs]-|AIza|hf_)"
)


# --------------------------------------------------------------------------- helpers


def _fill_digits(value: str, digits: str) -> str:
    """Write ``digits`` over the digits of ``value``, keeping every other character in place."""
    it = iter(digits)
    return "".join(next(it) if c.isdigit() else c for c in value)


def _same_shape(value: str, rng: random.Random) -> str:
    """Random letters for letters (same case) and digits for digits; everything else kept."""
    out = []
    for c in value:
        if c.isdigit():
            out.append(rng.choice(string.digits))
        elif c.isupper():
            out.append(rng.choice(string.ascii_uppercase))
        elif c.islower():
            out.append(rng.choice(string.ascii_lowercase))
        else:
            out.append(c)
    return "".join(out)


def _match_case(original: str, fake: str) -> str:
    letters = [c for c in original if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) > 1:
        return fake.upper()
    if letters and all(c.islower() for c in letters):
        return fake.lower()
    return fake


def _luhn_digit(body: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(body)):
        d = int(ch)
        if i % 2 == 0:  # these positions are doubled once the check digit is appended
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def _rand_digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _fake_pan_core(rng: random.Random, holder: str) -> str:
    letters = string.ascii_uppercase
    return (
        "".join(rng.choice(letters) for _ in range(3))
        + holder.upper()
        + rng.choice(letters)
        + _rand_digits(rng, 4)
        + rng.choice(letters)
    )


# --------------------------------------------------------------------------- fakers


def fake_person(value: str, rng: random.Random) -> str:
    """A different, common Indian name with the same number of words: ``Arjun Mehta``."""
    n = max(1, len(value.split()))
    first = rng.choice(FIRST_NAMES)
    if n == 1:
        name = first
    else:
        middle = [rng.choice([x for x in FIRST_NAMES if x != first]) for _ in range(n - 2)]
        name = " ".join([first, *middle, rng.choice(SURNAMES)])
    return _match_case(value, name)


def fake_phone(value: str, rng: random.Random) -> str:
    """Same layout and country code; an Indian number still starts with 6-9."""
    digits = re.sub(r"\D", "", value)
    keep = 0
    stripped = value.lstrip()
    if stripped.startswith("+"):
        m = re.match(r"\+\s*(\d{1,3})", stripped)
        keep = len(m.group(1)) if m else 0
    elif digits.startswith("0091"):
        keep = 4
    elif digits.startswith("0") and len(digits) == 11:
        keep = 1
    prefix = digits[:keep]
    rest = len(digits) - keep
    indian = prefix in ("", "0", "91", "0091") and rest == 10
    body = (rng.choice("6789") + _rand_digits(rng, rest - 1)) if indian else _rand_digits(rng, rest)
    return _fill_digits(value, prefix + body)


def fake_aadhaar(value: str, rng: random.Random) -> str:
    body = rng.choice("23456789") + _rand_digits(rng, 10)
    return _fill_digits(value, body + verhoeff_check_digit(body))


def fake_card(value: str, rng: random.Random) -> str:
    """Same network digit and length, valid Luhn check digit."""
    digits = re.sub(r"\D", "", value)
    body = digits[0] + _rand_digits(rng, len(digits) - 2)
    return _fill_digits(value, body + _luhn_digit(body))


def fake_iban(value: str, rng: random.Random) -> str:
    """Same country and layout, valid mod-97 check digits."""
    compact = re.sub(r"\s", "", value).upper()
    country, bban = compact[:2], _same_shape(compact[4:], rng).upper()
    numeric = "".join(str(int(c, 36)) for c in bban + country + "00")
    check = f"{98 - int(numeric) % 97:02d}"
    fake = iter(country + check + bban)
    return "".join(next(fake) if not c.isspace() else c for c in value)


def fake_pan(value: str, rng: random.Random) -> str:
    """Same holder type (4th letter: P person, C company...)."""
    return _match_case(value, _fake_pan_core(rng, value[3]))


def fake_gstin(value: str, rng: random.Random) -> str:
    """Same state code and entity number, a fake PAN inside, valid check character."""
    v = value.upper()
    first14 = v[:2] + _fake_pan_core(rng, v[5]) + v[12] + "Z"
    return first14 + gstin_check_char(first14)


def fake_ifsc(value: str, rng: random.Random) -> str:
    """Same bank, another branch: ``HDFC0004821``."""
    return value[:4].upper() + "0" + _rand_digits(rng, 6)


def fake_email(value: str, rng: random.Random) -> str:
    """``arjun.mehta@example.com``; the reserved example domains never deliver mail."""
    first, last = rng.choice(FIRST_NAMES).lower(), rng.choice(SURNAMES).lower()
    sep = rng.choice((".", "", "_"))
    tld = "in" if value.lower().endswith(".in") else "com"
    return f"{first}{sep}{last}{rng.randint(1, 99) if rng.random() < 0.4 else ''}@example.{tld}"


def fake_upi(value: str, rng: random.Random) -> str:
    """Same UPI handle (the bank), a fake name or mobile number before it."""
    user, _, handle = value.rpartition("@")
    if user.isdigit() and len(user) == 10:
        user = rng.choice("6789") + _rand_digits(rng, 9)
    else:
        user = f"{rng.choice(FIRST_NAMES).lower()}.{rng.choice(SURNAMES).lower()}"
    return f"{user}@{handle}"


def fake_ip(value: str, rng: random.Random) -> str:
    """An address from the ranges reserved for documentation (RFC 5737 / RFC 3849)."""
    if ":" in value:
        return f"2001:db8::{rng.randint(1, 0xFFFF):x}"
    net = rng.choice(("192.0.2", "198.51.100", "203.0.113"))
    return f"{net}.{rng.randint(1, 254)}"


def fake_api_key(value: str, rng: random.Random) -> str:
    """Same provider prefix and length (``sk-proj-...``), random characters after it."""
    m = _API_PREFIX.match(value)
    keep = m.end() if m else 0
    return value[:keep] + _same_shape(value[keep:], rng)


def fake_passport(value: str, rng: random.Random) -> str:
    letter = rng.choice("ABCDEFGHJKLMNPRSTUVWY")
    return _match_case(value, letter + rng.choice("123456789") + _rand_digits(rng, 5) + rng.choice("123456789"))


def fake_voter_id(value: str, rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(3)) + _rand_digits(rng, 7)


BUILTIN_FAKERS: Dict[str, Faker] = {
    "PERSON": fake_person,
    "PHONE": fake_phone,
    "AADHAAR": fake_aadhaar,
    "CREDIT_CARD": fake_card,
    "IBAN": fake_iban,
    "PAN": fake_pan,
    "GSTIN": fake_gstin,
    "IFSC": fake_ifsc,
    "EMAIL": fake_email,
    "UPI_ID": fake_upi,
    "IP_ADDRESS": fake_ip,
    "API_KEY": fake_api_key,
    "PASSPORT": fake_passport,
    "VOTER_ID": fake_voter_id,
}


def same_shape(value: str, rng: random.Random) -> str:
    """A ready-made faker for your own ID formats: digits become random digits and letters random
    letters, everything else stays (``EMP-004211`` -> ``QZT-739104``)."""
    return _same_shape(value, rng)


def faker_for(label: str, custom: Optional[Dict[str, Faker]] = None) -> Optional[Faker]:
    if custom and label in custom:
        return custom[label]
    return BUILTIN_FAKERS.get(label)
