"""Partial restore: put values back with some characters hidden, e.g. ``******2345``.

A *rule* is any function that takes the original value and returns what to show. Rules are chosen
per label, so a phone number can show its last 4 digits while a name comes back in full::

    redactllm.restore_partial("We'll call <PHONE_1>")             # "We'll call ******2345"
    redactllm.restore_partial(text, rules={"PHONE": keep_last(2), "PERSON": hide()})

Separators (spaces, dashes, dots, ``+``, ``@``) are kept, so the value keeps its shape.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional, Union

from .exceptions import ConfigError

Rule = Callable[[str], str]


def _star(value: str, keep: Callable[[int, int], bool], char: str) -> str:
    """Replace letters and digits with ``char`` unless ``keep(index, total)`` is true."""
    total = sum(1 for c in value if c.isalnum())
    out, i = [], 0
    for c in value:
        if c.isalnum():
            out.append(c if keep(i, total) else char)
            i += 1
        else:
            out.append(c)
    return "".join(out)


def keep_last(n: int = 4, char: str = "*") -> Rule:
    """Show the last ``n`` letters/digits: ``98450 12345`` -> ``***** *2345``."""
    return lambda v: _star(v, lambda i, total: i >= total - n, char)


def keep_first(n: int = 4, char: str = "*") -> Rule:
    """Show the first ``n`` letters/digits: ``sk-proj-abc123`` -> ``sk-pr**-******``."""
    return lambda v: _star(v, lambda i, total: i < n, char)


def email(char: str = "*") -> Rule:
    """Show the first letter of the user part and the whole domain: ``r*******@example.com``.
    Works for UPI IDs too: ``r***@okhdfcbank``."""

    def rule(v: str) -> str:
        user, at, domain = v.rpartition("@")
        if not at:
            return keep_last(4, char)(v)
        return _star(user, lambda i, total: i == 0, char) + at + domain

    return rule


def hide(char: str = "*") -> Rule:
    """Hide every letter and digit."""
    return lambda v: _star(v, lambda i, total: False, char)


def show(value: str) -> str:
    """Show the value in full (the same as :func:`redactllm.restore`)."""
    return value


def default_rules(char: str = "*") -> Dict[str, Rule]:
    """The built-in rule per label. Labels not listed here (``PERSON``, ``ADDRESS``, your own
    labels) are shown in full."""
    last4 = keep_last(4, char)
    return {
        "PHONE": last4,
        "AADHAAR": last4,
        "CREDIT_CARD": last4,
        "IBAN": last4,
        "PAN": last4,
        "GSTIN": last4,
        "VOTER_ID": last4,
        "PASSPORT": keep_last(3, char),
        "IFSC": keep_first(4, char),  # the bank code
        "EMAIL": email(char),
        "UPI_ID": email(char),
        "API_KEY": keep_first(4, char),
        "IP_ADDRESS": keep_first(3, char),
    }


RuleSpec = Union[Rule, int, str, None]


def resolve(rules: Optional[Mapping[str, RuleSpec]] = None, char: str = "*") -> Callable[[str, str], str]:
    """Build a ``render(label, value)`` function from the defaults plus ``rules``.

    A rule may be a function, an int (shorthand for ``keep_last(n)``), ``"show"`` or ``"hide"``."""
    table: Dict[str, Rule] = default_rules(char)
    for label, spec in (rules or {}).items():
        label = label.upper()
        if callable(spec):
            table[label] = spec
        elif isinstance(spec, bool):
            raise ConfigError(f"invalid rule for {label}: {spec!r}")
        elif isinstance(spec, int):
            table[label] = keep_last(spec, char)
        elif spec == "show" or spec is None:
            table[label] = show
        elif spec == "hide":
            table[label] = hide(char)
        else:
            raise ConfigError(f"invalid rule for {label}: {spec!r}; use a function, an int, 'show' or 'hide'")

    def render(label: str, value: str) -> str:
        return table.get(label, show)(value)

    return render
