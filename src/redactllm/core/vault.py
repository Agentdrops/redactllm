"""Placeholder vault, restore, and streaming restore.

The vault maps placeholders such as ``<PHONE_1>`` to the original values. It lives in memory, in
your process, and is never sent anywhere.
"""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from typing import Callable, Dict, Optional, Tuple

from .normalize import digits_only, normalize

# render(label, original) -> text to show; used for partial restore ("******2345")
Render = Callable[[str, str], str]

# Tolerates small changes a model may make: "<PHONE_1>", "<phone_1>", "<PHONE 1>", "< PHONE_1 >".
PLACEHOLDER_RE = re.compile(r"<\s*([A-Za-z][A-Za-z0-9_]*?)[_ ](\d+)\s*>")
_MAX_PLACEHOLDER = 48  # longest partial placeholder we hold back while streaming


def canonical(label: str, value: str) -> str:
    """Key used to give the same value the same placeholder (any spacing, case, digit script).
    Restore returns the first spelling seen for a key."""
    v = normalize(value)
    d = digits_only(v)
    if d and len(d) >= 0.7 * len(re.sub(r"\W", "", v) or "x"):
        if (
            label == "PHONE"
            and len(d) > 10
            and (d.startswith("91") or d.startswith("0"))
            and d[-10] in "6789"
            and len(d) <= 12
        ):
            d = d[-10:]  # +91 98450 12345 == 098450 12345 == 98450-12345
        return f"{label}:{d}"
    return f"{label}:{' '.join(v.split()).casefold()}"


class Vault:
    """Thread-safe placeholder store with a size cap (oldest entries are evicted first)."""

    def __init__(self, max_entries: int = 50_000):
        self.max_entries = max_entries
        self._by_key: Dict[str, str] = {}
        self._key_of: Dict[str, str] = {}
        self._values: OrderedDict[str, str] = OrderedDict()
        self._counters: Dict[str, int] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._values)

    def placeholder(self, label: str, value: str) -> str:
        key = canonical(label, value)
        with self._lock:
            ph = self._by_key.get(key)
            if ph is not None:
                self._values.move_to_end(ph)
                return ph
            n = self._counters.get(label, 0) + 1
            self._counters[label] = n
            ph = f"<{label}_{n}>"
            self._by_key[key] = ph
            self._key_of[ph] = key
            self._values[ph] = value
            while len(self._values) > self.max_entries:
                old_ph, _ = self._values.popitem(last=False)
                self._by_key.pop(self._key_of.pop(old_ph, ""), None)
            return ph

    def lookup(self, label: str, number: str) -> Optional[str]:
        return self._values.get(f"<{label.upper()}_{int(number)}>")

    def clear(self) -> None:
        with self._lock:
            self._by_key.clear()
            self._key_of.clear()
            self._values.clear()
            self._counters.clear()

    # ------------------------------------------------------------------ restore

    def _value(self, m: re.Match[str], render: Optional[Render]) -> Optional[str]:
        original = self.lookup(m.group(1), m.group(2))
        if original is None or render is None:
            return original
        return render(m.group(1).upper(), original)

    def restore(self, text: str, render: Optional[Render] = None) -> str:
        """Replace every known placeholder in ``text`` with its original value, or with
        ``render(label, original)`` when given. Unknown placeholders are left untouched."""
        if "<" not in text:
            return text

        def sub(m: re.Match[str]) -> str:
            original = self._value(m, render)
            return original if original is not None else m.group(0)

        return PLACEHOLDER_RE.sub(sub, text)

    def restore_json_text(self, text: str, render: Optional[Render] = None) -> str:
        """Like :meth:`restore`, for text that is itself JSON (tool-call arguments): restored
        values are JSON-escaped so the surrounding JSON stays valid."""
        if "<" not in text:
            return text

        def sub(m: re.Match[str]) -> str:
            original = self._value(m, render)
            return json.dumps(original, ensure_ascii=False)[1:-1] if original is not None else m.group(0)

        return PLACEHOLDER_RE.sub(sub, text)


_PARTIAL_RE = re.compile(r"<\s*[A-Za-z0-9_ ]*$")


class StreamRestorer:
    """Restores placeholders in streamed text, even when a placeholder is split across chunks.

    ``feed()`` returns the text that is safe to emit now; a possible partial placeholder at the end
    (at most a few dozen characters) is held back until the next chunk or ``flush()``.
    """

    def __init__(self, vault: Vault, json_text: bool = False, render: Optional[Render] = None):
        self.vault = vault
        self._fn = vault.restore_json_text if json_text else vault.restore
        self._render = render
        self._pending = ""

    @property
    def pending(self) -> str:
        return self._pending

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        text = self._pending + chunk
        self._pending = ""
        m = _PARTIAL_RE.search(text)
        if m and len(text) - m.start() <= _MAX_PLACEHOLDER:
            text, self._pending = text[: m.start()], text[m.start() :]
        return self._fn(text, self._render)

    def flush(self) -> str:
        text, self._pending = self._pending, ""
        return self._fn(text, self._render)


def split_key(placeholder: str) -> Tuple[str, int]:
    m = PLACEHOLDER_RE.fullmatch(placeholder)
    if not m:
        raise ValueError(f"not a placeholder: {placeholder!r}")
    return m.group(1).upper(), int(m.group(2))
