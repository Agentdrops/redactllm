"""Placeholder vault, restore, and streaming restore.

The vault maps placeholders such as ``<PHONE_1·k3f9>``, and fake values such as ``Arjun Mehta``
(the ``fake`` policy), to the original values. It lives in memory, in your process, and is never
sent anywhere.

Every vault has its own random tag (``k3f9``) that is part of each placeholder it issues, and it
restores only placeholders carrying that tag. A placeholder typed by someone else, or issued by
another vault (another user's request), is left as it is.
"""

from __future__ import annotations

import json
import random
import re
import secrets
import threading
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

from .normalize import digits_only, normalize

# render(label, original) -> text to show; used for partial restore ("******2345")
Render = Callable[[str, str], str]

# Tolerates small changes a model may make to "<PHONE_1·k3f9>": case, spaces, and another
# separator before the tag ("<phone_1.k3f9>", "<PHONE 1-k3f9>", "< PHONE_1 · k3f9 >").
PLACEHOLDER_RE = re.compile(r"<\s*([A-Za-z][A-Za-z0-9_]*?)[_ ](\d+)(?:\s*[·•.\-_:#\s]\s*([A-Za-z0-9]{4,12}))?\s*>")
TAG_SEP = "·"
_TAG_CHARS = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o, 1/l/i: easy for a model to copy exactly


def new_tag(n: int = 4) -> str:
    return "".join(secrets.choice(_TAG_CHARS) for _ in range(n))


_MAX_PLACEHOLDER = 48  # longest partial placeholder we hold back while streaming
_FAKE_TRIES = 25


def _is_number(v: str) -> bool:
    return not any(c.isalpha() for c in v) and len(digits_only(v)) >= 4


def fake_key(text: str) -> str:
    """How a fake is recognised in an answer: numbers by their digits (any spacing, separators or
    digit script), everything else by its words (any case or spacing)."""
    v = normalize(text)
    if _is_number(v):
        return "d:" + digits_only(v)
    return "w:" + " ".join(v.split()).casefold()


def _fake_pattern(fake: str) -> str:
    v = normalize(fake).strip()
    if _is_number(v):
        body = r"[ \-.()]{0,2}".join(digits_only(v))
        plus = r"\+[ ]?" if v.startswith("+") else ""
        return rf"(?<![\d+]){plus}{body}(?!\d)"
    body = r"\s+".join(re.escape(w) for w in v.split())
    pre = r"(?<!\w)" if v[0].isalnum() else ""
    post = r"(?!\w)" if v[-1].isalnum() else ""
    return f"{pre}{body}{post}"


def canonical(label: str, value: str) -> str:
    """Key used to give the same value the same placeholder (any spacing, case, digit script).
    Restore returns the first spelling seen for a key."""
    v = normalize(value)
    d = digits_only(v)
    if d and len(d) >= 0.7 * len(re.sub(r"\W", "", v) or "x"):
        if label == "PHONE" and len(d) > 10 and d.startswith(("91", "0")) and d[-10] in "6789" and len(d) <= 12:
            d = d[-10:]  # +91 98450 12345 == 098450 12345 == 98450-12345
        return f"{label}:{d}"
    return f"{label}:{' '.join(v.split()).casefold()}"


class Vault:
    """Thread-safe placeholder store with a size cap (oldest entries are evicted first).

    ``tag``: the random tag in every placeholder this vault issues (a new one by default). Pass
    ``tag=""`` for untagged ``<PHONE_1>`` placeholders, which anyone can type and so restore.
    """

    def __init__(self, max_entries: int = 50_000, tag: Optional[str] = None):
        self.max_entries = max_entries
        self.tag = new_tag() if tag is None else tag.lower()
        if self.tag and not re.fullmatch(r"[a-z0-9]{4,12}", self.tag):
            raise ValueError("a vault tag is 4 to 12 letters or digits")
        self._by_key: Dict[str, str] = {}
        self._key_of: Dict[str, str] = {}
        self._values: OrderedDict[str, str] = OrderedDict()
        self._counters: Dict[str, int] = {}
        # fake policy: canonical key -> fake, and fake key -> (label, original)
        self._fake_of: Dict[str, str] = {}
        self._fakes: OrderedDict[str, Tuple[str, str]] = OrderedDict()
        self._fake_texts: Dict[str, str] = {}  # fake key -> the fake as written
        self._real_keys: set = set()  # fake keys of the real values behind fakes
        self._fake_rx: Optional[re.Pattern] = None
        self._max_fake = 0
        self._rng = random.SystemRandom()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._values) + len(self._fake_of)

    def placeholder(self, label: str, value: str) -> str:
        key = canonical(label, value)
        with self._lock:
            ph = self._by_key.get(key)
            if ph is not None:
                self._values.move_to_end(ph)
                return ph
            n = self._counters.get(label, 0) + 1
            self._counters[label] = n
            ph = f"<{label}_{n}{TAG_SEP}{self.tag}>" if self.tag else f"<{label}_{n}>"
            self._by_key[key] = ph
            self._key_of[ph] = key
            self._values[ph] = value
            while len(self._values) > self.max_entries:
                old_ph, _ = self._values.popitem(last=False)
                self._by_key.pop(self._key_of.pop(old_ph, ""), None)
            return ph

    def lookup(self, label: str, number: str, tag: Optional[str] = None) -> Optional[str]:
        """The original value behind a placeholder, or ``None``. The tag must be this vault's."""
        if (tag or "").lower() != self.tag:
            return None
        ph = f"<{label.upper()}_{int(number)}{TAG_SEP}{self.tag}>" if self.tag else f"<{label.upper()}_{int(number)}>"
        return self._values.get(ph)

    # ------------------------------------------------------------------ fake values

    @property
    def has_fakes(self) -> bool:
        return bool(self._fakes)

    def fake(
        self,
        label: str,
        value: str,
        faker: Callable[[str, random.Random], str],
        *,
        avoid: str = "",
        aliases: bool = False,
    ) -> Optional[str]:
        """A realistic fake for ``value``, the same one every time for the same value. ``None`` if no
        usable fake was found (the caller then uses a placeholder).

        A fake is never one of the real values in the vault, never another value's fake, and never
        text that already appears in ``avoid`` (the request), so restoring it is unambiguous.
        ``aliases``: also restore each word of the fake on its own (a name's first name or surname)."""
        key = canonical(label, value)
        with self._lock:
            known = self._fake_of.get(key)
            if known is not None:
                return known
            avoid_low = normalize(avoid).casefold()
            for _ in range(_FAKE_TRIES):
                try:
                    candidate = faker(value, self._rng)
                except Exception:  # noqa: BLE001 - a broken faker falls back to a placeholder
                    return None
                if not isinstance(candidate, str) or not candidate.strip():
                    return None
                ck = fake_key(candidate)
                if ck == fake_key(value) or ck in self._fakes or ck in self._real_keys:
                    continue
                if candidate.casefold() in avoid_low:
                    continue
                parts = self._alias_parts(label, value, candidate, aliases)
                if any(fake_key(f) in self._fakes or f.casefold() in avoid_low for f, _ in parts):
                    continue
                self._fake_of[key] = candidate
                self._add_fake(ck, candidate, label, value)
                for f, o in parts:
                    self._add_fake(fake_key(f), f, label, o)
                while len(self._fake_of) > self.max_entries:
                    old_key = next(iter(self._fake_of))
                    old = self._fake_of.pop(old_key)
                    self._fakes.pop(fake_key(old), None)
                    self._fake_texts.pop(fake_key(old), None)
                self._fake_rx = None
                return candidate
            return None

    @staticmethod
    def _alias_parts(label: str, value: str, fake: str, words: bool) -> List[Tuple[str, str]]:
        """Shorter forms of a fake the model may write, each restored to the original:
        a phone without its country code, or (``words``) each word of a name: Arjun->Ravi, Mehta->Kumar."""
        if label == "PHONE":
            fd = digits_only(fake)
            return [(fd[-10:], value)] if len(fd) > 10 and fd[-10] in "6789" else []
        vw, fw = value.split(), fake.split()
        if not words or len(vw) < 2 or len(vw) != len(fw):
            return []
        return [(f, v) for f, v in zip(fw, vw, strict=True) if len(f) > 1 and len(v) > 1]

    def _add_fake(self, key: str, fake: str, label: str, original: str) -> None:
        self._fakes[key] = (label, original)
        self._real_keys.add(fake_key(original))
        self._fake_texts[key] = fake
        self._max_fake = max(self._max_fake, len(fake))

    def _combined(self) -> re.Pattern:
        """One regex for placeholders and every fake (longest fakes first)."""
        rx = self._fake_rx
        if rx is None:
            with self._lock:
                fakes = sorted(self._fake_texts.values(), key=len, reverse=True)
                alts = "|".join(f"(?:{_fake_pattern(f)})" for f in fakes)
                body = PLACEHOLDER_RE.pattern + (f"|(?P<fake>{alts})" if alts else "")
                rx = self._fake_rx = re.compile(body, re.IGNORECASE)
        return rx

    def clear(self) -> None:
        with self._lock:
            self._by_key.clear()
            self._key_of.clear()
            self._values.clear()
            self._counters.clear()
            self._fake_of.clear()
            self._fakes.clear()
            self._fake_texts.clear()
            self._real_keys.clear()
            self._fake_rx = None
            self._max_fake = 0

    # ------------------------------------------------------------------ restore

    def _value(self, m: re.Match[str], render: Optional[Render]) -> Optional[str]:
        if m.lastgroup == "fake":
            hit = self._fakes.get(fake_key(m.group("fake")))
            if hit is None:
                return None
            label, original = hit
        else:
            label, original = m.group(1).upper(), self.lookup(m.group(1), m.group(2), m.group(3))
        if original is None or render is None:
            return original
        return render(label, original)

    def _sub(self, text: str, render: Optional[Render], escape: Callable[[str], str]) -> str:
        if not self._fakes:
            if "<" not in text:
                return text
            rx: re.Pattern = PLACEHOLDER_RE
            src = text
        else:
            rx = self._combined()
            src = normalize(text)  # same length; lets Indic digits in the answer match a fake
        out, pos = [], 0
        for m in rx.finditer(src):
            original = self._value(m, render)
            if original is None:
                continue
            out.append(text[pos : m.start()])
            out.append(escape(original))
            pos = m.end()
        if not out:
            return text
        out.append(text[pos:])
        return "".join(out)

    def restore(self, text: str, render: Optional[Render] = None) -> str:
        """Replace every known placeholder, and every fake value, in ``text`` with its original
        value, or with ``render(label, original)`` when given. Unknown placeholders are left untouched."""
        return self._sub(text, render, lambda s: s)

    def restore_json_text(self, text: str, render: Optional[Render] = None) -> str:
        """Like :meth:`restore`, for text that is itself JSON (tool-call arguments): restored
        values are JSON-escaped so the surrounding JSON stays valid."""
        return self._sub(text, render, lambda s: json.dumps(s, ensure_ascii=False)[1:-1])

    def safe_cut(self, text: str) -> int:
        """Where streamed ``text`` can be cut so that no placeholder or fake is split: everything
        before the cut can be restored and sent now."""
        cut = len(text)
        m = _PARTIAL_RE.search(text)
        if m and len(text) - m.start() <= _MAX_PLACEHOLDER:
            cut = m.start()
        if not self._fakes:
            return cut
        # a fake may still be arriving: hold back as many characters as the longest fake (+ slack
        # for separators the model may add), never splitting a complete match or a word
        cut = min(cut, max(0, len(text) - (self._max_fake + 6)))
        matches = [(fm.start(), fm.end()) for fm in self._combined().finditer(normalize(text))]
        while True:
            before = cut
            for start, end in matches:
                if start < cut < end:
                    cut = start
            while 0 < cut < len(text) and text[cut - 1].isalnum() and text[cut].isalnum():
                cut -= 1
            if cut == before:
                return cut


_PARTIAL_RE = re.compile(r"<\s*[A-Za-z0-9_ ·•.\-:#]*$")


class StreamRestorer:
    """Restores placeholders in streamed text, even when a placeholder is split across chunks.

    ``feed()`` returns the text that is safe to emit now; a possible partial placeholder at the end
    (at most a few dozen characters) is held back until the next chunk or ``flush()``. With fake
    values in use, the last few dozen characters are held back the same way, since any word could
    be the start of a fake.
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
        cut = self.vault.safe_cut(text)
        text, self._pending = text[:cut], text[cut:]
        return self._fn(text, self._render) if text else ""

    def flush(self) -> str:
        text, self._pending = self._pending, ""
        return self._fn(text, self._render)


def split_key(placeholder: str) -> Tuple[str, int]:
    """``"<PHONE_1·k3f9>"`` -> ``("PHONE", 1)``."""
    m = PLACEHOLDER_RE.fullmatch(placeholder)
    if not m:
        raise ValueError(f"not a placeholder: {placeholder!r}")
    return m.group(1).upper(), int(m.group(2))
