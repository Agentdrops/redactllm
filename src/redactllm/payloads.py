"""Provider request/response formats.

Only user-visible text is rewritten in requests (message content, system prompts, tool results,
tool-call arguments). Model names, roles, IDs, tool schemas and binary data are never touched.
Unknown endpoints are passed through unchanged.
"""

from __future__ import annotations

import codecs
import copy
import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from .engine import Redactor
from .vault import StreamRestorer, Vault

logger = logging.getLogger("redactllm")

JSON_TEXT_KEYS = {"arguments", "partial_json"}  # strings that are themselves JSON


def family(path: str) -> Optional[str]:
    """Which API format a request path uses, or None to pass it through untouched."""
    p = path.rstrip("/")
    if p.endswith("/chat/completions"):
        return "openai_chat"
    if p.endswith("/responses"):
        return "openai_responses"
    if p.endswith("/messages") or p.endswith("/messages/count_tokens"):
        return "anthropic"
    if ":generateContent" in p or ":streamGenerateContent" in p or ":countTokens" in p:
        return "gemini"
    if p.endswith("/completions"):
        return "openai_completions"
    if p.endswith("/embeddings"):
        return "openai_embeddings"
    return None


# =========================================================================== requests


class _Counter:
    def __init__(self, redactor: Redactor, vault: Vault):
        self.redactor = redactor
        self.vault = vault
        self.counts: Dict[str, int] = {}

    def text(self, value: Any) -> Any:
        if not isinstance(value, str) or not value:
            return value
        result = self.redactor.redact(value, vault=self.vault)
        for label, n in result.counts.items():
            self.counts[label] = self.counts.get(label, 0) + n
        return result.text

    def deep(self, value: Any) -> Any:
        """Redact every string inside a JSON value (tool inputs/outputs)."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.deep(v) for v in value]
        if isinstance(value, dict):
            return {k: self.deep(v) for k, v in value.items()}
        return value


def _content(c: _Counter, content: Any) -> Any:
    """Message content as a string or a list of typed parts (OpenAI / Anthropic)."""
    if isinstance(content, str):
        return c.text(content)
    if not isinstance(content, list):
        return content
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(c.text(part))
            continue
        if not isinstance(part, dict):
            out.append(part)
            continue
        part = dict(part)
        ptype = part.get("type")
        if isinstance(part.get("text"), str):
            part["text"] = c.text(part["text"])
        if ptype == "tool_result" and "content" in part:  # Anthropic
            part["content"] = _content(c, part["content"])
        if ptype == "tool_use" and isinstance(part.get("input"), dict):
            part["input"] = c.deep(part["input"])
        if ptype in ("function_call_output",) and isinstance(part.get("output"), str):
            part["output"] = c.text(part["output"])
        out.append(part)
    return out


def _openai_chat(c: _Counter, body: dict) -> None:
    msgs = []
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            msgs.append(m)
            continue
        m = dict(m)
        if "content" in m:
            m["content"] = _content(c, m["content"])
        if isinstance(m.get("tool_calls"), list):
            calls = []
            for tc in m["tool_calls"]:
                tc = copy.deepcopy(tc)
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = c.text(fn["arguments"])
                calls.append(tc)
            m["tool_calls"] = calls
        if isinstance(m.get("function_call"), dict) and isinstance(m["function_call"].get("arguments"), str):
            m["function_call"] = dict(m["function_call"], arguments=c.text(m["function_call"]["arguments"]))
        msgs.append(m)
    if "messages" in body:
        body["messages"] = msgs


def _openai_responses(c: _Counter, body: dict) -> None:
    if isinstance(body.get("instructions"), str):
        body["instructions"] = c.text(body["instructions"])
    inp = body.get("input")
    if isinstance(inp, str):
        body["input"] = c.text(inp)
        return
    if not isinstance(inp, list):
        return
    items = []
    for item in inp:
        if not isinstance(item, dict):
            items.append(c.text(item) if isinstance(item, str) else item)
            continue
        item = dict(item)
        if "content" in item:
            item["content"] = _content(c, item["content"])
        if isinstance(item.get("output"), str):  # function_call_output
            item["output"] = c.text(item["output"])
        if isinstance(item.get("arguments"), str):  # function_call
            item["arguments"] = c.text(item["arguments"])
        items.append(item)
    body["input"] = items


def _anthropic(c: _Counter, body: dict) -> None:
    if "system" in body:
        body["system"] = _content(c, body["system"])
    msgs = []
    for m in body.get("messages") or []:
        if isinstance(m, dict) and "content" in m:
            m = dict(m, content=_content(c, m["content"]))
        msgs.append(m)
    if "messages" in body:
        body["messages"] = msgs


def _gemini_parts(c: _Counter, holder: Any) -> Any:
    if not isinstance(holder, dict) or not isinstance(holder.get("parts"), list):
        return holder
    holder = dict(holder)
    parts = []
    for part in holder["parts"]:
        if isinstance(part, dict):
            part = dict(part)
            if isinstance(part.get("text"), str):
                part["text"] = c.text(part["text"])
            for key in ("functionCall", "function_call"):
                if isinstance(part.get(key), dict) and "args" in part[key]:
                    part[key] = dict(part[key], args=c.deep(part[key]["args"]))
            for key in ("functionResponse", "function_response"):
                if isinstance(part.get(key), dict) and "response" in part[key]:
                    part[key] = dict(part[key], response=c.deep(part[key]["response"]))
        parts.append(part)
    holder["parts"] = parts
    return holder


def _gemini(c: _Counter, body: dict) -> None:
    if isinstance(body.get("contents"), list):
        body["contents"] = [_gemini_parts(c, x) for x in body["contents"]]
    for key in ("systemInstruction", "system_instruction"):
        if key in body:
            body[key] = _gemini_parts(c, body[key])


def _openai_completions(c: _Counter, body: dict) -> None:
    p = body.get("prompt")
    if isinstance(p, str):
        body["prompt"] = c.text(p)
    elif isinstance(p, list):
        body["prompt"] = [c.text(x) if isinstance(x, str) else x for x in p]


def _openai_embeddings(c: _Counter, body: dict) -> None:
    p = body.get("input")
    if isinstance(p, str):
        body["input"] = c.text(p)
    elif isinstance(p, list):
        body["input"] = [c.text(x) if isinstance(x, str) else x for x in p]


_REQUEST_HANDLERS: Dict[str, Callable[[_Counter, dict], None]] = {
    "openai_chat": _openai_chat,
    "openai_responses": _openai_responses,
    "anthropic": _anthropic,
    "gemini": _gemini,
    "openai_completions": _openai_completions,
    "openai_embeddings": _openai_embeddings,
}


def redact_payload(body: Any, fam: str, redactor: Redactor, vault: Vault) -> Tuple[Any, Dict[str, int]]:
    """Return a redacted copy of a request body and the counts per label."""
    if not isinstance(body, dict):
        return body, {}
    body = dict(body)
    counter = _Counter(redactor, vault)
    _REQUEST_HANDLERS[fam](counter, body)
    return body, counter.counts


# =========================================================================== responses


def restore_json(value: Any, vault: Vault, key: Optional[str] = None) -> Any:
    """Restore placeholders in every string of a (non-streamed) response."""
    if isinstance(value, str):
        return vault.restore_json_text(value) if key in JSON_TEXT_KEYS else vault.restore(value)
    if isinstance(value, list):
        return [restore_json(v, vault, key) for v in value]
    if isinstance(value, dict):
        return {k: restore_json(v, vault, k) for k, v in value.items()}
    return value


# =========================================================================== streaming (SSE)


class SSEProcessor:
    """Rewrites a server-sent-events stream, restoring placeholders in text deltas.

    Text that might be the start of a placeholder is held back (a few characters) until the next
    delta for the same field, and flushed before that field's terminal event, so the client never
    sees a broken placeholder and never loses text.
    """

    def __init__(self, fam: str, vault: Vault):
        self.fam = fam
        self.vault = vault
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._restorers: Dict[tuple, StreamRestorer] = {}
        self._templates: Dict[tuple, Tuple[Optional[str], dict]] = {}

    # ------------------------------------------------------------------ plumbing

    def _r(self, key: tuple, json_text: bool = False) -> StreamRestorer:
        r = self._restorers.get(key)
        if r is None:
            r = self._restorers[key] = StreamRestorer(self.vault, json_text=json_text)
        return r

    def _pending_keys(self, pred: Callable[[tuple], bool] = lambda k: True) -> List[tuple]:
        return [k for k, r in self._restorers.items() if r.pending and pred(k)]

    def feed(self, chunk: bytes) -> bytes:
        self._buf += self._decoder.decode(chunk).replace("\r\n", "\n")
        out: List[str] = []
        while "\n\n" in self._buf:
            block, self._buf = self._buf.split("\n\n", 1)
            out.append(self._block(block))
        return "".join(out).encode("utf-8")

    def finish(self) -> bytes:
        self._buf += self._decoder.decode(b"", final=True)
        out: List[str] = []
        if self._buf.strip():
            out.append(self._block(self._buf.rstrip("\n")))
        self._buf = ""
        out.extend(self._synthetic(k) for k in self._pending_keys())
        return "".join(out).encode("utf-8")

    @staticmethod
    def _encode(event: Optional[str], data: str, other: List[str]) -> str:
        lines = list(other)
        if event is not None and not any(line.startswith("event:") for line in lines):
            lines.insert(0, f"event: {event}")
        lines.extend(f"data: {line}" for line in data.split("\n"))
        return "\n".join(lines) + "\n\n"

    def _block(self, block: str) -> str:
        if not block.strip():
            return block + "\n\n"
        data_lines, other = [], []
        for line in block.split("\n"):
            if line.startswith("data:"):
                data_lines.append(line[5:][1:] if line[5:6] == " " else line[5:])
            else:
                other.append(line)
        if not data_lines:
            return block + "\n\n"
        data = "\n".join(data_lines)
        if data.strip() == "[DONE]":
            flushed = "".join(self._synthetic(k) for k in self._pending_keys())
            return flushed + block + "\n\n"
        try:
            obj = json.loads(data)
        except ValueError:
            return block + "\n\n"
        try:
            before, obj = self._process(obj)
        except Exception:  # never break the stream; emit the original event
            logger.exception("redactllm: failed to process a stream event")
            return block + "\n\n"
        new_data = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return "".join(before) + self._encode(None, new_data, other)

    def _synthetic(self, key: tuple) -> str:
        """An extra delta event carrying held-back text for ``key``."""
        text = self._restorers[key].flush()
        tmpl = self._templates.get(key)
        if not text or tmpl is None:
            return ""
        event, obj = tmpl
        obj = copy.deepcopy(obj)
        self._set_delta(key, obj, text)
        return self._encode(event, json.dumps(obj, ensure_ascii=False, separators=(",", ":")), [])

    # ------------------------------------------------------------------ per-format logic

    def _process(self, obj: Any) -> Tuple[List[str], Any]:
        if not isinstance(obj, dict):
            return [], obj
        handler = {
            "openai_chat": self._chat,
            "openai_completions": self._chat,
            "openai_responses": self._responses,
            "anthropic": self._anthropic,
            "gemini": self._gemini,
        }.get(self.fam)
        if handler is None:
            return [], restore_json(obj, self.vault)
        return handler(obj)

    def _set_delta(self, key: tuple, obj: dict, text: str) -> None:
        kind = key[0]
        if kind == "chat_content":
            obj["choices"] = [{"index": key[1], "delta": {"content": text}, "finish_reason": None}]
        elif kind == "chat_tool":
            obj["choices"] = [
                {
                    "index": key[1],
                    "finish_reason": None,
                    "delta": {"tool_calls": [{"index": key[2], "function": {"arguments": text}}]},
                }
            ]
        elif kind == "resp":
            obj["delta"] = text
        elif kind in ("anth_text", "anth_json"):
            obj["delta"] = (
                {"type": "text_delta", "text": text}
                if kind == "anth_text"
                else {"type": "input_json_delta", "partial_json": text}
            )
        elif kind == "gem":
            obj["candidates"] = [{"index": key[1], "content": {"role": "model", "parts": [{"text": text}]}}]

    # OpenAI Chat Completions (and legacy completions)
    def _chat(self, obj: dict) -> Tuple[List[str], dict]:
        base = {k: v for k, v in obj.items() if k not in ("choices", "usage")}
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            idx = ch.get("index", 0)
            delta = ch.get("delta")
            if isinstance(delta, dict):
                for field in ("content", "refusal"):
                    if isinstance(delta.get(field), str):
                        key = ("chat_content", idx) if field == "content" else ("chat_refusal", idx)
                        delta[field] = self._r(key).feed(delta[field])
                        self._templates[key] = (None, dict(base))
                for tc in delta.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        key = ("chat_tool", idx, tc.get("index", 0))
                        fn["arguments"] = self._r(key, json_text=True).feed(fn["arguments"])
                        self._templates[key] = (None, dict(base))
            if isinstance(ch.get("text"), str):  # legacy completions
                key = ("chat_text", idx)
                ch["text"] = self._r(key).feed(ch["text"])
            if ch.get("finish_reason"):
                delta = ch.setdefault("delta", {}) if "delta" in ch or "text" not in ch else None
                for key in self._pending_keys(lambda k, idx=idx: len(k) > 1 and k[1] == idx):
                    left = self._restorers[key].flush()
                    if key[0] == "chat_text":
                        ch["text"] = ch.get("text", "") + left
                    elif key[0] in ("chat_content", "chat_refusal") and delta is not None:
                        field = "content" if key[0] == "chat_content" else "refusal"
                        delta[field] = (delta.get(field) or "") + left
                    elif key[0] == "chat_tool" and delta is not None:
                        calls = delta.setdefault("tool_calls", [])
                        target = next((c for c in calls if c.get("index", 0) == key[2]), None)
                        if target is None:
                            calls.append({"index": key[2], "function": {"arguments": left}})
                        else:
                            fn = target.setdefault("function", {})
                            fn["arguments"] = (fn.get("arguments") or "") + left
        return [], obj

    # OpenAI Responses API
    def _responses(self, obj: dict) -> Tuple[List[str], dict]:
        etype = obj.get("type", "")
        if etype.endswith(".delta") and isinstance(obj.get("delta"), str):
            key = ("resp", etype, obj.get("item_id"), obj.get("output_index"), obj.get("content_index"))
            obj["delta"] = self._r(key, json_text="arguments" in etype).feed(obj["delta"])
            self._templates[key] = (etype, copy.deepcopy(obj))
            return [], obj
        before: List[str] = []
        if etype.endswith(".done"):
            delta_type = etype[: -len(".done")] + ".delta"
            for key in self._pending_keys(
                lambda k: k[0] == "resp" and k[1] == delta_type and k[2] == obj.get("item_id")
            ):
                before.append(self._synthetic(key))
        return before, restore_json(obj, self.vault)

    # Anthropic Messages
    def _anthropic(self, obj: dict) -> Tuple[List[str], dict]:
        etype = obj.get("type")
        if etype == "content_block_delta" and isinstance(obj.get("delta"), dict):
            d, idx = obj["delta"], obj.get("index", 0)
            if d.get("type") == "text_delta" and isinstance(d.get("text"), str):
                key = ("anth_text", idx)
                d["text"] = self._r(key).feed(d["text"])
                self._templates[key] = ("content_block_delta", copy.deepcopy(obj))
            elif d.get("type") == "input_json_delta" and isinstance(d.get("partial_json"), str):
                key = ("anth_json", idx)
                d["partial_json"] = self._r(key, json_text=True).feed(d["partial_json"])
                self._templates[key] = ("content_block_delta", copy.deepcopy(obj))
            return [], obj
        before: List[str] = []
        if etype == "content_block_stop":
            idx = obj.get("index", 0)
            before = [self._synthetic(k) for k in self._pending_keys(lambda k: k[0].startswith("anth") and k[1] == idx)]
        elif etype == "message_stop":
            before = [self._synthetic(k) for k in self._pending_keys()]
        return before, restore_json(obj, self.vault)

    # Gemini generateContent (alt=sse)
    def _gemini(self, obj: dict) -> Tuple[List[str], dict]:
        base = {k: v for k, v in obj.items() if k not in ("candidates", "usageMetadata")}
        for ci, cand in enumerate(obj.get("candidates") or []):
            if not isinstance(cand, dict):
                continue
            idx = cand.get("index", ci)
            content = cand.get("content") if isinstance(cand.get("content"), dict) else None
            parts = content.get("parts") if content and isinstance(content.get("parts"), list) else []
            for part in parts:
                if isinstance(part, dict):
                    if isinstance(part.get("text"), str):
                        key = ("gem", idx)
                        part["text"] = self._r(key).feed(part["text"])
                        self._templates[key] = (None, dict(base))
                    for k in ("functionCall", "functionResponse"):
                        if k in part:
                            part[k] = restore_json(part[k], self.vault)
            if cand.get("finishReason"):
                r = self._restorers.get(("gem", idx))
                left = r.flush() if r else ""
                if left:
                    text_parts = [p for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
                    if text_parts:
                        text_parts[-1]["text"] += left
                    else:
                        cand.setdefault("content", {"role": "model"}).setdefault("parts", []).append({"text": left})
        return [], obj
