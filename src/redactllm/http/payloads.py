"""Provider request/response formats.

Only user-visible text is rewritten in requests (message content, system prompts, tool results,
tool-call arguments). Model names, roles, IDs, tool schemas and binary data are never touched.
Unknown endpoints are passed through unchanged.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Optional, Tuple

from ..core.redactor import Redactor
from ..core.vault import Vault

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


class RedactionCounter:
    """Redacts strings into one vault and tallies how many values of each label it masked."""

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


def redact_content(c: RedactionCounter, content: Any) -> Any:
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
            part["content"] = redact_content(c, part["content"])
        if ptype == "tool_use" and isinstance(part.get("input"), dict):
            part["input"] = c.deep(part["input"])
        if ptype in ("function_call_output",) and isinstance(part.get("output"), str):
            part["output"] = c.text(part["output"])
        out.append(part)
    return out


def redact_openai_chat(c: RedactionCounter, body: dict) -> None:
    msgs = []
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            msgs.append(m)
            continue
        m = dict(m)
        if "content" in m:
            m["content"] = redact_content(c, m["content"])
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


def _openai_responses(c: RedactionCounter, body: dict) -> None:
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
            item["content"] = redact_content(c, item["content"])
        if isinstance(item.get("output"), str):  # function_call_output
            item["output"] = c.text(item["output"])
        if isinstance(item.get("arguments"), str):  # function_call
            item["arguments"] = c.text(item["arguments"])
        items.append(item)
    body["input"] = items


def _anthropic(c: RedactionCounter, body: dict) -> None:
    if "system" in body:
        body["system"] = redact_content(c, body["system"])
    msgs = []
    for m in body.get("messages") or []:
        if isinstance(m, dict) and "content" in m:
            m = dict(m, content=redact_content(c, m["content"]))
        msgs.append(m)
    if "messages" in body:
        body["messages"] = msgs


def _gemini_parts(c: RedactionCounter, holder: Any) -> Any:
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


def _gemini(c: RedactionCounter, body: dict) -> None:
    if isinstance(body.get("contents"), list):
        body["contents"] = [_gemini_parts(c, x) for x in body["contents"]]
    for key in ("systemInstruction", "system_instruction"):
        if key in body:
            body[key] = _gemini_parts(c, body[key])


def _openai_completions(c: RedactionCounter, body: dict) -> None:
    p = body.get("prompt")
    if isinstance(p, str):
        body["prompt"] = c.text(p)
    elif isinstance(p, list):
        body["prompt"] = [c.text(x) if isinstance(x, str) else x for x in p]


def _openai_embeddings(c: RedactionCounter, body: dict) -> None:
    p = body.get("input")
    if isinstance(p, str):
        body["input"] = c.text(p)
    elif isinstance(p, list):
        body["input"] = [c.text(x) if isinstance(x, str) else x for x in p]


_REQUEST_HANDLERS: Dict[str, Callable[[RedactionCounter, dict], None]] = {
    "openai_chat": redact_openai_chat,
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
    counter = RedactionCounter(redactor, vault)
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
